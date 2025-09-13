import sys
import os
import hydra
from omegaconf import DictConfig, OmegaConf
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import torch
import torch.nn as nn
from LLMmodels.utils.data_utils import load_train_test_loaders
from LLMmodels.utils.utils import *
from optimizers.utils import *
from optimizers.utils.utils import get_optimizer_and_lr_scheduler, setup_rank_logger
from optimizers.utils.ddp_verification import verify_data_distribution, verify_model_sync
import wandb  
import time
import datetime
from torch.nn.parallel import DistributedDataParallel
from torch import distributed as dist
from torch.distributed.elastic.multiprocessing.errors import record
import math
import pdb
import warnings

from torch.profiler import profile, record_function, ProfilerActivity


@record
@hydra.main(config_path="config", config_name="train_config", version_base="1.2")
def main(cfg: DictConfig):
    # Start DDP if required in training config
    if cfg.train.DDP:
        # Get local_rank from environment variable set by torchrun
        # Initialize the process group
        local_rank = int(os.environ["LOCAL_RANK"])
        global_rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            world_size=world_size,
            rank=global_rank
        )
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        rank = dist.get_rank()
    else:
        rank = 0
        local_rank = 0
        world_size = 1
        device = torch.device(cfg.train.device)
    if cfg.train.logging == True:
        logger = setup_rank_logger(rank, f'log the info from rank:{rank}')
    else:
        logger = None

    # Wandb log in and initialization
    if rank == 0:
        wandb.login(key='8617cedd3e7d7fb43dddae8a5012433c8ec64b05', relogin=True)
        timestamp = datetime.datetime.now().strftime("%m%d_%H%M")
        hydra_cfg = hydra.core.hydra_config.HydraConfig.get()
        run = wandb.init(
            entity = 'AdaShampoo',
            # project=f'Train {cfg.model.model_name} on {cfg.dataset.dataset_name}',
            project=cfg.train.wandb_project,
            # project='AdaShampoo',
            name=f'Optimizer:{cfg.optimizer.optimizer_name}_lr:{cfg.optimizer.learning_rate}_betas:({cfg.optimizer.beta1},{cfg.optimizer.beta2})_Time:{timestamp}',
            reinit=True,
            resume="never",  # 显式禁止恢复
            dir = hydra_cfg.runtime.output_dir,
        )
        config_dict = OmegaConf.to_container(cfg, resolve=True)
        wandb.config.update(config_dict)
    else:
        run = None

    if cfg.train.randomlized == True:
        # Set different seeds for different processes to ensure diversity
        seed_everything(cfg.train.seed + rank)
    if cfg.train.logging == True:
        logger.info(f'===== Train process starts =====')
        logger.info(f'Model: {cfg.model.model_name}, Dataset: {cfg.dataset.dataset_name}, Optimizer: {cfg.optimizer.optimizer_name}')
    
    # Load the model and DDP model
    warnings.filterwarnings("ignore")
    model = get_LLM_network(cfg.model).to(device)
    # if rank == 0:
    #     print_paramwise_parameters(model)
    #     pdb.set_trace()
    if rank == 0:
        print(f"[Rank {local_rank}] Model created. Parameter count: {sum(p.numel() for p in model.parameters()) / 1e6} M")
    
    if cfg.train.DDP:
        model = DistributedDataParallel(model, device_ids=[local_rank])
    
    # Load the dataset and loss function
    train_loader, val_loader = load_train_test_loaders(cfg)
    train_iter = iter(train_loader)
    val_iter = iter(val_loader)
    criterion = nn.CrossEntropyLoss(ignore_index=-1)
    
    # Don't need to do special initialization for Optimizer
    optimizer_class, lr_scheduler_list = get_optimizer_and_lr_scheduler(
        model = model, criterion = criterion, 
        train_iter = train_iter, cfg = cfg, 
        total_steps=cfg.train.train_steps, logger = logger
    )
    
    
    if rank == 0:
        print("Training process start!")
    for step in range(cfg.train.train_steps):
        # print(f'The step is {step}')
        model.train()
        loss_acc = 0
        for micro_step in range(cfg.train.gradient_accumulation_steps):
            inputs, targets = next(train_iter)
            inputs, targets = inputs.to(device), targets.to(device)
            if cfg.train.logging == True:
                logger.info(f'The first data from rank {rank} is {inputs[0,:10]} \n')
                logger.info(f'The second data from rank {rank} is {inputs[1,:10]}\n')
            if cfg.train.DDP:
                model.require_backward_grad_sync = (micro_step == cfg.train.gradient_accumulation_steps - 1)
            outputs = model(inputs)
            loss = criterion(outputs.view(-1,outputs.size(-1)), targets.view(-1))
            loss /= cfg.train.gradient_accumulation_steps
            loss_acc += loss.detach()
            loss.backward()
        del inputs, targets, outputs, loss
        if cfg.train.global_clip_value != 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.global_clip_value)
        for lr_scheduler in lr_scheduler_list:
            lr_scheduler.step()
        # with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
        #     with record_function("optimizer_step"):
        optimizer_class.step()
        optimizer_class.zero_grad(set_to_none=True)
        # if rank == 0:
        #     # from collections import defaultdict

        #     # print("=== 所有模块 Wall-Clock Time 对比 ===")
            
        #     # # 使用一个默认字典来收集每个模块的所有时间记录
        #     # event_times = defaultdict(list)
            
        #     # # 遍历所有 profiler 事件
        #     # for event in prof.key_averages():
        #     #     # 将事件的 cuda_time_total (单位: 微秒) 添加到对应模块的列表中
        #     #     if "forward_backward_grad_accumulation" in event.key:
        #     #         event_times["Forward-Backward"].append(event.cuda_time_total)
        #     #     elif "clip_grad_norm and lr_scheduler_step" in event.key:
        #     #         event_times["Clip & LR"].append(event.cuda_time_total)
        #     #     elif "optimizer_step" in event.key:
        #     #         event_times["Optimizer Step"].append(event.cuda_time_total)
        #     #     elif "zero_grad" in event.key:
        #     #         event_times["Zero-Grad"].append(event.cuda_time_total)
            
        #     # # 对每个模块，从其所有时间记录中取最大值，这代表了其墙钟时间
        #     # # 如果列表为空(没记录到)，则默认为0
        #     # fb_time = max(event_times.get("Forward-Backward", [0])) / 1e6
        #     # clip_lr_time = max(event_times.get("Clip & LR", [0])) / 1e6
        #     # opt_time = max(event_times.get("Optimizer Step", [0])) / 1e6
        #     # zero_grad_time = max(event_times.get("Zero-Grad", [0])) / 1e6

        #     # # 打印格式化的结果，使用 .6f 保证能看到微小的非零时间
        #     # print(f"Forward-Backward Wall-Clock Time   : {fb_time:.6f}s")
        #     # print(f"Clip & LR Scheduler Wall-Clock Time: {clip_lr_time:.6f}s")
        #     # print(f"Optimizer Step Wall-Clock Time     : {opt_time:.6f}s")
        #     # print(f"Zero-Grad Wall-Clock Time          : {zero_grad_time:.6f}s")

        #     # （可选）保留原来的详细表格打印
        #     print("\n=== 详细的时间分解 ===")
        #     print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15)) # 建议增加 row_limit
        #     pdb.set_trace()
        # if cfg.train.DDP:
        #     dist.barrier()
        # Similarity_dict = optimizer.step()
        # Similarity_dict_log = {}
        # for main_key, value_list in Similarity_dict.items():
        #     for i, value in enumerate(value_list):
        #         flat_key = f"{main_key}/value_{i}" 
        #         Similarity_dict_log[flat_key] = value
        # if rank == 0:
        #     run.log(Similarity_dict_log)
        
        if cfg.train.logging == True:
            logger.info(f'This step {step} loss is {loss_acc.item()} \n')
        if cfg.train.DDP:
            reduced_loss = loss_acc.clone()
            dist.reduce(reduced_loss, dst = 0)
            if rank == 0:
                loss_item = reduced_loss.item() / world_size
        else:
            loss_item = loss_acc.item()
        # if step < 5:
        #     verify_model_sync(model, rank, world_size)
        if rank == 0:
            if cfg.train.verbose and (step + 1) % (cfg.train.train_verbose_step) == 0:
                print(f'\r[{cfg.optimizer.optimizer_name}] Step: {step + 1}, '
                    f'step_loss: {loss_item:.3f}, ', 
                    end='\r\n', flush=True)
            lr_list = []
            for optimizer in optimizer_class.optimizers:
                lr_list.append(optimizer.param_groups[0]['lr'])
            run.log({"Train Step Loss": loss_item, "embedding_lr": lr_list[0], "other_lr": lr_list[1], "Train step": step + 1})
        if cfg.train.DDP:
            dist.barrier()
        # Do the validation on single GPU
        if ((step + 1) % cfg.train.val_iters == 0) and (rank == 0):
            val_loss = 0
            if cfg.train.DDP:
                val_model = model.module
            else:
                val_model = model
            model.eval()
            print('Validating...')
            with torch.no_grad():
                for val_step in range(cfg.train.val_steps):
                    inputs, targets = next(val_iter)
                    inputs, targets = inputs.to(device), targets.to(device)
                    if cfg.train.logging == True:
                        logger.info(f'The first val data from rank {rank} is {inputs[0,:10]} \n')
                        logger.info(f'The second val data from rank {rank} is {inputs[1,:10]}\n')
                    outputs = val_model(inputs)
                    loss = criterion(outputs.view(-1, outputs.size(-1)), targets.view(-1))
                    val_loss += loss.item()
                    if (val_step + 1) % 16 == 0:
                        print(f'Validating: \r[{cfg.optimizer.optimizer_name}] Step: {val_step}, '
                              f'val step loss: {loss.item():.3f}, '
                              f'val avg loss: {val_loss/(val_step + 1):.3f}',
                              end='\r\n', flush=True)
                run.log({"Test Loss": val_loss / cfg.train.val_steps, "Test step": ((step + 1) // cfg.train.val_iters)})
        
        # Wait for the validation to finish
        if cfg.train.DDP:
            dist.barrier()
    
    # 输出Line Profiler结果
    if rank == 0 and cfg.optimizer.optimizer_name == 'asgo':
        print("\n" + "="*50)
        print("LINE PROFILER RESULTS FOR ASGO STEP FUNCTION")
        print("="*50)
        profiler.print_stats()
        print("="*50)


if __name__ == "__main__":
    main()