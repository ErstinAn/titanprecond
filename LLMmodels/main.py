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
from LLMmodels.utils.monitor_utils import TrainingMonitor
from LLMmodels.utils.nan_detector import NaNDetector
from optimizers.utils import *
from optimizers.utils.utils import get_optimizer_and_lr_scheduler, setup_rank_logger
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

    # Wandb log in and initialization
    if rank == 0:
        wandb.login(key='8617cedd3e7d7fb43dddae8a5012433c8ec64b05', relogin=True)
        timestamp = datetime.datetime.now().strftime("%m%d_%H%M")
        hydra_cfg = hydra.core.hydra_config.HydraConfig.get()
        run = wandb.init(
            entity = 'ParameterEfficient_Landing',
            # project=f'Train {cfg.model.model_name} on {cfg.dataset.dataset_name}',
            project=cfg.train.wandb_project,
            # project='AdaShampoo',
            name=f'{cfg.optimizer.optimizer_name}_lr:{cfg.optimizer.learning_rate}_Time:{timestamp}',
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
    # Load the model and DDP model
    warnings.filterwarnings("ignore")
    model = get_LLM_network(cfg.model).to(device)
    model.init_weights()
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
    criterion = nn.CrossEntropyLoss(ignore_index=-1)
    
    # Don't need to do special initialization for Optimizer
    optimizer_class, lr_scheduler_list = get_optimizer_and_lr_scheduler(
        model = model, cfg = cfg, total_steps=cfg.train.train_steps
    )

    # Initialize training monitor
    monitor = None
    if cfg.train.monitor_enabled:
        monitor_interval = cfg.train.get('monitor_interval', 200)
        monitor = TrainingMonitor(monitor_interval=monitor_interval, rank=rank)
        if rank == 0:
            print(f"Initializing training monitor (interval={monitor_interval})...")
            print("Registering activation hooks for monitoring...")
            monitor.register_activation_hooks(model)

    # Initialize NaN detector (especially important when model.normalize=False)
    enable_nan_detection = cfg.train.get('enable_nan_detection', True)
    nan_detector = NaNDetector(enabled=enable_nan_detection, verbose=True, rank=rank)
    if rank == 0 and enable_nan_detection:
        print(f"NaN detection enabled. Will check for numerical instabilities during training.")
        print(f"This is especially important when we remove layer normalization.")


    if cfg.train.use_bf16 and rank == 0:
        print(f"\n{'='*80}")
        print(f"Mixed Precision Training Enabled (BFloat16)")
        print(f"{'='*80}")
        print(f"  Autocast dtype: torch.bfloat16")
        print(f"  Expected memory reduction: ~20-25%")
        print(f"  Expected speedup: ~1.3-1.5x on A100/H100")
        print(f"{'='*80}\n")
    elif rank == 0:
        print(f"Mixed precision training disabled (using FP32)")

    if rank == 0:
        print("Training process start!")

    ############### Training Loop ###############

    for step in range(cfg.train.train_steps):
        # print(f'The step is {step}')
        last_step = (step == cfg.train.train_steps - 1)
        model.train()
        loss_acc = 0

            # Do the validation on multiple GPUs
        if (step % cfg.train.val_iters == 0) or last_step:
            val_loss = 0.0
            model.eval()
            val_iter = iter(val_loader)
            print('Validating...')
            val_steps = cfg.train.eval_tokens // (cfg.train.test_batch_size * cfg.model.block_size * world_size)
            assert val_steps > 0, "eval_tokens too small compared to test_batch_size and block_size."
            with torch.no_grad():
                with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=cfg.train.use_bf16):
                    for val_step in range(val_steps):
                        inputs, targets = next(val_iter)
                        inputs, targets = inputs.to(device), targets.to(device)
                        outputs = model(inputs)
                        loss = criterion(outputs.view(-1, outputs.size(-1)), targets.view(-1))
                        val_loss += loss / val_steps
                        del inputs, targets, outputs, loss
            if cfg.train.DDP:
                dist.reduce(val_loss, dst=0)
                if rank == 0:
                    val_loss = val_loss.item() / world_size
                    run.log({"Test Loss": val_loss}, step=step)
            else:
                run.log({"Test Loss": val_loss}, step=step)
            model.train()

        for micro_step in range(cfg.train.gradient_accumulation_steps):
            inputs, targets = next(train_iter)
            inputs, targets = inputs.to(device), targets.to(device)

            if cfg.train.DDP:
                model.require_backward_grad_sync = (micro_step == cfg.train.gradient_accumulation_steps - 1)

            # Forward pass with mixed precision
            with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=cfg.train.use_bf16):
                outputs = model(inputs)
                loss = criterion(outputs.view(-1,outputs.size(-1)), targets.view(-1))

            # Scale loss for gradient accumulation
            loss = loss / cfg.train.gradient_accumulation_steps

            # Basic NaN check (only if enabled)
            if nan_detector.enabled and (torch.isnan(loss).any() or torch.isinf(loss).any()):
                if rank == 0:
                    print(f"NaN/Inf detected at step {step}, micro_step {micro_step}")
                sys.exit(1)

            loss_acc += loss.detach()

            # Backward pass
            loss.backward()

        del inputs, targets, outputs, loss

        # Gradient clipping
        if cfg.train.global_clip_value != 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.global_clip_value)


        # Perform monitoring if needed (BEFORE zero_grad and optimizer.step() to capture gradients)
        if monitor is not None:
            monitor.full_monitoring_step(model, optimizer_class, step)

        # Optimizer step
        optimizer_class.step()


        optimizer_class.zero_grad(set_to_none=True)
        for lr_scheduler in lr_scheduler_list:
            lr_scheduler.step()
        
        
        if cfg.train.DDP:
            reduced_loss = loss_acc.clone()
            dist.reduce(reduced_loss, dst = 0)
            if rank == 0:
                loss_item = reduced_loss.item() / world_size
        else:
            loss_item = loss_acc.item()
        if rank == 0:
            if cfg.train.verbose and (step + 1) % (cfg.train.train_verbose_step) == 0:
                print(f'\r[{cfg.optimizer.optimizer_name}] Step: {step + 1}, '
                    f'step_loss: {loss_item:.3f}, ', 
                    end='\r\n', flush=True)
            lr_list = []
            for optimizer in optimizer_class.optimizers:
                lr_list.append(optimizer.param_groups[0]['lr'])
            run.log({"Train Step Loss": loss_item, "embedding_lr": lr_list[0], "other_lr": lr_list[1]}, step=step)
        if cfg.train.DDP:
            dist.barrier()

        # Wait for the validation to finish
        if cfg.train.DDP:
            dist.barrier()

    # Cleanup monitoring hooks
    if monitor is not None and rank == 0:
        print("Cleaning up monitoring hooks...")
        monitor.cleanup_hooks()

    # Wait for all processes to finish monitoring cleanup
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