import sys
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
from LLMmodels.utils.monitor_utils import TrainingMonitor
import pdb
import wandb
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.distributed.elastic.multiprocessing.errors import record
import warnings
import math
from optimizers.utils.ddp_verification import verify_data_distribution, verify_model_sync
import datetime


@record
@hydra.main(config_path="config", config_name="train_config", version_base="1.2")
def main(cfg: DictConfig):
    if cfg.train.DDP:
        # Get local_rank from environment variable set by torchrun
        # Initialize the process group
        local_rank = int(os.environ["LOCAL_RANK"])
        global_rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        dist.init_process_group(
            backend="nccl",
            init_method = "env://",
            world_size = world_size,
            rank = global_rank)
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        rank = dist.get_rank()
    else:
        rank = 0
        local_rank = 0
        world_size = 1
        device = torch.device(cfg.train.device)
    if cfg.train.logging == True:
        logger = setup_rank_logger(rank, f'log the info from rank:{rank}')

    if rank == 0:
        hydra_cfg = hydra.core.hydra_config.HydraConfig.get()
        timestamp = datetime.datetime.now().strftime("%m%d_%H%M")
        run = wandb.init(
            entity = 'AdaShampoo',
            project=f'Hyperparam_Tuning_{cfg.model.model_name}_{cfg.dataset.dataset_name}',
            name=f'Optimizer:{cfg.optimizer.optimizer_name}_Time:{timestamp}',
            dir = hydra_cfg.runtime.output_dir
        )
        wandb_config = dict(wandb.config)
    else:
        run = None
        wandb_config = None
    if cfg.train.DDP:
        dist.barrier()
    if cfg.train.DDP:
        obj_list = [wandb_config]
        dist.broadcast_object_list(obj_list, src=0)
        wandb_config = obj_list[0]
        if cfg.train.logging == True:
            logger.info(f'===== Tuning Process logg =====')
            logger.info(f'Optimizer: {cfg.optimizer.optimizer_name} with hyperparam: {wandb_config}')
        # Set the Tuning hyperparameters
        # ---------------------------------training hyperparam ---------------------------------------
    assert wandb_config is not None 
    # hyperparam in traning:
    if 'optimizer_name' in wandb_config:
        cfg.optimizer.optimizer_name = wandb_config['optimizer_name']
    if 'seed' in wandb_config:
        cfg.train.seed = wandb_config['seed']
    if 'grad_clip_value' in wandb_config:
        cfg.train.global_clip_value = wandb_config['grad_clip_value']
    # param in optimizer
    if 'lr' in wandb_config:
        cfg.optimizer.learning_rate = wandb_config['lr']
    # if 'weight_decay' in wandb_config:
    #     cfg.optimizer.weight_decay = wandb_config['weight_decay']
    # if 'beta1' in wandb_config:
    #     cfg.optimizer.beta1 = wandb_config['beta1']
    if 'beta2' in wandb_config:
        cfg.optimizer.beta2 = wandb_config['beta2']
    if 'damping' in wandb_config:
        cfg.optimizer.damping = wandb_config['damping']
    if 'update_freq' in wandb_config:
        cfg.optimizer.update_freq = wandb_config['update_freq']
    # if 'qk_layer' in wandb_config:
    #     cfg.optimizer.qk_layer = wandb_config['qk_layer']
    # if 'inverse_order' in wandb_config:
    #     cfg.optimizer.inverse_order = wandb_config['inverse_order']
    
    # param in scheduler
    if 'warmup_steps' in wandb_config:
        cfg.train.warmup_steps = wandb_config['warmup_steps']
    if 'warmup_factor' in wandb_config:
        cfg.train.warmup_factor = wandb_config['warmup_factor']
    if 'scheduler_pct_start' in wandb_config:
        cfg.scheduler.pct_start = wandb_config['scheduler_pct_start']
    if 'lrscheduler_decay' in wandb_config:
        cfg.scheduler.eta_min = wandb_config['lrscheduler_decay']
    if 'matalg_steps' in wandb_config:
        cfg.optimizer.matalg_steps = wandb_config['matalg_steps']
    if 'rank' in wandb_config:
        cfg.optimizer.rank = wandb_config['rank']
    # param in Manifold Muon
    if 'landing_lambda' in wandb_config:
        cfg.optimizer.landing_lambda = wandb_config['landing_lambda']

    # precondition side for asgo
    if 'PredSide' in wandb_config:
        cfg.optimizer.precond_side = wandb_config['PredSide']

    OmegaConf.resolve(cfg)
    if rank == 0:
        config_dict = OmegaConf.to_container(cfg, resolve=True)
        wandb.config.update(config_dict)
    if cfg.train.randomlized == True:
        seed_everything(cfg.train.seed + rank)
    # Set plot for wandb
    if cfg.train.logging == True:
        logger.info(f'===== Train process starts =====')
        logger.info(f'Model: {cfg.model.model_name}, Dataset: {cfg.dataset.dataset_name}, Optimizer: {cfg.optimizer.optimizer_name}')

    if rank == 0:
        print(f'clip value is {cfg.train.global_clip_value} and beta2 is {cfg.optimizer.beta2}')
    # Load the model and DDP model
    warnings.filterwarnings("ignore")
    model = get_LLM_network(cfg.model).to(device)
    if cfg.train.DDP:
            model = DistributedDataParallel(model, device_ids=[local_rank])
    
    # Load the dataset and loss function
    
    train_loader, val_loader = load_train_test_loaders(cfg)
    train_iter = iter(train_loader)
    val_iter = iter(val_loader)
    criterion = nn.CrossEntropyLoss(ignore_index=-1)

    # Don't need to do special initialization for Optimizer
    
    optimizer_class, lr_scheduler_list = get_optimizer_and_lr_scheduler(
        model = model, cfg = cfg, total_steps=cfg.train.train_steps
    )

    monitor = None
    if cfg.train.logging:
        monitor_interval = cfg.train.get('monitor_interval', 200)
        monitor = TrainingMonitor(monitor_interval=monitor_interval, rank=rank)
        if rank == 0:
            print(f"Initializing training monitor (interval={monitor_interval})...")
            print("Registering activation hooks for monitoring...")
            monitor.register_activation_hooks(model)

    # Train and Validate process start:

    for step in range(cfg.train.train_steps):
        model.train()
        loss_acc = 0
        try:
            for micro_step in range(cfg.train.gradient_accumulation_steps):
                inputs, targets = next(train_iter)
                inputs, targets = inputs.to(device), targets.to(device)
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
            optimizer_class.step()

            if monitor is not None:
                monitor.full_monitoring_step(model, optimizer_class, step)
            
            optimizer_class.zero_grad(set_to_none=True)
            for lr_scheduler in lr_scheduler_list:
                lr_scheduler.step()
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
        except Exception as e:
            if rank == 0:
                wandb.log({"Train_Step_Loss": 1e4})
            raise Exception("Error in training") from e
        # Wait for the validation to finish
        if cfg.train.DDP:
            dist.barrier()


if __name__ == "__main__":
    main()