import sys
import os
import hydra
from omegaconf import DictConfig, OmegaConf
from pathlib import Path

import torch
import torch.nn as nn
from src.utils.data_utils import load_train_test_loaders
from src.utils.utils import *
from src.utils.monitor_utils import TrainingMonitor
from src.utils.nan_detector import NaNDetector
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

    if rank == 0:
        # Login to WandB (required in no-tty SLURM batch environment)
        wandb.login(key='8617cedd3e7d7fb43dddae8a5012433c8ec64b05', relogin=True)
        timestamp = datetime.datetime.now().strftime("%m%d_%H%M")

        # Set WandB directory to logs/wandb (relative path for portability)
        wandb_dir = Path(__file__).parent / "logs" / "wandb"
        wandb_dir.mkdir(parents=True, exist_ok=True)

        run = wandb.init(
            entity = 'ParameterEfficient_Landing',
            project=f'Hyperparam_Tuning_{cfg.model.model_name}_{cfg.dataset.dataset_name}',
            name=f'{cfg.optimizer.optimizer_name}_Time:{timestamp}',
            reinit=True,
            resume="never",  # 显式禁止恢复
            dir = str(wandb_dir),
        )
        wandb_config = dict(wandb.config)
    else:
        run = None
        wandb_config = None

    if cfg.train.DDP:
        dist.barrier(device_ids=[local_rank])
        obj_list = [wandb_config]
        dist.broadcast_object_list(obj_list, src=0)
        wandb_config = obj_list[0]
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
    # param in Riemannian Muon
    if 'landing_lambda' in wandb_config:
        cfg.optimizer.landing_lambda = wandb_config['landing_lambda']

    # constraint type in Riemannian Muon
    if 'constraint_type' in wandb_config:
        cfg.optimizer.constraint_type = wandb_config['constraint_type']

    OmegaConf.resolve(cfg)
    if rank == 0:
        config_dict = OmegaConf.to_container(cfg, resolve=True)
        wandb.config.update(config_dict)
    if cfg.train.randomlized == True:
        # Set different seeds for different processes to ensure diversity
        seed_everything(cfg.train.seed + rank)
    # Load the model and DDP model
    warnings.filterwarnings("ignore")
    model = get_LLM_network(cfg.model).to(device)
    # Get constraint parameters from optimizer config (if specified)
    constraint_type = getattr(cfg.optimizer, 'constraint_type', None)
    radius_scale = getattr(cfg.optimizer, 'radius_scale', None)
    qkv_split = getattr(cfg.optimizer, 'qkv_split', False)
    model.init_weights(constraint_type=constraint_type, radius_scale=radius_scale, qkv_split=qkv_split)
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
            print("Registering QK logits hooks for monitoring...")
            monitor.register_qk_logits_hooks(model)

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

    # Initialize checkpoint saving
    checkpoint_enabled = cfg.train.get('checkpoint', {}).get('enabled', False)
    checkpoint_dir = None
    checkpoint_steps = set()
    if checkpoint_enabled and rank == 0:
        # Create checkpoint directory with timestamp: {HH}_{DD}_{MM}
        timestamp = datetime.datetime.now().strftime("%H_%d_%m")
        checkpoint_base = cfg.train.checkpoint.get('save_dir', './checkpoints')
        checkpoint_dir = Path(checkpoint_base) / timestamp
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        print(f"Checkpoint saving enabled. Directory: {checkpoint_dir}")

        # Calculate milestone steps (0%, 25%, 50%, 75%, 100%)
        train_steps = cfg.train.train_steps
        checkpoint_steps = {
            0,                           # Initial (before training)
            train_steps // 4,            # 25%
            train_steps // 2,            # 50%
            3 * train_steps // 4,        # 75%
            train_steps - 1              # Final (100%)
        }
        print(f"Checkpoint milestones: {sorted(checkpoint_steps)}")

    def save_checkpoint(step, name=None):
        """Save checkpoint at the given step."""
        if not checkpoint_enabled or rank != 0:
            return

        if name is None:
            name = f"step_{step}.pt"

        checkpoint_path = checkpoint_dir / name
        checkpoint = {
            'step': step,
            'model_state_dict': model.module.state_dict() if cfg.train.DDP else model.state_dict(),
            'optimizer_state_dict': optimizer_class.state_dict(),
            'lr_schedulers': [sched.state_dict() for sched in lr_scheduler_list],
            'config': OmegaConf.to_container(cfg),
        }
        torch.save(checkpoint, checkpoint_path)
        print(f"[Checkpoint] Saved checkpoint at step {step}: {checkpoint_path}")

    if rank == 0:
        print("Training process start!")

    # Save initial checkpoint (step 0, before training)
    if checkpoint_enabled and rank == 0 and 0 in checkpoint_steps:
        save_checkpoint(0, "initial.pt")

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

        # Save checkpoint at milestone steps
        if checkpoint_enabled and rank == 0 and step in checkpoint_steps and step != 0:
            if step == cfg.train.train_steps - 1:
                save_checkpoint(step, "final.pt")
            else:
                save_checkpoint(step)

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


if __name__ == "__main__":
    main()