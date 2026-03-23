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
from optimizers.utils import *
from optimizers.utils.utils import get_optimizer_and_lr_scheduler, setup_rank_logger
import wandb
import time
import datetime
from torch.nn.parallel import DistributedDataParallel
from torch import distributed as dist
from torch.distributed.elastic.multiprocessing.errors import record
import math
import warnings


def compute_global_gradient_metrics(model):
    """Compute global gradient statistics for monitoring."""
    all_grads = []
    for param in model.parameters():
        if param.grad is not None:
            all_grads.append(param.grad.data.view(-1))

    if not all_grads:
        return None

    flat_grads = torch.cat(all_grads)
    rms_norm = torch.sqrt(torch.mean(flat_grads ** 2)).item()
    variance = torch.var(flat_grads).item()
    snr = rms_norm / (math.sqrt(variance) + 1e-8)
    del flat_grads, all_grads

    return {
        'gradient_rms_norm': rms_norm,
        'gradient_variance': variance,
        'gradient_snr': snr
    }


@record
@hydra.main(config_path="config", config_name="train_config", version_base="1.2")
def main(cfg: DictConfig):
    # Validate resume config
    resume_enabled = cfg.train.get('resume', {}).get('enabled', False)
    resume_ckpt_path = cfg.train.get('resume', {}).get('checkpoint_path', '')
    if not resume_enabled or not resume_ckpt_path:
        raise ValueError("resume_train.py requires train.resume.enabled=true and train.resume.checkpoint_path set")

    # Start DDP if required in training config
    if cfg.train.DDP:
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

    # Load checkpoint on rank 0 first to get wandb_run_id and start_step
    checkpoint_data = None
    start_step = 0
    saved_wandb_run_id = None

    if rank == 0:
        print(f"[Resume] Loading checkpoint from: {resume_ckpt_path}")
        checkpoint_data = torch.load(resume_ckpt_path, map_location=device, weights_only=False)
        start_step = checkpoint_data['step'] + 1
        saved_wandb_run_id = checkpoint_data.get('wandb_run_id', None)
        print(f"[Resume] Resuming from step {start_step} (checkpoint saved at step {checkpoint_data['step']})")

        # Config consistency check
        saved_cfg = checkpoint_data.get('config', {})
        if saved_cfg.get('optimizer', {}).get('optimizer_name') != cfg.optimizer.optimizer_name:
            print(f"[Resume WARNING] Optimizer changed: {saved_cfg.get('optimizer', {}).get('optimizer_name')} -> {cfg.optimizer.optimizer_name}")
        if saved_cfg.get('train', {}).get('train_steps') != cfg.train.train_steps:
            print(f"[Resume WARNING] train_steps changed: {saved_cfg.get('train', {}).get('train_steps')} -> {cfg.train.train_steps}")

    # Broadcast start_step to all ranks
    if cfg.train.DDP:
        start_step_tensor = torch.tensor(start_step, device=device, dtype=torch.long)
        dist.broadcast(start_step_tensor, src=0)
        start_step = start_step_tensor.item()

    # WandB initialization — resume existing run
    constraint = cfg.optimizer.get('constraint_type', None)
    radius_scale = cfg.optimizer.get('radius_scale', None)
    if rank == 0:
        wandb.login(key='8617cedd3e7d7fb43dddae8a5012433c8ec64b05', relogin=True)

        wandb_dir = Path(__file__).parent / "logs" / "wandb"
        wandb_dir.mkdir(parents=True, exist_ok=True)

        if saved_wandb_run_id:
            print(f"[Resume] Resuming WandB run: {saved_wandb_run_id}")
            run = wandb.init(
                entity='ParameterEfficient_Landing',
                project=cfg.train.wandb_project,
                id=saved_wandb_run_id,
                resume="must",
                dir=str(wandb_dir),
            )
        else:
            # Fallback: start a new run if no wandb_run_id in checkpoint
            timestamp = datetime.datetime.now().strftime("%m%d_%H%M")
            print(f"[Resume WARNING] No wandb_run_id in checkpoint, starting new run")
            run = wandb.init(
                entity='ParameterEfficient_Landing',
                project=cfg.train.wandb_project,
                name=f'RESUMED_{cfg.optimizer.optimizer_name}_{constraint}_lr:{cfg.optimizer.learning_rate}_c:{radius_scale}_Time:{timestamp}',
                reinit=True,
                dir=str(wandb_dir),
            )
        # Use custom step metric to avoid monotonicity warnings on resume
        wandb.define_metric("global_step")
        wandb.define_metric("*", step_metric="global_step")

        wandb_run_id = run.id
        config_dict = OmegaConf.to_container(cfg, resolve=True)
        wandb.config.update(config_dict, allow_val_change=True)
    else:
        run = None
        wandb_run_id = None

    if cfg.train.fixed_seed == True:
        seed_everything(cfg.train.seed + rank)

    # Load the model
    warnings.filterwarnings("ignore")
    model = get_LLM_network(cfg.model).to(device)
    model.init_weights(constraint_type=constraint, radius_scale=radius_scale)
    if rank == 0:
        print(f"[Rank {local_rank}] Model created. Parameter count: {sum(p.numel() for p in model.parameters()) / 1e6} M")

    # Compile model
    model = torch.compile(model)

    if cfg.train.DDP:
        print(f"[Rank {rank}] About to initialize DDP...")
        sys.stdout.flush()

    if cfg.train.DDP:
        model = DistributedDataParallel(model, device_ids=[local_rank])

    if cfg.train.DDP:
        print(f"[Rank {rank}] DDP initialization completed")
        sys.stdout.flush()

    # Load dataset
    train_loader, val_loader = load_train_test_loaders(cfg)
    train_iter = iter(train_loader)

    # Create optimizer and scheduler (fresh, then load state)
    optimizer_class, lr_scheduler_list = get_optimizer_and_lr_scheduler(
        model=model, cfg=cfg, total_steps=cfg.train.train_steps
    )

    # Restore model, optimizer, and scheduler states from checkpoint
    if rank == 0:
        # Load checkpoint on non-rank-0 processes too
        pass

    # All ranks need to load checkpoint for model weights (DDP requires consistent state)
    if checkpoint_data is None:
        checkpoint_data = torch.load(resume_ckpt_path, map_location=device, weights_only=False)

    # Restore model state
    if cfg.train.DDP:
        model.module.load_state_dict(checkpoint_data['model_state_dict'])
    else:
        model.load_state_dict(checkpoint_data['model_state_dict'])

    # Restore optimizer state
    optimizer_class.load_state_dict(checkpoint_data['optimizer_state_dict'])

    # Restore LR scheduler states
    for sched, state in zip(lr_scheduler_list, checkpoint_data['lr_schedulers']):
        sched.load_state_dict(state)

    if rank == 0:
        # Print restored LR values for verification
        for i, sched in enumerate(lr_scheduler_list):
            print(f"[Resume] Scheduler {i} restored LR: {sched.get_last_lr()}")

    # Free checkpoint data
    del checkpoint_data
    torch.cuda.empty_cache()

    # Initialize training monitor
    monitor = None
    if cfg.train.monitor_enabled:
        monitor_interval = cfg.train.get('monitor_interval', 200)
        monitor = TrainingMonitor(monitor_interval=monitor_interval, rank=rank)
        if rank == 0:
            print(f"Initializing training monitor (interval={monitor_interval})...")

    if cfg.train.use_bf16 and rank == 0:
        print(f"\n{'='*80}")
        print(f"Mixed Precision Training Enabled (BFloat16)")
        print(f"{'='*80}\n")
    elif rank == 0:
        print(f"Mixed precision training disabled (using FP32)")

    # Initialize checkpoint saving
    checkpoint_enabled = cfg.train.get('checkpoint', {}).get('enabled', False)
    checkpoint_dir = None
    checkpoint_interval = cfg.train.checkpoint.get('interval', 500)
    if checkpoint_enabled and rank == 0:
        checkpoint_base = cfg.train.checkpoint.get('save_dir', './checkpoints')
        date_str = datetime.datetime.now().strftime("%m-%d")
        checkpoint_dir = Path(checkpoint_base) / date_str / f"{cfg.model.model_name}_{cfg.optimizer.optimizer_name}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        print(f"Checkpoint saving enabled. Directory: {checkpoint_dir}, interval: {checkpoint_interval} steps")

    def save_checkpoint(step):
        """Save checkpoint at the given step, overwriting latest.pt."""
        if not checkpoint_enabled or rank != 0:
            return

        checkpoint_path = checkpoint_dir / "latest.pt"
        checkpoint = {
            'step': step,
            'model_state_dict': model.module.state_dict() if cfg.train.DDP else model.state_dict(),
            'optimizer_state_dict': optimizer_class.state_dict(),
            'lr_schedulers': [sched.state_dict() for sched in lr_scheduler_list],
            'wandb_run_id': wandb_run_id,
            'config': OmegaConf.to_container(cfg),
        }
        torch.save(checkpoint, checkpoint_path)
        print(f"[Checkpoint] Saved checkpoint at step {step}: {checkpoint_path}")

    if rank == 0:
        print(f"[Resume] Training resuming from step {start_step} to {cfg.train.train_steps}")

    ############### Training Loop ###############

    for step in range(start_step, cfg.train.train_steps):
        last_step = (step == cfg.train.train_steps - 1)
        model.train()
        loss_acc = 0

        # Do the validation on multiple GPUs
        if (step % cfg.train.val_iters == 0) or last_step:
            val_loss = 0.0
            model.eval()
            val_iter = iter(val_loader)
            if rank == 0:
                print('Validating...')
            val_steps = cfg.train.val_steps
            assert val_steps > 0, "eval_tokens too small compared to test_batch_size and block_size."
            with torch.no_grad():
                with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=cfg.train.use_bf16):
                    for val_step in range(val_steps):
                        inputs, targets = next(val_iter)
                        inputs, targets = inputs.to(device), targets.to(device)
                        loss = model(inputs, targets=targets)
                        val_loss += loss.item() / val_steps
                        del inputs, targets, loss
            if cfg.train.DDP:
                val_loss_tensor = torch.tensor(val_loss, device=device)
                dist.reduce(val_loss_tensor, dst=0)
                if rank == 0:
                    val_loss = val_loss_tensor.item() / world_size
                    run.log({"global_step": step, "Test Loss": val_loss})
            else:
                run.log({"global_step": step, "Test Loss": val_loss.item()})
            model.train()

        # Release temporary memory from validation
        torch.cuda.empty_cache()

        # Determine if this is a monitoring step
        should_monitor_step = (monitor is not None and monitor.should_monitor(step))

        for micro_step in range(cfg.train.gradient_accumulation_steps):
            inputs, targets = next(train_iter)
            inputs, targets = inputs.to(device), targets.to(device)
            if cfg.train.DDP:
                model.require_backward_grad_sync = (micro_step == cfg.train.gradient_accumulation_steps - 1)

            # Forward pass with mixed precision
            with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=cfg.train.use_bf16):
                loss = model(inputs, targets=targets)

            # Scale loss for gradient accumulation
            loss = loss / cfg.train.gradient_accumulation_steps

            loss_acc += loss.detach()

            # Backward pass
            loss.backward()

        if should_monitor_step:
            monitor_inputs = inputs.detach()
            monitor_targets = targets.detach()

        del inputs, targets, loss

        # Gradient clipping
        if cfg.train.global_clip_value != 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.global_clip_value)

        # Compute and log global gradient metrics (after clipping, before optimizer step)
        if rank == 0:
            grad_metrics = compute_global_gradient_metrics(model)
            if grad_metrics is not None:
                run.log({
                    "global_step": step,
                    "gradient_rms_norm": grad_metrics['gradient_rms_norm'],
                    "gradient_variance": grad_metrics['gradient_variance'],
                    "gradient_snr": grad_metrics['gradient_snr']
                })

                # NaN/Inf check on gradient metrics
                if (math.isnan(grad_metrics['gradient_rms_norm']) or math.isinf(grad_metrics['gradient_rms_norm'])
                    or math.isnan(grad_metrics['gradient_variance']) or math.isinf(grad_metrics['gradient_variance'])):
                    print(f"[FATAL] NaN/Inf detected in gradient metrics at step {step}: {grad_metrics}")
                    print(f"[FATAL] Terminating training.")
                    if cfg.train.DDP:
                        dist.destroy_process_group()
                    sys.exit(1)

        # Perform monitoring
        if should_monitor_step:
            raw_model = model.module._orig_mod if cfg.train.DDP else model._orig_mod
            monitor.register_monitoring_hooks(raw_model)
            with torch.no_grad():
                with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=cfg.train.use_bf16):
                    raw_model(monitor_inputs, targets=monitor_targets)
            del monitor_inputs, monitor_targets
            monitor.full_monitoring_step(model, optimizer_class, step)
            monitor.unregister_monitoring_hooks()
            torch.cuda.empty_cache()

        # Synchronize after monitoring to prevent ranks from diverging
        if cfg.train.DDP:
            dist.barrier()

        # Optimizer step
        optimizer_class.step()

        optimizer_class.zero_grad(set_to_none=True)
        if cfg.train.use_lrschedule:
            for lr_scheduler in lr_scheduler_list:
                lr_scheduler.step()


        if cfg.train.DDP:
            reduced_loss = loss_acc.clone()
            dist.reduce(reduced_loss, dst=0)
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
            run.log({"global_step": step, "Train Step Loss": loss_item, "embedding_lr": lr_list[0], "other_lr": lr_list[1]})
        if cfg.train.DDP:
            dist.barrier()

        # Save checkpoint at regular intervals (overwrites latest.pt)
        if checkpoint_enabled and rank == 0 and (step + 1) % checkpoint_interval == 0:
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
