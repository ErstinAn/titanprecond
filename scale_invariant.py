"""
Scale Invariance Verification during Training.

Verifies the scale invariance property of RMSNorm architectures:
for a GPT model with RMSNorm, scaling Linear weights by c and resetting
RMSNorm weights to 1 (keeping embedding and lm_head unchanged) should
leave the loss unchanged, since RMSNorm normalization cancels the scaling.

At milestones (0%, 33%, 66%, 100%), validates with c = 1, 2, 4, 8, 16
and logs results to WandB.
"""

import sys
import os
import copy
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


def scale_model_weights(raw_model, c):
    """Scale model weights for scale invariance verification.

    - nn.Linear inside transformer blocks: weight *= c
    - nn.RMSNorm: weight reset to 1 (pure RMS normalization, eliminating
      learned parameter interference with the scale invariance property)
    - Embedding (wte) and lm_head: unchanged
    """
    for name, module in raw_model.named_modules():
        # Skip embedding and lm_head
        if 'wte' in name or 'lm_head' in name:
            continue
        if isinstance(module, nn.Linear):
            module.weight.data.mul_(c)
        elif isinstance(module, nn.RMSNorm):
            module.weight.data.fill_(1/c)


def run_scale_invariance_check(raw_model, val_loader, device, cfg, step, run):
    """Run scale invariance verification at a given training step.

    Uses a deep copy of the model so the training model's parameters,
    torch.compile state, and training mode are never modified.

    For each scalar c in {1, 2, 3, 4, 5, 10}:
    1. Restore original weights on the copy
    2. Apply scaling (Linear *= c, RMSNorm weight reset to 1)
    3. Run validation
    4. Log results to WandB
    """
    scalars = [1, 2, 3, 4, 5, 10]
    train_steps = cfg.train.train_steps
    pct = round(step / max(train_steps - 1, 1) * 100)

    # Deep copy: fully independent model, training model is NEVER touched
    check_model = copy.deepcopy(raw_model)
    check_model.eval()
    original_state = {k: v.clone() for k, v in check_model.state_dict().items()}

    results = {}
    for c in scalars:
        check_model.load_state_dict(original_state)
        scale_model_weights(check_model, c)
        val_loss = 0.0
        val_iter = iter(val_loader)
        val_steps = cfg.train.val_steps
        with torch.no_grad():
            with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=cfg.train.use_bf16):
                for _ in range(val_steps):
                    inputs, targets = next(val_iter)
                    inputs, targets = inputs.to(device), targets.to(device)
                    loss = check_model(inputs, targets=targets)
                    val_loss += loss.item() / val_steps
                    del inputs, targets, loss
        results[c] = val_loss

    del check_model, original_state

    # Print results
    print(f"\n{'='*60}")
    print(f"Scale Invariance Check at {pct}% (step {step})")
    print(f"{'='*60}")
    print(f"{'c':>6s} | {'val_loss':>12s} | {'diff_from_c1':>12s}")
    print(f"{'-'*6}-+-{'-'*12}-+-{'-'*12}")
    base_loss = results[1]
    for c, loss in results.items():
        diff = loss - base_loss
        print(f"{c:>6d} | {loss:>12.6f} | {diff:>+12.6f}")
    print(f"{'='*60}\n")

    # Log to WandB
    if run is not None:
        table = wandb.Table(
            data=[[c, loss] for c, loss in results.items()],
            columns=["scale_factor_c", "val_loss"]
        )
        run.log({
            f"scale_invariance/step_{step}_({pct}%)": wandb.plot.line(
                table, "scale_factor_c", "val_loss",
                title=f"Scale Invariance Check at {pct}% (step {step})"
            )
        })

    torch.cuda.empty_cache()


@record
@hydra.main(config_path="config", config_name="train_config", version_base="1.2")
def main(cfg: DictConfig):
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

    # Wandb log in and initialization
    constraint = cfg.optimizer.get('constraint_type', None)
    radius_scale = cfg.optimizer.get('radius_scale', None)
    if rank == 0:
        wandb.login(key='8617cedd3e7d7fb43dddae8a5012433c8ec64b05', relogin=True)
        timestamp = datetime.datetime.now().strftime("%m%d_%H%M")

        wandb_dir = Path(__file__).parent / "logs" / "wandb"
        wandb_dir.mkdir(parents=True, exist_ok=True)

        run = wandb.init(
            entity = 'ParameterEfficient_Landing',
            project=cfg.train.wandb_project,
            name=f'{cfg.optimizer.optimizer_name}_{constraint}_lr:{cfg.optimizer.learning_rate}_c:{radius_scale}_Time:{timestamp}',
            reinit=True,
            resume="never",
            dir = str(wandb_dir),
        )
        config_dict = OmegaConf.to_container(cfg, resolve=True)
        wandb.config.update(config_dict, allow_val_change=True)
    else:
        run = None

    if cfg.train.fixed_seed == True:
        seed_everything(cfg.train.seed + rank)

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

    # Load the dataset and loss function
    train_loader, val_loader = load_train_test_loaders(cfg)
    train_iter = iter(train_loader)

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

    # Initialize NaN detector
    enable_nan_detection = cfg.train.get('enable_nan_detection', False)
    nan_detector = NaNDetector(enabled=enable_nan_detection, verbose=True, rank=rank)
    if rank == 0 and enable_nan_detection:
        print(f"NaN detection enabled. Will check for numerical instabilities during training.")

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
        timestamp = datetime.datetime.now().strftime("%H_%d_%m")
        checkpoint_base = cfg.train.checkpoint.get('save_dir', './checkpoints')
        checkpoint_dir = Path(checkpoint_base) / timestamp
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        print(f"Checkpoint saving enabled. Directory: {checkpoint_dir}")

        train_steps = cfg.train.train_steps
        checkpoint_steps = {
            0,
            train_steps // 4,
            train_steps // 2,
            3 * train_steps // 4,
            train_steps - 1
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

    # Compute scale invariance verification milestones
    train_steps = cfg.train.train_steps
    verification_steps = {
        0,                              # 0%
        20,               # 33%
        40,           # 66%
        80                 # 100%
    }
    if rank == 0:
        print(f"Scale invariance verification milestones: {sorted(verification_steps)}")

    if rank == 0:
        print("Training process start!")

    # Save initial checkpoint (step 0, before training)
    if checkpoint_enabled and rank == 0 and 0 in checkpoint_steps:
        save_checkpoint(0, "initial.pt")

    ############### Training Loop ###############

    for step in range(cfg.train.train_steps):
        last_step = (step == cfg.train.train_steps - 1)
        model.train()
        loss_acc = 0

        # Validation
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
                    run.log({"Test Loss": val_loss}, step=step)
            else:
                run.log({"Test Loss": val_loss}, step=step)
            model.train()

        # Scale invariance check at verification milestones (rank 0 only)
        if rank == 0 and step in verification_steps:
            raw_model = model.module._orig_mod if cfg.train.DDP else model._orig_mod
            run_scale_invariance_check(raw_model, val_loader, device, cfg, step, run)

        if cfg.train.DDP:
            dist.barrier()

        # Release temporary memory from validation
        torch.cuda.empty_cache()

        # Determine if this is a monitoring step
        should_monitor_step = (monitor is not None and monitor.should_monitor(step))

        for micro_step in range(cfg.train.gradient_accumulation_steps):
            inputs, targets = next(train_iter)
            inputs, targets = inputs.to(device), targets.to(device)
            if cfg.train.DDP:
                model.require_backward_grad_sync = (micro_step == cfg.train.gradient_accumulation_steps - 1)

            with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=cfg.train.use_bf16):
                loss = model(inputs, targets=targets)

            loss = loss / cfg.train.gradient_accumulation_steps

            if nan_detector.enabled and (torch.isnan(loss).any() or torch.isinf(loss).any()):
                if rank == 0:
                    print(f"NaN/Inf detected at step {step}, micro_step {micro_step}")
                sys.exit(1)

            loss_acc += loss.detach()
            loss.backward()

        if should_monitor_step:
            monitor_inputs = inputs.detach()
            monitor_targets = targets.detach()

        del inputs, targets, loss

        # Gradient clipping
        if cfg.train.global_clip_value != 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.global_clip_value)

        # Compute and log global gradient metrics
        if rank == 0:
            grad_metrics = compute_global_gradient_metrics(model)
            if grad_metrics is not None:
                run.log({
                    "gradient_rms_norm": grad_metrics['gradient_rms_norm'],
                    "gradient_variance": grad_metrics['gradient_variance'],
                    "gradient_snr": grad_metrics['gradient_snr']
                }, step=step)

        # Monitoring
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

        # Synchronize after monitoring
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

    if cfg.train.DDP:
        dist.barrier()


if __name__ == "__main__":
    main()
