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


def compute_global_gradient_metrics(model):
    """Compute global gradient statistics for monitoring.

    Uses streaming sums to avoid allocating a large flat tensor of all gradients.

    Returns:
        dict with keys:
        - gradient_rms_norm: RMS of all gradient elements
        - gradient_variance: Variance of all gradient elements
        - gradient_snr: Signal-to-Noise Ratio (RMS norm / sqrt(variance))
    """
    sum_sq = 0.0
    sum_val = 0.0
    count = 0
    for param in model.parameters():
        if param.grad is not None:
            g = param.grad.data
            sum_sq += (g ** 2).sum().item()
            sum_val += g.sum().item()
            count += g.numel()

    if count == 0:
        return None

    mean_sq = sum_sq / count
    mean = sum_val / count
    rms_norm = math.sqrt(mean_sq)
    variance = mean_sq - mean ** 2

    snr = rms_norm / (math.sqrt(max(variance, 0)) + 1e-8)

    return {
        'gradient_rms_norm': rms_norm,
        'gradient_variance': variance,
        'gradient_snr': snr
    }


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
    constraint = cfg.optimizer.get('constraint_type', None)
    radius_scale = cfg.optimizer.get('radius_scale', None)
    if rank == 0:
        wandb.login(key='8617cedd3e7d7fb43dddae8a5012433c8ec64b05', relogin=True)
        timestamp = datetime.datetime.now().strftime("%m%d_%H%M")

        # Set WandB directory to log files/wandb (relative path for portability)
        wandb_dir = Path(__file__).parent / "logs" / "wandb"
        wandb_dir.mkdir(parents=True, exist_ok=True)

        run = wandb.init(
            entity = 'ParameterEfficient_Landing',
            # project=f'Train {cfg.model.model_name} on {cfg.dataset.dataset_name}',
            project=cfg.train.wandb_project,
            # project='AdaShampoo',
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
        # Set different seeds for different processes to ensure diversity
        seed_everything(cfg.train.seed + rank)
    # Load the model and DDP model
    warnings.filterwarnings("ignore")
    model = get_LLM_network(cfg.model).to(device)
    # Get constraint parameters from optimizer config (if specified)
    model.init_weights(constraint_type=constraint, radius_scale=radius_scale)
    # if rank == 0:
    #     print_paramwise_parameters(model)
    #     pdb.set_trace()
    if rank == 0:
        print(f"[Rank {local_rank}] Model created. Parameter count: {sum(p.numel() for p in model.parameters()) / 1e6} M")

    # Compile model for faster training (forward + loss fused into one graph)
    model = torch.compile(model)

    if cfg.train.DDP:                                                                                                   
      print(f"[Rank {rank}] About to initialize DDP...")                                                              
      import sys; sys.stdout.flush()                                                                                  
                                                                                                                      
    if cfg.train.DDP:                                                                                                   
        model = DistributedDataParallel(model, device_ids=[local_rank])                                                 
                                                                                                                        
    if cfg.train.DDP:                                                                                                   
        print(f"[Rank {rank}] DDP initialization completed")                                                            
        import sys; sys.stdout.flush()  
    # Load the dataset and loss function
    train_loader, val_loader = load_train_test_loaders(cfg)
    train_iter = iter(train_loader)
    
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

    # Initialize NaN detector (especially important when model.normalize=False)
    enable_nan_detection = cfg.train.get('enable_nan_detection', False)
    nan_detector = NaNDetector(
        enabled=enable_nan_detection, verbose=True, rank=rank,
        log_file="nan_detection.log" if (enable_nan_detection and rank == 0) else None
    )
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
            if rank == 0:
                print('Validating...')
            # val_steps = cfg.train.eval_tokens // (cfg.train.test_batch_size * cfg.model.block_size * world_size)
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
                run.log({"Test Loss": val_loss.item()}, step=step)
            model.train()
            # Release temporary memory from validation
            torch.cuda.empty_cache()

        # Determine if this is a monitoring step
        should_monitor_step = (monitor is not None and monitor.should_monitor(step))

        # ① PRE-FORWARD WEIGHT CHECK — collective
        if nan_detector.enabled:
            has_bad, _layer = nan_detector.check_all_weights(model, step, "BEFORE forward")
            if cfg.train.DDP:
                _flag = torch.tensor([1.0 if has_bad else 0.0], device=device)
                dist.all_reduce(_flag, op=dist.ReduceOp.MAX)
                any_bad = _flag.item() > 0
            else:
                any_bad = has_bad
            if any_bad:
                if cfg.train.DDP:
                    dist.barrier()
                nan_detector.close()
                sys.exit(1)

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

            # ② LOSS CHECK — collective (all ranks must participate in all_reduce)
            if nan_detector.enabled:
                local_loss_bad = (torch.isnan(loss).any().item() or torch.isinf(loss).any().item())
                if cfg.train.DDP:
                    _flag = torch.tensor([1.0 if local_loss_bad else 0.0], device=device)
                    dist.all_reduce(_flag, op=dist.ReduceOp.MAX)
                    any_loss_bad = _flag.item() > 0
                else:
                    any_loss_bad = local_loss_bad

                if any_loss_bad:
                    if local_loss_bad:
                        # This rank detected NaN — run its own diagnosis
                        nan_detector.check_loss_nan(loss, step, micro_step)
                        replay_inputs = inputs.detach().clone()
                        replay_targets = targets.detach().clone()
                        del loss
                        torch.cuda.empty_cache()
                        raw_model = model.module._orig_mod if cfg.train.DDP else model._orig_mod
                        nan_detector.diagnostic_forward_replay(
                            raw_model, replay_inputs, replay_targets,
                            step, micro_step, use_bf16=cfg.train.use_bf16
                        )
                        del replay_inputs, replay_targets
                    nan_detector.check_all_weights(model, step, "at time of NaN loss")
                    if cfg.train.DDP:
                        dist.barrier()
                    nan_detector.close()
                    sys.exit(1)

            loss_acc += loss.detach()

            # Backward pass
            try:
                loss.backward()
            except Exception as e:
                if nan_detector.enabled:
                    nan_detector.emergency_dump(model, step, "during loss.backward()", e)
                raise

        if should_monitor_step:
            monitor_inputs = inputs.detach()
            monitor_targets = targets.detach()

        del inputs, targets, loss

        # Gradient clipping
        if cfg.train.global_clip_value != 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.global_clip_value)

        # ③ GRADIENT CHECK — collective (after clipping, before optimizer.step())
        if nan_detector.enabled:
            has_bad_grads, _deepest = nan_detector.check_all_gradients(model, step)
            if cfg.train.DDP:
                _flag = torch.tensor([1.0 if has_bad_grads else 0.0], device=device)
                dist.all_reduce(_flag, op=dist.ReduceOp.MAX)
                any_bad_grads = _flag.item() > 0
            else:
                any_bad_grads = has_bad_grads
            if any_bad_grads:
                if cfg.train.DDP:
                    dist.barrier()
                nan_detector.close()
                sys.exit(1)

        # Compute and log global gradient metrics (after clipping, before optimizer step)
        if rank == 0:
            grad_metrics = compute_global_gradient_metrics(model)
            if grad_metrics is not None:
                run.log({
                    "gradient_rms_norm": grad_metrics['gradient_rms_norm'],
                    "gradient_variance": grad_metrics['gradient_variance'],
                    "gradient_snr": grad_metrics['gradient_snr']
                }, step=step)

        # Perform monitoring: separate read-only forward through raw uncompiled model
        # Training forward/backward already ran through DDP(compiled(orig)) above.
        # Hooks on _orig_mod capture activations; param.grad is read from the DDP model.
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
        try:
            optimizer_class.step()
        except Exception as e:
            if nan_detector.enabled:
                nan_detector.emergency_dump(model, step, "during optimizer.step()", e)
            raise

        # ④ POST-OPTIMIZER WEIGHT CHECK — collective
        if nan_detector.enabled:
            has_bad_weights, _layer = nan_detector.check_all_weights(model, step, "AFTER optimizer.step()")
            if cfg.train.DDP:
                _flag = torch.tensor([1.0 if has_bad_weights else 0.0], device=device)
                dist.all_reduce(_flag, op=dist.ReduceOp.MAX)
                any_bad_weights = _flag.item() > 0
            else:
                any_bad_weights = has_bad_weights
            if any_bad_weights:
                if cfg.train.DDP:
                    dist.barrier()
                nan_detector.close()
                sys.exit(1)

        # Heartbeat: confirm NaN detector is active and all checks passed
        if nan_detector.enabled:
            nan_detector.report_step_ok(step)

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