import sys
import os
import hydra
from omegaconf import DictConfig, OmegaConf
from pathlib import Path

import torch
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

from torch.profiler import profile, record_function, ProfilerActivity, schedule, tensorboard_trace_handler

# ============================================================================
# Profiler Configuration — 在这里集中管理所有 profiler 相关参数
# ============================================================================
PROFILER_CONFIG = {
    "wait": 3,       # 前 3 步不记录（让 CUDA cache、NCCL 等完成初始化）
    "warmup": 2,     # 第 4-5 步 warmup（profiler 启动有额外开销，丢弃这些数据）
    "active": 6,     # 第 6-11 步正式记录（这 6 步才是你真正要分析的）
    "repeat": 1,     # 只记录一个 cycle
    "log_dir": "/home/ka56/Manifold_Muon/logs/profiler",  # ← 改成你的路径

    # ── Profiling 期间的功能开关 ──
    # 建议用法：
    #   第 1 次运行：全部 False，得到纯训练 baseline
    #   第 2 次运行：打开 enable_validation，对比 validation 开销
    #   第 3 次运行：打开 enable_grad_metrics，看 gradient 计算开销
    "enable_validation": True,
    "val_at_steps": [6],       # 在哪些 step 做 validation（放在 active 区间内才能被记录）

    "enable_monitoring": True,   # TrainingMonitor（遍历参数，开销大）
    "monitor_interval": 10,         # 每隔多少步记录一次监控指标（如果 enable_monitoring=True）
    "enable_grad_metrics": True, # compute_global_gradient_metrics（遍历参数）
    "enable_nan_detection": False, # NaN check
}

PROFILER_TOTAL_STEPS = (
    PROFILER_CONFIG["wait"] + PROFILER_CONFIG["warmup"] + PROFILER_CONFIG["active"]
)
# ============================================================================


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

    return {
        'gradient_rms_norm': rms_norm,
        'gradient_variance': variance,
        'gradient_snr': snr
    }

@record
@hydra.main(config_path="config", config_name="train_config", version_base="1.2")
def main(cfg: DictConfig):
    # ======================== DDP Setup ========================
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

    constraint_type = getattr(cfg.optimizer, 'constraint_type', None)
    radius_scale = getattr(cfg.optimizer, 'radius_scale', None)

    # ======================== WandB Setup ========================
    if rank == 0:
        wandb.login(key='8617cedd3e7d7fb43dddae8a5012433c8ec64b05', relogin=True)
        timestamp = datetime.datetime.now().strftime("%m%d_%H%M")
        wandb_dir = Path(__file__).parent / "logs" / "wandb"
        wandb_dir.mkdir(parents=True, exist_ok=True)
        run = wandb.init(
            entity='ParameterEfficient_Landing',
            project='profiler_debug',
            name=f'{cfg.optimizer.optimizer_name}_{constraint_type}_lr:{cfg.optimizer.learning_rate}_radius:{radius_scale}_Time:{timestamp}',
            reinit=True,
            resume="never",
            dir=str(wandb_dir),
        )
        config_dict = OmegaConf.to_container(cfg, resolve=True)
        wandb.config.update(config_dict)
    else:
        run = None

    # ======================== Model Setup ========================
    if cfg.train.randomlized == True:
        seed_everything(cfg.train.seed + rank)
    warnings.filterwarnings("ignore")
    model = get_LLM_network(cfg.model).to(device)
    model.init_weights(constraint_type=constraint_type, radius_scale=radius_scale)
    model = torch.compile(model)

    if rank == 0:
        print(f"[Rank {local_rank}] Model created. Parameter count: {sum(p.numel() for p in model.parameters()) / 1e6} M")

    if cfg.train.DDP:
        model = DistributedDataParallel(model, device_ids=[local_rank])

    # ======================== Data & Optimizer ========================
    train_loader, val_loader = load_train_test_loaders(cfg)
    train_iter = iter(train_loader)
    optimizer_class, lr_scheduler_list = get_optimizer_and_lr_scheduler(
        model=model, cfg=cfg, total_steps=cfg.train.train_steps
    )

    # ======================== Monitoring Initialization (可选) =======================
    monitor = None
    if PROFILER_CONFIG["enable_monitoring"]:
        monitor_interval = PROFILER_CONFIG["monitor_interval"]
        monitor = TrainingMonitor(monitor_interval=monitor_interval, rank=rank)

    # ======================== Profiler Setup ========================
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    prof_log_dir = os.path.join(PROFILER_CONFIG["log_dir"], f"run_{timestamp}")
    if rank == 0:
        os.makedirs(prof_log_dir, exist_ok=True)
        active_start = PROFILER_CONFIG['wait'] + PROFILER_CONFIG['warmup']
        active_end = PROFILER_TOTAL_STEPS - 1
        print(f"\n{'='*80}")
        print(f"  PROFILER MODE")
        print(f"{'='*80}")
        print(f"  Schedule: wait={PROFILER_CONFIG['wait']}, warmup={PROFILER_CONFIG['warmup']}, active={PROFILER_CONFIG['active']}")
        print(f"  Active recording: step {active_start} ~ {active_end}")
        print(f"  Log dir: {prof_log_dir}")
        print(f"  Total steps: {PROFILER_TOTAL_STEPS}")
        print(f"  ── Feature Switches ──")
        if PROFILER_CONFIG['enable_validation']:
            print(f"  Validation:     ON  (at steps {PROFILER_CONFIG['val_at_steps']})")
        else:
            print(f"  Validation:     OFF")
        print(f"  Monitoring:     {'ON' if PROFILER_CONFIG['enable_monitoring'] else 'OFF'}")
        print(f"  Grad metrics:   {'ON' if PROFILER_CONFIG['enable_grad_metrics'] else 'OFF'}")
        print(f"  NaN detection:  {'ON' if PROFILER_CONFIG['enable_nan_detection'] else 'OFF'}")
        print(f"{'='*80}\n")

    profiler_schedule = schedule(
        wait=PROFILER_CONFIG["wait"],
        warmup=PROFILER_CONFIG["warmup"],
        active=PROFILER_CONFIG["active"],
        repeat=PROFILER_CONFIG["repeat"],
    )

    # ======================== Compile Warmup ========================
    # torch.compile lazy-compiles on first call for each code path.
    # Warm up both train & eval graphs so compilation doesn't pollute profiler traces.
    if rank == 0:
        print("Warming up torch.compile (train + eval graphs)...")

    # Warmup: training graph
    model.train()
    warmup_inputs, warmup_targets = next(train_iter)
    warmup_inputs, warmup_targets = warmup_inputs.to(device), warmup_targets.to(device)
    with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=cfg.train.use_bf16):
        warmup_loss = model(warmup_inputs, targets=warmup_targets)
    warmup_loss.backward()
    optimizer_class.zero_grad(set_to_none=True)
    del warmup_inputs, warmup_targets, warmup_loss

    # Warmup: eval graph
    if PROFILER_CONFIG["enable_validation"]:
        if rank == 0:
            print("Also warming up validation graph since validation is enabled...")
        model.eval()
        warmup_inputs, warmup_targets = next(iter(val_loader))
        warmup_inputs, warmup_targets = warmup_inputs.to(device), warmup_targets.to(device)
        with torch.no_grad():
            with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=cfg.train.use_bf16):
                warmup_loss = model(warmup_inputs, targets=warmup_targets)
        del warmup_inputs, warmup_targets, warmup_loss
        model.train()

    if rank == 0:
        print("Compile warmup done.")

    if cfg.train.DDP:
        dist.barrier()

    # ======================== Training Loop ========================
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        schedule=profiler_schedule,
        on_trace_ready=tensorboard_trace_handler(prof_log_dir),
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
    ) as prof:

        for step in range(PROFILER_TOTAL_STEPS):
            model.train()
            loss_acc = 0

            # ── Validation (由开关控制) ──
            if (
                PROFILER_CONFIG["enable_validation"]
                and step in PROFILER_CONFIG["val_at_steps"]
            ):
                with record_function("## validation ##"):
                    val_loss = 0.0
                    model.eval()
                    val_iter = iter(val_loader)
                    val_steps = cfg.train.eval_tokens // (
                        cfg.train.test_batch_size * cfg.model.block_size * world_size
                    )
                    if rank == 0:
                        print(f'  [Val] step {step}, {val_steps} val steps')
                    assert val_steps > 0
                    with torch.no_grad():
                        with torch.amp.autocast(
                            device_type='cuda', dtype=torch.bfloat16,
                            enabled=cfg.train.use_bf16
                        ):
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
                    model.train()

            # ── Training Step ──
            with record_function("## training_step ##"):

                # === Gradient Accumulation ===
                for micro_step in range(cfg.train.gradient_accumulation_steps):
                    with record_function(f"micro_step_{micro_step}"):

                        with record_function("data_loading"):
                            inputs, targets = next(train_iter)
                            inputs, targets = inputs.to(device), targets.to(device)

                        if cfg.train.DDP:
                            model.require_backward_grad_sync = (
                                micro_step == cfg.train.gradient_accumulation_steps - 1
                            )

                        with record_function("forward"):
                            with torch.amp.autocast(
                                device_type='cuda', dtype=torch.bfloat16,
                                enabled=cfg.train.use_bf16
                            ):
                                loss = model(inputs, targets=targets)

                        loss = loss / cfg.train.gradient_accumulation_steps

                        if PROFILER_CONFIG["enable_nan_detection"]:
                            if torch.isnan(loss).any() or torch.isinf(loss).any():
                                if rank == 0:
                                    print(f"NaN/Inf at step {step}, micro_step {micro_step}")
                                sys.exit(1)

                        loss_acc += loss.detach()

                        with record_function("backward"):
                            loss.backward()

                should_monitor_step = (monitor is not None and monitor.should_monitor(step) and step != 0)
                if should_monitor_step:
                    monitor_inputs = inputs.detach()
                    monitor_targets = targets.detach()

                del inputs, targets, loss

                # === Grad clip ===
                with record_function("grad_clip"):
                    if cfg.train.global_clip_value != 0.0:
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), cfg.train.global_clip_value
                        )

                # === Grad metrics (可选) ===
                if PROFILER_CONFIG["enable_grad_metrics"] and rank == 0:
                    with record_function("grad_metrics"):
                        grad_metrics = compute_global_gradient_metrics(model)

                # Perform monitoring: separate read-only forward through raw uncompiled model
                # Training forward/backward already ran through DDP(compiled(orig)) above.
                # Hooks on _orig_mod capture activations; param.grad is read from the DDP model.
                if should_monitor_step:
                    print(f"  [Monitor] step {step}: Starting monitoring forward pass...")
                    raw_model = model.module._orig_mod if cfg.train.DDP else model._orig_mod
                    monitor.register_monitoring_hooks(raw_model)
                    with torch.no_grad():
                        with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=cfg.train.use_bf16):
                            raw_model(monitor_inputs, targets=monitor_targets)
                    del monitor_inputs, monitor_targets
                    monitor.full_monitoring_step(model, optimizer_class, step)
                    monitor.unregister_monitoring_hooks()
                    torch.cuda.empty_cache()


                if cfg.train.DDP:
                    dist.barrier()

                # === Optimizer ===
                with record_function("optimizer_step"):
                    optimizer_class.step()

                with record_function("zero_grad"):
                    optimizer_class.zero_grad(set_to_none=True)

                if cfg.train.use_lrschedule:
                    with record_function("lr_scheduler_step"):
                        for lr_scheduler in lr_scheduler_list:
                            lr_scheduler.step()

            # ── Logging ──
            if cfg.train.DDP:
                reduced_loss = loss_acc.clone()
                dist.reduce(reduced_loss, dst=0)
                if rank == 0:
                    loss_item = reduced_loss.item() / world_size
            else:
                loss_item = loss_acc.item()

            if rank == 0:
                active_start = PROFILER_CONFIG["wait"] + PROFILER_CONFIG["warmup"]
                if step < PROFILER_CONFIG["wait"]:
                    status = "WAIT"
                elif step < active_start:
                    status = "WARMUP"
                else:
                    status = "ACTIVE"
                val_marker = " [+val]" if (
                    PROFILER_CONFIG["enable_validation"]
                    and step in PROFILER_CONFIG["val_at_steps"]
                ) else ""
                print(
                    f'[Profiler] Step {step:>2d} [{status:>6s}]  loss: {loss_item:.3f}{val_marker}',
                    flush=True,
                )

            if cfg.train.DDP:
                dist.barrier()

            prof.step()

    # ======================== Cleanup ========================
    if monitor is not None and rank == 0:
        print("Cleaning up monitoring hooks...")
        monitor.cleanup_hooks()

    if rank == 0:
        print(f"\n{'='*80}")
        print(f"  Profiler finished! Trace saved to:")
        print(f"  {prof_log_dir}")
        print(f"")
        print(f"  To view results:")
        print(f"  tensorboard --logdir={prof_log_dir}")
        print(f"  Then open http://localhost:6006/#pytorch_profiler")
        print(f"{'='*80}")

    if cfg.train.DDP:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()