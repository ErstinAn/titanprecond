"""Observe one six-step BATH-lion run without changing the optimizer or trainer."""

import json
import math
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from torchtitan import train
from torchtitan.config import ConfigManager
from torchtitan.trainer import Trainer

from titanprecond.optimizers import RotationOptimizer, SignSGDWithMomentum
from titanprecond.optimizers.rotation import LionInnerOptimizer, SOAPBATHRotationProvider
from titanprecond.optimizers.rotation.state import LEFT_ROTATION, RIGHT_ROTATION
from titanprecond.torchtitan_integration.container import resolve_optimizer_config

STEPS = 6
FREQUENCY = 2


def check_config(args):
    """Parse the worker arguments and read real tokens without distributed setup."""
    cfg = ConfigManager().parse_args(args)
    if not isinstance(cfg, Trainer.Config):
        raise TypeError("Expected Trainer.Config")
    opt = resolve_optimizer_config(cfg.optimizer)
    expected = {
        "optimizer": (opt.optimizer.method, "soapbath"),
        "inner_optimizer_method": (opt.inner_optimizer.method, "lion"),
        "rotation_frequency": (opt.rotation.frequency, FREQUENCY),
        "vector": (opt.vector.method, "signsgd"),
        "steps": (cfg.training.steps, STEPS),
        "warmup_steps": (cfg.lr_scheduler.warmup_steps, 2),
        "local_batch_size": (cfg.training.local_batch_size, 1),
        "seq_len": (cfg.training.seq_len, 1024),
        "dataset": (cfg.dataloader.dataset, "c4_test"),
        "log_freq": (cfg.metrics.log_freq, 1),
        "enable_wandb": (cfg.metrics.enable_wandb, False),
        "checkpoint": (cfg.checkpoint.enable, False),
    }
    for key, (actual, target) in expected.items():
        if actual != target:
            raise ValueError(f"{key}={actual!r}, expected {target!r}")
    path = Path(cfg.dataloader.dataset_path)
    if not (path / "data.json").is_file():
        raise FileNotFoundError(path / "data.json")
    tokenizer = cfg.tokenizer.build(tokenizer_path=cfg.hf_assets_path)
    loader = cfg.dataloader.build(
        dp_world_size=1, dp_rank=0, tokenizer=tokenizer,
        seq_len=cfg.training.seq_len, local_batch_size=cfg.training.local_batch_size,
    )
    # Read the underlying dataset directly. Do not start workers on the login node.
    samples = iter(loader.dataset)
    for _ in range(STEPS):
        inputs, labels = next(samples)
        if inputs["input"].numel() != 1024 or labels.numel() != 1024:
            raise RuntimeError("Incomplete c4_test sequence")
    print("Trainer.Config", {k: v[0] for k, v in expected.items()})
    print("Tokenizer", cfg.hf_assets_path, "data", path, "output", cfg.dump_folder)
    print(f"CONFIG_OK read {STEPS} local sequences without training")


def observe_training(trainer, run_train):
    """Attach probes only to the live provider and metrics processor for this run."""
    matrix, vector = trainer.optimizers.optimizers
    if not isinstance(matrix, RotationOptimizer):
        raise TypeError(f"Unexpected matrix optimizer {type(matrix).__name__}")
    provider, inner = matrix.rotation_provider, matrix.inner_optimizer
    classes = {
        "rotation_provider": type(provider).__name__,
        "inner_optimizer": type(inner).__name__,
        "vector_optimizer": type(vector).__name__,
    }
    print("BATH_LION_CLASSES", json.dumps(classes), flush=True)
    if not (isinstance(provider, SOAPBATHRotationProvider)
            and isinstance(inner, LionInnerOptimizer)
            and isinstance(vector, SignSGDWithMomentum)):
        raise TypeError("Expected BATH-lion with the default vector optimizer")
    if provider.frequency != FREQUENCY or provider.frequency_schedule is not None:
        raise ValueError("Expected a constant two-step rotation interval")

    update = provider.rotation_update
    log = trainer.metrics_processor.log
    changes = {}
    losses = []

    def measure(state, grad=None, *, step):
        if step != trainer.step or step not in range(FREQUENCY, STEPS + 1, FREQUENCY):
            raise RuntimeError(f"Unexpected basis refresh at step {step}")
        # The provider writes both tensors in place. A scheduled call can be a no-op.
        old = [state[key].clone() for key in (LEFT_ROTATION, RIGHT_ROTATION)]
        update(state, grad, step=step)
        delta = torch.stack([
            (state[key] - before).abs().amax()
            for key, before in zip((LEFT_ROTATION, RIGHT_ROTATION), old, strict=True)
        ]).amax()
        # Reduce over matrices on the device and synchronize once per refresh step.
        changes[step] = torch.maximum(changes[step], delta) if step in changes else delta

    def record_loss(step, global_avg_loss, *args, **kwargs):
        if step != len(losses) + 1 or not math.isfinite(global_avg_loss):
            raise RuntimeError(f"Unexpected loss at step {step}: {global_avg_loss}")
        losses.append(float(global_avg_loss))
        log(step, global_avg_loss, *args, **kwargs)

    with patch.object(provider, "rotation_update", measure), \
         patch.object(trainer.metrics_processor, "log", record_loss):
        run_train(trainer)

    if trainer.step != STEPS or len(losses) != STEPS:
        raise RuntimeError(f"Expected six steps and losses, got {trainer.step} and {len(losses)}")
    deltas = {step: delta.item() for step, delta in changes.items()}
    if not all(math.isfinite(d) for d in deltas.values()) or not any(d > 0 for d in deltas.values()):
        raise RuntimeError(f"Expected a finite nonzero scheduled basis change, got {deltas}")
    return {**classes, "steps": trainer.step, "losses": losses, "max_abs_basis_delta": deltas}


def main():
    if sys.argv[1:2] == ["--check-config"]:
        check_config(sys.argv[2:])
        return

    original = Trainer.train
    result = {}

    def checked_train(trainer):
        result.update(observe_training(trainer, original))

    # Preserve TorchTitan initialization, error handling and process group teardown.
    with patch.object(Trainer, "train", checked_train):
        train.main()
    if not result:
        raise RuntimeError("TorchTitan skipped training")
    print("BATH_LION_PASS", json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
