"""
NaN Detection Pipeline for Training

4-stage detection per training step:
  1. Pre-forward weight check (catches optimizer corruption from prior step)
  2. Loss check + diagnostic replay (finds first layer producing NaN/Inf)
  3. Gradient check after clipping (finds deepest layer = backprop source)
  4. Post-optimizer weight check (catches Newton-Schulz / retraction corruption)
"""

import torch
import torch.nn as nn
from typing import Optional, List, Tuple, Callable


class NaNDetector:
    """NaN/Inf detection system for training debugging."""

    def __init__(self, enabled: bool = True, verbose: bool = True, rank: int = 0,
                 log_file: Optional[str] = None):
        self.enabled = enabled
        self.verbose = verbose
        self.rank = rank
        self._first_nan_layer = None  # set during diagnostic replay
        self._log_fh = None
        if log_file is not None and rank == 0:
            self._log_fh = open(log_file, 'w')

    def _print(self, msg: str, force: bool = False):
        """Print message only on rank 0 if verbose or forced."""
        if (self.verbose or force) and self.rank == 0:
            print(msg, flush=True)
            if self._log_fh is not None:
                self._log_fh.write(msg + '\n')
                self._log_fh.flush()

    def close(self):
        """Close the log file handle if open."""
        if self._log_fh is not None:
            self._log_fh.close()
            self._log_fh = None

    def check_tensor(self, tensor: torch.Tensor, name: str, step: int,
                     micro_step: Optional[int] = None) -> bool:
        """Check a tensor for NaN/Inf. Returns True if bad."""
        if not self.enabled:
            return False

        has_nan = torch.isnan(tensor).any().item()
        has_inf = torch.isinf(tensor).any().item()

        if has_nan or has_inf:
            step_info = f"Step {step}"
            if micro_step is not None:
                step_info += f", Micro-step {micro_step}"

            nan_count = torch.isnan(tensor).sum().item()
            inf_count = torch.isinf(tensor).sum().item()

            msg = f"\n{'='*80}\n"
            msg += f"NaN/Inf DETECTED at {step_info}\n"
            msg += f"Location: {name}\n"
            msg += f"Shape: {tensor.shape}, dtype: {tensor.dtype}\n"
            msg += f"NaN count: {nan_count}/{tensor.numel()}, Inf count: {inf_count}/{tensor.numel()}\n"

            valid_mask = ~(torch.isnan(tensor) | torch.isinf(tensor))
            if valid_mask.any():
                valid = tensor[valid_mask]
                msg += f"Valid values — min: {valid.min().item():.6e}, max: {valid.max().item():.6e}, mean: {valid.mean().item():.6e}\n"
            else:
                msg += f"ALL values are NaN/Inf!\n"
            msg += f"{'='*80}\n"
            self._print(msg, force=True)
            return True

        return False

    # ── Stage 1 & 4: Weight check ──────────────────────────────────────

    def check_all_weights(self, model: nn.Module, step: int,
                          context: str) -> Tuple[bool, Optional[str]]:
        """Check all model weights for NaN/Inf.

        Args:
            model: the DDP-wrapped (or raw) model
            step: training step
            context: descriptive string for logs, e.g. "BEFORE forward"

        Returns:
            (has_issue, first_bad_layer_name)
        """
        if not self.enabled:
            return False, None

        nan_layers = []
        inf_layers = []
        first_bad = None

        for name, param in model.named_parameters():
            p_nan = torch.isnan(param.data).any().item()
            p_inf = torch.isinf(param.data).any().item()
            if p_nan:
                nan_layers.append(name)
            if p_inf:
                inf_layers.append(name)
            if (p_nan or p_inf) and first_bad is None:
                first_bad = name

        has_issue = len(nan_layers) > 0 or len(inf_layers) > 0
        if has_issue:
            msg = f"\n{'='*80}\n"
            msg += f"WEIGHT CHECK FAILED — {context} (step {step})\n"
            if nan_layers:
                msg += f"  Layers with NaN: {len(nan_layers)}\n"
                for n in nan_layers[:5]:
                    msg += f"    - {n}\n"
                if len(nan_layers) > 5:
                    msg += f"    ... and {len(nan_layers) - 5} more\n"
            if inf_layers:
                msg += f"  Layers with Inf: {len(inf_layers)}\n"
                for n in inf_layers[:5]:
                    msg += f"    - {n}\n"
                if len(inf_layers) > 5:
                    msg += f"    ... and {len(inf_layers) - 5} more\n"
            msg += f"  First bad layer: {first_bad}\n"
            msg += f"{'='*80}\n"
            self._print(msg, force=True)

        return has_issue, first_bad

    # ── Stage 2: Loss check + diagnostic replay ────────────────────────

    def check_loss_nan(self, loss: torch.Tensor, step: int,
                       micro_step: int) -> bool:
        """Check loss for NaN and Inf separately. Returns True if bad."""
        if not self.enabled:
            return False

        has_nan = torch.isnan(loss).any().item()
        has_inf = torch.isinf(loss).any().item()

        if has_nan:
            self._print(f"\nLoss is NaN at step {step}, micro_step {micro_step}", force=True)
        if has_inf:
            self._print(f"\nLoss is Inf at step {step}, micro_step {micro_step}", force=True)

        return has_nan or has_inf

    def diagnostic_forward_replay(self, raw_model: nn.Module,
                                  inputs: torch.Tensor, targets: torch.Tensor,
                                  step: int, micro_step: int,
                                  use_bf16: bool = True,
                                  max_replay_batch: int = 4):
        """Run a diagnostic forward pass through the raw (uncompiled) model
        with per-layer hooks to find the FIRST layer that produces NaN/Inf.

        Only runs on rank 0. Safe to call on other ranks (no-op).
        """
        if self.rank != 0:
            return

        # Truncate batch to avoid OOM (NaN is weight-caused, not data-specific)
        if inputs.size(0) > max_replay_batch:
            inputs = inputs[:max_replay_batch]
            targets = targets[:max_replay_batch]

        self._print(f"\n{'='*80}", force=True)
        self._print(f"DIAGNOSTIC REPLAY — step {step}, micro_step {micro_step}", force=True)
        self._print(f"{'='*80}", force=True)

        self._first_nan_layer = None
        hooks = register_nan_hook(raw_model, self, step)
        check_fn, report_fn = self._make_functional_nan_checker(step)
        _set_functional_nan_hooks(raw_model, check_fn, report_fn)

        try:
            with torch.no_grad():
                with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_bf16):
                    raw_model(inputs, targets=targets)

            if self._first_nan_layer is None:
                self._print("Diagnostic replay: no NaN/Inf detected in activations "
                            "(may be non-deterministic or in loss computation only).", force=True)
            else:
                self._print(f"\nFirst bad layer: {self._first_nan_layer}", force=True)
        finally:
            remove_hooks(hooks)
            _clear_functional_nan_hooks(raw_model)
            self._first_nan_layer = None

    # ── Functional-op NaN checker for diagnostic replay ─────────────────

    def _make_functional_nan_checker(self, step: int):
        """Create (check_fn, report_fn) for functional-op NaN detection.

        check_fn(tensor, label) -> bool: Returns True if NaN/Inf found.
        report_fn(msg): Prints a message via self._print.
        """
        detector = self

        def check_fn(tensor: torch.Tensor, label: str) -> bool:
            if detector._first_nan_layer is not None:
                return False  # already found first NaN, stop checking

            has_nan = torch.isnan(tensor).any().item()
            has_inf = torch.isinf(tensor).any().item()
            if not (has_nan or has_inf):
                return False

            detector._first_nan_layer = f"[functional] {label}"

            nan_count = torch.isnan(tensor).sum().item()
            inf_count = torch.isinf(tensor).sum().item()

            detector._print(f"\n  FIRST BAD ACTIVATION (functional op): {label}", force=True)
            detector._print(f"    Shape: {tensor.shape}, dtype: {tensor.dtype}", force=True)
            detector._print(f"    NaN count: {nan_count}/{tensor.numel()}, "
                            f"Inf count: {inf_count}/{tensor.numel()}", force=True)

            valid_mask = ~(torch.isnan(tensor) | torch.isinf(tensor))
            if valid_mask.any():
                valid = tensor[valid_mask]
                detector._print(f"    Valid values — abs max: {valid.abs().max().item():.3e}, "
                                f"abs mean: {valid.abs().mean().item():.3e}", force=True)
            else:
                detector._print(f"    ALL values are NaN/Inf!", force=True)
            return True

        def report_fn(msg: str):
            detector._print(msg, force=True)

        return check_fn, report_fn

    # ── Stage 3: Gradient check ────────────────────────────────────────

    def check_all_gradients(self, model: nn.Module,
                            step: int) -> Tuple[bool, Optional[str]]:
        """Check all gradients for NaN/Inf.

        Finds the DEEPEST layer (highest index) with bad gradients — this is
        the source in backprop since NaN propagates from deep to shallow.

        Returns:
            (has_issue, deepest_bad_layer_name)
        """
        if not self.enabled:
            return False, None

        nan_layers = []
        inf_layers = []
        deepest_bad = None

        for name, param in model.named_parameters():
            if param.grad is None:
                continue
            g_nan = torch.isnan(param.grad).any().item()
            g_inf = torch.isinf(param.grad).any().item()
            if g_nan:
                nan_layers.append(name)
            if g_inf:
                inf_layers.append(name)
            if g_nan or g_inf:
                deepest_bad = name  # last one wins = deepest layer

        has_issue = len(nan_layers) > 0 or len(inf_layers) > 0
        if has_issue:
            msg = f"\n{'='*80}\n"
            msg += f"GRADIENT CHECK FAILED at step {step}\n"
            if nan_layers:
                msg += f"  Layers with NaN grads: {len(nan_layers)}\n"
                for n in nan_layers[:5]:
                    msg += f"    - {n}\n"
                if len(nan_layers) > 5:
                    msg += f"    ... and {len(nan_layers) - 5} more\n"
            if inf_layers:
                msg += f"  Layers with Inf grads: {len(inf_layers)}\n"
                for n in inf_layers[:5]:
                    msg += f"    - {n}\n"
                if len(inf_layers) > 5:
                    msg += f"    ... and {len(inf_layers) - 5} more\n"
            msg += f"  Deepest (source) layer: {deepest_bad}\n"
            msg += f"{'='*80}\n"
            self._print(msg, force=True)

        return has_issue, deepest_bad


# ── Hook registration for diagnostic replay ────────────────────────────

def register_nan_hook(model: nn.Module, detector: NaNDetector, step: int):
    """Register forward hooks on all modules to detect first NaN/Inf layer."""
    hooks = []

    def make_forward_hook(layer_name):
        def forward_hook(module, input, output):
            # Stop checking after we found the first bad layer
            if detector._first_nan_layer is not None:
                return

            module_class = module.__class__.__name__
            full_name = f"{layer_name} [{module_class}]" if layer_name else f"[{module_class}]"

            tensors_to_check = []
            if isinstance(output, torch.Tensor):
                tensors_to_check.append(("output", output))
            elif isinstance(output, tuple):
                for i, out in enumerate(output):
                    if isinstance(out, torch.Tensor):
                        tensors_to_check.append((f"output_{i}", out))

            for label, t in tensors_to_check:
                has_nan = torch.isnan(t).any().item()
                has_inf = torch.isinf(t).any().item()

                if has_nan or has_inf:
                    detector._first_nan_layer = full_name

                    nan_count = torch.isnan(t).sum().item()
                    inf_count = torch.isinf(t).sum().item()

                    detector._print(f"\n  FIRST BAD ACTIVATION: {full_name} ({label})", force=True)
                    detector._print(f"    Shape: {t.shape}, dtype: {t.dtype}", force=True)
                    detector._print(f"    NaN count: {nan_count}, Inf count: {inf_count}", force=True)

                    # Report input statistics to diagnose whether this layer CREATED the NaN
                    if isinstance(input, tuple) and len(input) > 0 and isinstance(input[0], torch.Tensor):
                        inp = input[0]
                        inp_nan = torch.isnan(inp).any().item()
                        inp_inf = torch.isinf(inp).any().item()
                        detector._print(f"    Input[0] shape: {inp.shape}", force=True)
                        detector._print(f"    Input[0] has NaN: {inp_nan}, has Inf: {inp_inf}", force=True)
                        if not inp_nan and not inp_inf:
                            detector._print(f"    Input[0] abs max: {inp.abs().max().item():.6e}, "
                                            f"abs mean: {inp.abs().mean().item():.6e}", force=True)
                            detector._print(f"    --> This layer CREATED the NaN/Inf (input was clean)", force=True)
                        else:
                            detector._print(f"    --> Input already contained NaN/Inf (propagated from earlier)", force=True)
                    elif isinstance(input, torch.Tensor):
                        inp_nan = torch.isnan(input).any().item()
                        inp_inf = torch.isinf(input).any().item()
                        detector._print(f"    Input shape: {input.shape}", force=True)
                        detector._print(f"    Input has NaN: {inp_nan}, has Inf: {inp_inf}", force=True)

                    return  # stop checking other outputs of this layer
        return forward_hook

    for name, module in model.named_modules():
        hooks.append(module.register_forward_hook(make_forward_hook(name)))

    return hooks


def remove_hooks(hooks: List):
    """Remove all registered hooks."""
    for hook in hooks:
        hook.remove()


# ── Functional-op hook wiring ───────────────────────────────────────────

def _set_functional_nan_hooks(model: nn.Module, check_fn: Callable, report_fn: Callable):
    """Set class-level _nan_check_fn on CausalSelfAttention and MLP,
    and per-instance _nan_diag_prefix via named_modules."""
    from src.model.gpt_model import CausalSelfAttention, MLP

    CausalSelfAttention._nan_check_fn = check_fn
    CausalSelfAttention._nan_report_fn = report_fn
    MLP._nan_check_fn = check_fn

    for name, module in model.named_modules():
        if isinstance(module, CausalSelfAttention):
            module._nan_diag_prefix = name
        elif isinstance(module, MLP):
            module._nan_diag_prefix = name


def _clear_functional_nan_hooks(model: nn.Module):
    """Reset class-level hooks and per-instance prefixes."""
    from src.model.gpt_model import CausalSelfAttention, MLP

    CausalSelfAttention._nan_check_fn = None
    CausalSelfAttention._nan_report_fn = None
    MLP._nan_check_fn = None

    for _, module in model.named_modules():
        if isinstance(module, (CausalSelfAttention, MLP)):
            module._nan_diag_prefix = ""
