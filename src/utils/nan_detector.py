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
from typing import Optional, List, Tuple


class NaNDetector:
    """NaN/Inf detection system for training debugging."""

    def __init__(self, enabled: bool = True, verbose: bool = True, rank: int = 0,
                 log_file: Optional[str] = None, heartbeat_interval: int = 100):
        self.enabled = enabled
        self.verbose = verbose
        self.rank = rank
        self.heartbeat_interval = heartbeat_interval
        self._step_count = 0
        self._first_nan_layer = None  # set during diagnostic replay
        self._log_fh = None
        if log_file is not None and rank == 0:
            self._log_fh = open(log_file, 'w')

    def _print(self, msg: str, force: bool = False):
        """Print message. force=True prints on ALL ranks with [Rank N] prefix."""
        if force:
            # Error/diagnostic: print on ALL ranks with rank prefix
            prefixed = f"[Rank {self.rank}] {msg}"
            print(prefixed, flush=True)
            if self._log_fh is not None:
                self._log_fh.write(prefixed + '\n')
                self._log_fh.flush()
        elif self.verbose and self.rank == 0:
            # Routine: rank 0 only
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

    def report_step_ok(self, step: int):
        """Print a heartbeat every `heartbeat_interval` steps to confirm the detector is active."""
        if not self.enabled:
            return
        self._step_count += 1
        if self._step_count % self.heartbeat_interval == 0:
            self._print(f"[NaN Detector] Step {step}: all 4 checks passed", force=False)

    def emergency_dump(self, model: nn.Module, step: int, context: str, exception: Exception):
        """Called from except blocks when backward/optimizer crashes.

        Runs weight and gradient checks to capture whatever diagnostic data
        is available, then prints exception info. Uses force=True to ensure
        output regardless of verbose setting.
        """
        if not self.enabled:
            return

        self._print(f"\n{'='*80}", force=True)
        self._print(f"EMERGENCY DUMP — {context} (step {step})", force=True)
        self._print(f"Exception: {type(exception).__name__}: {exception}", force=True)
        self._print(f"{'='*80}", force=True)

        # Check weights
        try:
            self.check_all_weights(model, step, f"emergency dump ({context})")
        except Exception as inner:
            self._print(f"  [emergency_dump] Weight check itself failed: {inner}", force=True)

        # Check gradients if they exist
        try:
            has_any_grad = any(p.grad is not None for p in model.parameters())
            if has_any_grad:
                self.check_all_gradients(model, step)
            else:
                self._print("  No gradients available to check.", force=True)
        except Exception as inner:
            self._print(f"  [emergency_dump] Gradient check itself failed: {inner}", force=True)

        self._print(f"{'='*80}\n", force=True)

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
                                  use_bf16: bool = True):
        """Run a diagnostic forward pass through the raw (uncompiled) model
        with per-layer hooks to find the FIRST layer that produces NaN/Inf.

        Runs on the detecting rank so it can replay its own inputs.
        """
        self._print(f"\n{'='*80}", force=True)
        self._print(f"DIAGNOSTIC REPLAY — step {step}, micro_step {micro_step}", force=True)
        self._print(f"{'='*80}", force=True)

        torch.cuda.empty_cache()

        self._first_nan_layer = None
        hooks = register_nan_hook(raw_model, self, step)

        try:
            with torch.no_grad():
                with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_bf16):
                    raw_model(inputs, targets=targets)

            if self._first_nan_layer is None:
                self._print("Diagnostic replay: no NaN/Inf detected in activations "
                            "(may be non-deterministic or in loss computation only).", force=True)
            else:
                self._print(f"\nFirst bad layer: {self._first_nan_layer}", force=True)
        except torch.OutOfMemoryError:
            self._print("\n  WARNING: Diagnostic replay ran out of GPU memory. "
                        "Skipping replay — NaN/loss info above is still valid.", force=True)
        finally:
            remove_hooks(hooks)
            self._first_nan_layer = None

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
                    any_input_bad = False
                    input_tensors = []
                    if isinstance(input, tuple):
                        for idx, inp in enumerate(input):
                            if isinstance(inp, torch.Tensor):
                                input_tensors.append((f"Input[{idx}]", inp))
                    elif isinstance(input, torch.Tensor):
                        input_tensors.append(("Input", input))

                    for inp_label, inp in input_tensors:
                        inp_nan = torch.isnan(inp).any().item()
                        inp_inf = torch.isinf(inp).any().item()
                        detector._print(f"    {inp_label} shape: {inp.shape}", force=True)
                        detector._print(f"    {inp_label} has NaN: {inp_nan}, has Inf: {inp_inf}", force=True)
                        if not inp_nan and not inp_inf:
                            detector._print(f"    {inp_label} abs max: {inp.abs().max().item():.6e}, "
                                            f"abs mean: {inp.abs().mean().item():.6e}", force=True)
                        else:
                            any_input_bad = True

                    if input_tensors:
                        if not any_input_bad:
                            detector._print(f"    --> This layer CREATED the NaN/Inf (all inputs were clean)", force=True)
                        else:
                            detector._print(f"    --> Input already contained NaN/Inf (propagated from earlier)", force=True)

                    return  # stop checking other outputs of this layer
        return forward_hook

    for name, module in model.named_modules():
        hooks.append(module.register_forward_hook(make_forward_hook(name)))

    return hooks


def remove_hooks(hooks: List):
    """Remove all registered hooks."""
    for hook in hooks:
        hook.remove()
