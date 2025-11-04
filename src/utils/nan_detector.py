"""
NaN Detection and Debugging Utilities for Training

This module provides comprehensive NaN detection to help diagnose training instabilities,
especially when removing normalization layers.
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, List, Tuple
import sys


class NaNDetector:
    """Comprehensive NaN detection system for training debugging."""

    def __init__(self, enabled: bool = True, verbose: bool = True, rank: int = 0):
        """
        Initialize NaN detector.

        Args:
            enabled: Whether to perform NaN checks
            verbose: Whether to print detailed information
            rank: DDP rank (only rank 0 will print)
        """
        self.enabled = enabled
        self.verbose = verbose
        self.rank = rank
        self.step = 0
        self.micro_step = 0

    def _print(self, msg: str, force: bool = False):
        """Print message only on rank 0 if verbose is enabled."""
        if (self.verbose or force) and self.rank == 0:
            print(msg, flush=True)

    def check_tensor(self, tensor: torch.Tensor, name: str, step: int,
                     micro_step: Optional[int] = None) -> bool:
        """
        Check if a tensor contains NaN or Inf values.

        Args:
            tensor: Tensor to check
            name: Name of the tensor for logging
            step: Training step
            micro_step: Micro step (for gradient accumulation)

        Returns:
            True if NaN/Inf detected, False otherwise
        """
        if not self.enabled:
            return False

        has_nan = torch.isnan(tensor).any().item()
        has_inf = torch.isinf(tensor).any().item()

        if has_nan or has_inf:
            step_info = f"Step {step}"
            if micro_step is not None:
                step_info += f", Micro-step {micro_step}"

            error_msg = f"\n{'='*80}\n"
            error_msg += f"🚨 NaN/Inf DETECTED at {step_info}\n"
            error_msg += f"📍 Location: {name}\n"
            error_msg += f"Has NaN: {has_nan}, Has Inf: {has_inf}\n"
            error_msg += f"Tensor shape: {tensor.shape}\n"
            error_msg += f"Tensor dtype: {tensor.dtype}\n"
            error_msg += f"Device: {tensor.device}\n"

            # Statistics
            if not has_nan:
                error_msg += f"Min: {tensor.min().item():.6e}\n"
                error_msg += f"Max: {tensor.max().item():.6e}\n"
                error_msg += f"Mean: {tensor.mean().item():.6e}\n"
                error_msg += f"Std: {tensor.std().item():.6e}\n"
            else:
                # For tensors with NaN, we need to mask them
                valid_mask = ~torch.isnan(tensor)
                if valid_mask.any():
                    valid_tensor = tensor[valid_mask]
                    error_msg += f"Valid values - Min: {valid_tensor.min().item():.6e}\n"
                    error_msg += f"Valid values - Max: {valid_tensor.max().item():.6e}\n"
                    error_msg += f"❌ NaN count: {(~valid_mask).sum().item()}/{tensor.numel()} ({100*(~valid_mask).sum().item()/tensor.numel():.2f}%)\n"
                else:
                    error_msg += f"❌ ALL VALUES ARE NaN! ({tensor.numel()} elements)\n"

            error_msg += f"{'='*80}\n"
            self._print(error_msg, force=True)
            return True

        return False

    def check_model_outputs(self, outputs: torch.Tensor, step: int,
                           micro_step: Optional[int] = None) -> bool:
        """Check model outputs for NaN/Inf."""
        return self.check_tensor(outputs, "Model Outputs", step, micro_step)

    def check_loss(self, loss: torch.Tensor, step: int,
                   micro_step: Optional[int] = None) -> bool:
        """Check loss value for NaN/Inf."""
        return self.check_tensor(loss, "Loss", step, micro_step)

    def check_gradients(self, model: nn.Module, step: int,
                       detailed: bool = False) -> Tuple[bool, Dict[str, float]]:
        """
        Check all gradients in the model for NaN/Inf.

        Args:
            model: PyTorch model
            step: Training step
            detailed: Whether to check each parameter individually

        Returns:
            Tuple of (has_nan_or_inf, gradient_stats)
        """
        if not self.enabled:
            return False, {}

        has_nan = False
        grad_stats = {}
        problematic_params = []

        for name, param in model.named_parameters():
            if param.grad is not None:
                if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                    has_nan = True
                    problematic_params.append(name)

                    if detailed:
                        self._print(f"\n🚨 NaN/Inf in gradient of: {name}", force=True)
                        self._print(f"  Shape: {param.grad.shape}", force=True)
                        self._print(f"  Has NaN: {torch.isnan(param.grad).any().item()}", force=True)
                        self._print(f"  Has Inf: {torch.isinf(param.grad).any().item()}", force=True)

                # Collect gradient statistics
                valid_mask = ~(torch.isnan(param.grad) | torch.isinf(param.grad))
                if valid_mask.any():
                    valid_grad = param.grad[valid_mask]
                    grad_stats[name] = {
                        'min': valid_grad.min().item(),
                        'max': valid_grad.max().item(),
                        'mean': valid_grad.mean().item(),
                        'std': valid_grad.std().item(),
                        'norm': valid_grad.norm().item()
                    }

        if has_nan:
            error_msg = f"\n{'='*80}\n"
            error_msg += f"🚨 NaN/Inf DETECTED in Gradients at Step {step}\n"
            error_msg += f"Problematic parameters ({len(problematic_params)}):\n"
            for pname in problematic_params[:10]:  # Show first 10
                error_msg += f"  - {pname}\n"
            if len(problematic_params) > 10:
                error_msg += f"  ... and {len(problematic_params) - 10} more\n"
            error_msg += f"{'='*80}\n"
            self._print(error_msg, force=True)

        return has_nan, grad_stats

    def check_parameters(self, model: nn.Module, step: int,
                        detailed: bool = False) -> Tuple[bool, Dict[str, float]]:
        """
        Check all parameters in the model for NaN/Inf.

        Args:
            model: PyTorch model
            step: Training step
            detailed: Whether to check each parameter individually

        Returns:
            Tuple of (has_nan_or_inf, param_stats)
        """
        if not self.enabled:
            return False, {}

        has_nan = False
        param_stats = {}
        problematic_params = []

        for name, param in model.named_parameters():
            if torch.isnan(param).any() or torch.isinf(param).any():
                has_nan = True
                problematic_params.append(name)

                if detailed:
                    self._print(f"\n🚨 NaN/Inf in parameter: {name}", force=True)
                    self._print(f"  Shape: {param.shape}", force=True)
                    self._print(f"  Has NaN: {torch.isnan(param).any().item()}", force=True)
                    self._print(f"  Has Inf: {torch.isinf(param).any().item()}", force=True)

            # Collect parameter statistics
            valid_mask = ~(torch.isnan(param) | torch.isinf(param))
            if valid_mask.any():
                valid_param = param[valid_mask]
                param_stats[name] = {
                    'min': valid_param.min().item(),
                    'max': valid_param.max().item(),
                    'mean': valid_param.mean().item(),
                    'std': valid_param.std().item(),
                    'norm': valid_param.norm().item()
                }

        if has_nan:
            error_msg = f"\n{'='*80}\n"
            error_msg += f"🚨 NaN/Inf DETECTED in Parameters at Step {step}\n"
            error_msg += f"Problematic parameters ({len(problematic_params)}):\n"
            for pname in problematic_params[:10]:  # Show first 10
                error_msg += f"  - {pname}\n"
            if len(problematic_params) > 10:
                error_msg += f"  ... and {len(problematic_params) - 10} more\n"
            error_msg += f"{'='*80}\n"
            self._print(error_msg, force=True)

        return has_nan, param_stats

    def print_gradient_summary(self, grad_stats: Dict[str, Dict[str, float]],
                              top_k: int = 10):
        """Print summary of gradient statistics, sorted by norm."""
        if not self.verbose or self.rank != 0:
            return

        if not grad_stats:
            return

        # Sort by gradient norm
        sorted_grads = sorted(grad_stats.items(),
                             key=lambda x: abs(x[1]['norm']),
                             reverse=True)

        print(f"\n{'='*80}")
        print(f"Gradient Summary (Top {top_k} by norm):")
        print(f"{'='*80}")
        print(f"{'Parameter':<50} {'Norm':>12} {'Mean':>12} {'Max':>12}")
        print(f"{'-'*80}")

        for name, stats in sorted_grads[:top_k]:
            print(f"{name:<50} {stats['norm']:>12.6e} {stats['mean']:>12.6e} {stats['max']:>12.6e}")

        print(f"{'='*80}\n")

    def full_check(self, model: nn.Module, outputs: Optional[torch.Tensor],
                   loss: Optional[torch.Tensor], step: int,
                   micro_step: Optional[int] = None,
                   check_grads: bool = True, check_params: bool = False) -> bool:
        """
        Perform a full NaN check on all components.

        Args:
            model: PyTorch model
            outputs: Model outputs (can be None)
            loss: Loss value (can be None)
            step: Training step
            micro_step: Micro step (for gradient accumulation)
            check_grads: Whether to check gradients
            check_params: Whether to check parameters

        Returns:
            True if any NaN/Inf detected, False otherwise
        """
        if not self.enabled:
            return False

        has_issue = False

        # Check outputs
        if outputs is not None:
            if self.check_model_outputs(outputs, step, micro_step):
                has_issue = True

        # Check loss
        if loss is not None:
            if self.check_loss(loss, step, micro_step):
                has_issue = True

        # Check gradients
        if check_grads:
            has_grad_issue, grad_stats = self.check_gradients(model, step, detailed=True)
            if has_grad_issue:
                has_issue = True
            elif self.verbose and self.rank == 0:
                self.print_gradient_summary(grad_stats, top_k=5)

        # Check parameters
        if check_params:
            has_param_issue, _ = self.check_parameters(model, step, detailed=True)
            if has_param_issue:
                has_issue = True

        return has_issue


def register_nan_hook(model: nn.Module, detector: NaNDetector, step: int):
    """
    Register forward and backward hooks to detect NaN in activations and gradients.

    Args:
        model: PyTorch model
        detector: NaNDetector instance
        step: Current training step
    """
    hooks = []
    hook_count = 0

    # Print info about hook registration
    if detector.rank == 0:
        print(f"\n{'='*80}")
        print(f"Registering NaN detection hooks for all layers...")
        print(f"{'='*80}")

        # Print first 20 modules that will be hooked
        print(f"\nFirst 20 modules that will be monitored:")
        for i, (name, module) in enumerate(model.named_modules()):
            if i < 20:
                module_class = module.__class__.__name__
                print(f"  {i+1}. {name if name else '(root)'} [{module_class}]")
            else:
                break

        total_modules = sum(1 for _ in model.named_modules())
        if total_modules > 20:
            print(f"  ... and {total_modules - 20} more modules")
        print()

    def make_forward_hook(layer_name):
        """Create a forward hook with the layer name captured in closure."""
        def forward_hook(module, input, output):
            """Check outputs of each layer."""
            module_class = module.__class__.__name__
            # Use full layer name, not just class name
            full_name = f"{layer_name} [{module_class}]" if layer_name else f"[{module_class}]"

            if isinstance(output, torch.Tensor):
                # Check for NaN
                has_nan = detector.check_tensor(output, f"Activation: {full_name}", step)

                if has_nan:
                    # Print input information when NaN detected
                    if isinstance(input, tuple) and len(input) > 0:
                        if isinstance(input[0], torch.Tensor):
                            print(f"  Input[0] shape: {input[0].shape}")
                            print(f"  Input[0] has NaN: {torch.isnan(input[0]).any().item()}")
                            if not torch.isnan(input[0]).any():
                                print(f"  Input[0] max: {input[0].abs().max().item():.6e}")
                                print(f"  Input[0] mean: {input[0].abs().mean().item():.6e}")
                    elif isinstance(input, torch.Tensor):
                        print(f"  Input shape: {input.shape}")
                        print(f"  Input has NaN: {torch.isnan(input).any().item()}")
                        if not torch.isnan(input).any():
                            print(f"  Input max: {input.abs().max().item():.6e}")
                            print(f"  Input mean: {input.abs().mean().item():.6e}")

                # Track value ranges on step 0 for key layers (even without NaN)
                elif step == 0 and detector.verbose and detector.rank == 0:
                    # Only track specific layer types to avoid spam
                    if any(keyword in layer_name for keyword in ['attn.c_proj', 'mlp.c_proj', 'h.0.', 'h.1.', 'h.6.', 'h.7.', 'wte']):
                        max_val = output.abs().max().item()
                        mean_val = output.abs().mean().item()
                        if max_val > 10:  # Only print if values are getting large
                            print(f"📊 Value range in {full_name}: max={max_val:.2e}, mean={mean_val:.2e}")

            elif isinstance(output, tuple):
                # Handle multiple outputs
                for i, out in enumerate(output):
                    if isinstance(out, torch.Tensor):
                        detector.check_tensor(out, f"Activation: {full_name} (output_{i})", step)
        return forward_hook

    def make_backward_hook(layer_name):
        """Create a backward hook with the layer name captured in closure."""
        def backward_hook(module, grad_input, grad_output):
            """Check gradients flowing backward through each layer."""
            module_class = module.__class__.__name__
            full_name = f"{layer_name} [{module_class}]" if layer_name else f"[{module_class}]"

            if grad_output is not None and len(grad_output) > 0:
                if isinstance(grad_output[0], torch.Tensor):
                    detector.check_tensor(grad_output[0], f"Grad Output: {full_name}", step)
        return backward_hook

    # Register hooks for all modules including the root
    for name, module in model.named_modules():
        # Register forward hook
        hooks.append(module.register_forward_hook(make_forward_hook(name)))
        # Register backward hook
        hooks.append(module.register_full_backward_hook(make_backward_hook(name)))
        hook_count += 1

    if detector.rank == 0:
        print(f"Registered hooks on {hook_count} modules")
        print(f"{'='*80}\n")

    return hooks


def remove_hooks(hooks: List):
    """Remove all registered hooks."""
    for hook in hooks:
        hook.remove()
