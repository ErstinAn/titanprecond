import torch
import torch.nn as nn
import math
import wandb
from typing import Dict, List, Optional, Tuple
import numpy as np
from collections import defaultdict

class TrainingMonitor:
    """Comprehensive training monitor for tracking various metrics during training."""

    def __init__(self, monitor_interval: int = 100, rank: int = 0):
        self.monitor_interval = monitor_interval
        self.rank = rank
        self.activation_hooks = []
        self.activation_outputs = {}
        self.step_count = 0

    def should_monitor(self, step: int) -> bool:
        """Check if current step should be monitored."""
        return step % self.monitor_interval == 0 and self.rank == 0

    def compute_svd_metrics(self, tensor: torch.Tensor, name: str = "") -> Dict[str, float]:
        """
        Compute SVD-based metrics for a 2D tensor.

        Args:
            tensor: 2D tensor to analyze
            name: Name identifier for the tensor

        Returns:
            Dictionary containing nuclear norm, spectral norm, and effective rank
        """
        if tensor.ndim != 2:
            return {}

        # Move to CPU for SVD computation to avoid memory issues
        tensor_cpu = tensor.detach().cpu().float()

        try:
            # Check for invalid values before SVD
            if torch.isnan(tensor_cpu).any() or torch.isinf(tensor_cpu).any():
                print(f"Warning: NaN/Inf detected in tensor {name}, skipping SVD computation")
                return {}

            # Compute SVD
            S = torch.linalg.svdvals(tensor_cpu)

            # Check SVD results
            if torch.isnan(S).any() or torch.isinf(S).any() or len(S) == 0:
                print(f"Warning: Invalid SVD results for {name}, skipping")
                return {}

            # Nuclear norm (sum of singular values)
            nuclear_norm = torch.sum(S).item()

            # RMS-RMS norm (largest singular value)
            rms_norm = math.sqrt(tensor_cpu.size(1) / tensor_cpu.size(0)) * S[0].item() if len(S) > 0 else 0.0

            # 1-RMS norm (row-wise max norm)
            row_max_norm = torch.max(torch.norm(tensor_cpu, dim=1, p=2)).item() / math.sqrt(tensor_cpu.size(0))

            # RMS → infinity norm (column-wise max norm)
            col_max_norm = torch.max(torch.norm(tensor_cpu, dim=0, p=2)).item() * math.sqrt(tensor_cpu.size(1))

            # sign norm
            sign_norm = torch.max(torch.abs(S)).item()

            # Effective rank (based on entropy of normalized singular values)
            S_sum = torch.sum(S).item()
            if S_sum < 1e-12:  # All singular values are essentially zero
                effective_rank = 0.0
            else:
                S_normalized = S / S_sum
                S_normalized = S_normalized[S_normalized > 1e-12]  # Filter out near-zero values
                if len(S_normalized) > 0:
                    log_S = torch.log(S_normalized + 1e-15)  # Add small epsilon for log stability
                    entropy = -torch.sum(S_normalized * log_S).item()
                    effective_rank = math.exp(entropy)
                else:
                    effective_rank = 0.0

            return {
                f"{name}_Nuclear": nuclear_norm,
                f"{name}_RMS": rms_norm,
                f"{name}_row": row_max_norm,
                f"{name}_col": col_max_norm,
                f"{name}_Sign": sign_norm,
                f"{name}_Erank": effective_rank
            }

        except Exception as e:
            print(f"Warning: SVD computation failed for {name}: {e}")
            return {}

    def monitor_model_parameters(self, model: nn.Module) -> Dict[str, Dict[str, float]]:
        """
        Monitor model parameters' SVD metrics.

        Returns:
            Dictionary with parameter metrics grouped by category
        """
        param_metrics = defaultdict(dict)
        grad_metrics = defaultdict(dict)

        for name, param in model.named_parameters():
            if param.requires_grad and param.ndim == 2:
                # Clean name for wandb (replace dots with underscores)
                clean_name = name.replace('.', '_').replace('/', '_')

                # Monitor parameter values
                param_svd = self.compute_svd_metrics(param.data, f"param_{clean_name}")
                
                param_metrics["parameters"].update(param_svd)

                # Monitor gradients if available
                if param.grad is not None:
                    grad_svd = self.compute_svd_metrics(param.grad.data, f"grad_{clean_name}")
                    grad_metrics["gradients"].update(grad_svd)

        return {"parameters": param_metrics["parameters"], "gradients": grad_metrics["gradients"]}

    def monitor_preconditioners(self, optimizer) -> Dict[str, float]:
        """
        Monitor preconditioner matrices in ASGO optimizer.

        Returns:
            Dictionary with preconditioner metrics
        """
        precond_metrics = {}
        diag_weight_metrics = {}

        if hasattr(optimizer, 'optimizers'):
            # MultiOptimizer case - iterate through multiple optimizers
            for opt_idx, opt in enumerate(optimizer.optimizers):
                if hasattr(opt, 'param_groups') and hasattr(opt, 'state'):
                    # For each parameter group in the optimizer
                    for group in opt.param_groups:
                        # Get the parameter name from the group
                        param_name = group.get('name', f'unknown_param_{opt_idx}')
                        clean_name = param_name.replace('.', '_').replace('/', '_')

                        # Find the corresponding parameter and its state
                        for param in group['params']:
                            if param in opt.state:
                                state = opt.state[param]
                                if 'precond' in state:
                                    precond_tensor = state['precond']
                                    if precond_tensor is not None and precond_tensor.ndim == 2:
                                        # Additional safety check
                                        if precond_tensor.numel() > 0:
                                            precond_svd = self.compute_svd_metrics(precond_tensor, f"precond_{clean_name}")
                                            precond_metrics.update(precond_svd)
                                if 'diag_weight' in state:
                                    diag_weight_tensor = state['diag_weight']
                                    if diag_weight_tensor is not None and diag_weight_tensor.ndim == 1:
                                        # Additional safety check
                                        if diag_weight_tensor.numel() > 0:
                                            diag_weight_diversity = torch.sum(state['diag_weight'] * state['diag_weight'].log()).item()
                                            diag_weight_diversity = -diag_weight_diversity / math.log(len(state['diag_weight']) + 1e-15)
                                            diag_weight_metrics.update({f"diag_weight_diversity_{clean_name}": diag_weight_diversity})
                                
        else:
            # Single optimizer case
            if hasattr(optimizer, 'param_groups') and hasattr(optimizer, 'state'):
                # For each parameter group in the optimizer
                for group in optimizer.param_groups:
                    # Get the parameter name from the group
                    param_name = group.get('name', 'unknown_param')
                    clean_name = param_name.replace('.', '_').replace('/', '_')

                    # Find the corresponding parameter and its state
                    for param in group['params']:
                        if param in optimizer.state:
                            state = optimizer.state[param]
                            if 'precond' in state:
                                precond_tensor = state['precond']
                                if precond_tensor.ndim == 2:
                                    precond_svd = self.compute_svd_metrics(precond_tensor, f"precond_{clean_name}")
                                    precond_metrics.update(precond_svd)

        return {"preconditioners": precond_metrics, "diag_weights": diag_weight_metrics}

    def register_activation_hooks(self, model: nn.Module):
        """Register forward hooks for activation monitoring."""
        def hook_fn(module, input, output, name):
            if self.should_monitor(self.step_count):
                # Store activation output for later analysis
                if isinstance(output, torch.Tensor) and output.ndim >= 2:
                    # Flatten to 2D if needed (batch_size, -1)
                    if output.ndim > 2:
                        output_2d = output.view(output.size(0), -1)
                    else:
                        output_2d = output
                    self.activation_outputs[name] = output_2d.detach()

        # Register hooks for common activation layers
        for name, module in model.named_modules():
            if isinstance(module, (nn.ReLU, nn.GELU, nn.Tanh, nn.Sigmoid, nn.LeakyReLU, nn.SiLU)):
                clean_name = name.replace('.', '_').replace('/', '_')
                hook = module.register_forward_hook(
                    lambda module, input, output, n=clean_name: hook_fn(module, input, output, n)
                )
                self.activation_hooks.append(hook)

    def monitor_activations(self) -> Dict[str, float]:
        """
        Monitor activation function outputs.

        Returns:
            Dictionary with activation metrics
        """
        activation_metrics = {}

        for name, output in self.activation_outputs.items():
            if output.ndim == 2:
                # Compute rank metrics for activation outputs
                activation_svd = self.compute_svd_metrics(output, f"activation_{name}")
                activation_metrics.update(activation_svd)

        # Clear stored activations to save memory
        self.activation_outputs.clear()

        return activation_metrics

    def log_metrics_to_wandb(self, metrics_dict: Dict[str, Dict[str, float]], step: int):
        """
        Log metrics to WandB with proper organization.

        Args:
            metrics_dict: Dictionary containing organized metrics
            step: Current training step
        """
        if self.rank != 0:
            return

        # Combine all metrics into a single wandb.log call for proper time series
        combined_wandb_dict = {}
        for category, metrics in metrics_dict.items():
            if metrics:  # Only log if there are metrics
                # Add category prefix to metric names
                for key, value in metrics.items():
                    combined_wandb_dict[f"{category}/{key}"] = value

        # Log all metrics together in a single call for proper time series
        if combined_wandb_dict:
            wandb.log(combined_wandb_dict, step=step)

    def full_monitoring_step(self, model: nn.Module, optimizer, step: int):
        """
        Perform complete monitoring step including all metrics.

        Args:
            model: The model being trained
            optimizer: The optimizer being used
            step: Current training step
        """
        if not self.should_monitor(step):
            return

        self.step_count = step
        all_metrics = {}

        try:
            if self.rank == 0:
                print(f"[Monitor] Step {step}: Starting monitoring...")

            # Monitor model parameters and gradients
            try:
                param_grad_metrics = self.monitor_model_parameters(model)
                all_metrics.update(param_grad_metrics)
                if self.rank == 0:
                    print(f"[Monitor] Step {step}: Parameters/gradients OK")
            except Exception as e:
                if self.rank == 0:
                    print(f"[Monitor] Step {step}: Parameter monitoring failed: {e}")

            # Monitor preconditioners
            try:
                precond_metrics = self.monitor_preconditioners(optimizer)
                if precond_metrics["preconditioners"]:
                    all_metrics["preconditioners"] = precond_metrics["preconditioners"]
                    if self.rank == 0:
                        print(f"[Monitor] Step {step}: Preconditioners OK")
                if precond_metrics["diag_weights"]:
                    all_metrics["diag_weights"] = precond_metrics["diag_weights"]
                    if self.rank == 0:
                        print(f"[Monitor] Step {step}: Diagonal Weights OK")
            except Exception as e:
                if self.rank == 0:
                    print(f"[Monitor] Step {step}: Preconditioner monitoring failed: {e}")

            # Monitor activations
            try:
                activation_metrics = self.monitor_activations()
                if activation_metrics:
                    all_metrics["activations"] = activation_metrics
                    if self.rank == 0:
                        print(f"[Monitor] Step {step}: Activations OK")
            except Exception as e:
                if self.rank == 0:
                    print(f"[Monitor] Step {step}: Activation monitoring failed: {e}")

            # Log to WandB
            try:
                self.log_metrics_to_wandb(all_metrics, step)
                if self.rank == 0:
                    total_metrics = sum(len(v) if isinstance(v, dict) else 1 for v in all_metrics.values())
                    print(f"[Monitor] Step {step}: Successfully logged {total_metrics} metrics to WandB")
            except Exception as e:
                if self.rank == 0:
                    print(f"[Monitor] Step {step}: WandB logging failed: {e}")

        except Exception as e:
            if self.rank == 0:
                print(f"[Monitor] Step {step}: Monitoring completely failed: {e}")
                import traceback
                traceback.print_exc()

    def cleanup_hooks(self):
        """Remove all registered hooks."""
        for hook in self.activation_hooks:
            hook.remove()
        self.activation_hooks.clear()
        self.activation_outputs.clear()