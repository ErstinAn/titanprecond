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
        self.swiglu_outputs = {}  # Store SwiGLU activation values
        self.step_count = 0
        # QK logits monitoring storage
        self.qk_temp_storage = {}      # Temporary storage for q tensors (cleared after k hook)
        self.qk_logits_max = {}        # Store max QK logits per layer (scalar)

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
            Dictionary containing several norm and rank metrics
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


            # Spectral norm (largest singular value)
            spectral_norm = S[0].item() if len(S) > 0 else 0.0

            # Frobenius norm
            frobenius_norm = torch.norm(tensor_cpu, p='fro').item()

            # output-wise max norm
            output_max_norm = torch.max(torch.norm(tensor_cpu, dim=-1, p=2)).item()

            # input-wise max norm
            input_max_norm = torch.max(torch.norm(tensor_cpu, dim=-2, p=2)).item()

            # abs max norm
            abs_max = torch.max(torch.abs(tensor_cpu)).item()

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
                f"{name}_input_norm": input_max_norm,
                f"{name}_Spectral": spectral_norm,
                f"{name}_Frobenius": frobenius_norm,
                f"{name}_output_max": output_max_norm,
                f"{name}_abs_max": abs_max,
                f"{name}_Erank": effective_rank
            }

        except Exception as e:
            print(f"Warning: SVD computation failed for {name}: {e}")
            return {}

    def compute_activation_metrics(self, tensor: torch.Tensor, name: str = "") -> Dict[str, float]:
        """
        Compute SVD-based metrics for activation tensors.
        Uses Nuclear norm instead of input_norm (compared to compute_svd_metrics).

        Args:
            tensor: 2D tensor to analyze
            name: Name identifier for the tensor

        Returns:
            Dictionary containing: Nuclear, Spectral, Frobenius, output_max, abs_max, Erank
        """
        if tensor.ndim != 2:
            return {}

        tensor_cpu = tensor.detach().cpu().float()

        try:
            if torch.isnan(tensor_cpu).any() or torch.isinf(tensor_cpu).any():
                print(f"Warning: NaN/Inf detected in tensor {name}, skipping computation")
                return {}

            S = torch.linalg.svdvals(tensor_cpu)

            if torch.isnan(S).any() or torch.isinf(S).any() or len(S) == 0:
                print(f"Warning: Invalid SVD results for {name}, skipping")
                return {}

            # Nuclear norm (sum of singular values)
            nuclear_norm = torch.sum(S).item()

            # Spectral norm (largest singular value)
            spectral_norm = S[0].item() if len(S) > 0 else 0.0

            # Frobenius norm
            frobenius_norm = torch.norm(tensor_cpu, p='fro').item()

            # output-wise max norm
            output_max_norm = torch.max(torch.norm(tensor_cpu, dim=-1, p=2)).item()

            # abs max (maximum absolute value of tensor elements)
            abs_max = torch.max(torch.abs(tensor_cpu)).item()

            # Effective rank
            S_sum = nuclear_norm
            if S_sum < 1e-12:
                effective_rank = 0.0
            else:
                S_normalized = S / S_sum
                S_normalized = S_normalized[S_normalized > 1e-12]
                if len(S_normalized) > 0:
                    log_S = torch.log(S_normalized + 1e-15)
                    entropy = -torch.sum(S_normalized * log_S).item()
                    effective_rank = math.exp(entropy)
                else:
                    effective_rank = 0.0

            return {
                f"{name}_Nuclear": nuclear_norm,
                f"{name}_Spectral": spectral_norm,
                f"{name}_Frobenius": frobenius_norm,
                f"{name}_output_max": output_max_norm,
                f"{name}_abs_max": abs_max,
                f"{name}_Erank": effective_rank
            }

        except Exception as e:
            print(f"Warning: Activation metrics computation failed for {name}: {e}")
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

    def monitor_optimizer_state(self, optimizer) -> Dict[str, float]:
        """
        Monitor optimizer state matrices (e.g., preconditioners, updates).

        Returns:
            Dictionary with optimizer state metrics
        """
        precond_metrics = {}
        update_metrics = {}
        diag_precond = {}

        if hasattr(optimizer, 'optimizers'):
            # MultiOptimizer case
            for opt_idx, opt in enumerate(optimizer.optimizers):
                if hasattr(opt, 'param_groups') and hasattr(opt, 'state'):
                    for group in opt.param_groups:
                        param_name = group.get('name', f'unknown_param_{opt_idx}')
                        clean_name = param_name.replace('.', '_').replace('/', '_')
                        for param in group['params']:
                            if param in opt.state:
                                state = opt.state[param]
                                if 'update' in state:
                                    update_tensor = state['update']
                                    if update_tensor is not None and update_tensor.ndim == 2 and update_tensor.numel() > 0:
                                        update_svd = self.compute_svd_metrics(update_tensor, f"update_{clean_name}")
                                        update_metrics.update(update_svd)
                                if 'precond' in state:
                                    precond_tensor = state['precond']
                                    if precond_tensor.ndim == 2:
                                        precond_svd = self.compute_svd_metrics(precond_tensor, f"precond_{clean_name}")
                                        precond_metrics.update(precond_svd)
                                if 'diag_precond' in state:
                                    diag_tensor = state['diag_precond']
                                    if diag_tensor.ndim == 1:
                                        diag_name = f"diag_precond_{clean_name}"
                                        diag_precond[diag_name] = {
                                            f"{diag_name}_full": diag_tensor.cpu().numpy(),
                                            f"{diag_name}_mean": diag_tensor.mean().item(),
                                            f"{diag_name}_std": diag_tensor.std().item(),
                                            f"{diag_name}_min": diag_tensor.min().item(),
                                            f"{diag_name}_max": diag_tensor.max().item(),
                                        }

        return {"preconditioners": precond_metrics, "updates": update_metrics, "diag_preconds": diag_precond}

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

        # Hook for SwiGLU output (input to mlp.c_proj)
        def swiglu_hook_fn(module, input, output, name):
            if self.should_monitor(self.step_count):
                # input[0] is the input to c_proj, which is the SwiGLU output (gate * up)
                if isinstance(input, tuple) and len(input) > 0:
                    self.swiglu_outputs[name] = input[0].detach()

        # Register hooks for common activation layers
        for name, module in model.named_modules():
            if isinstance(module, (nn.ReLU, nn.GELU, nn.Tanh, nn.Sigmoid, nn.LeakyReLU, nn.SiLU)):
                clean_name = name.replace('.', '_').replace('/', '_')
                hook = module.register_forward_hook(
                    lambda module, input, output, n=clean_name: hook_fn(module, input, output, n)
                )
                self.activation_hooks.append(hook)

        # Register hooks for mlp.c_Mproj layers (to capture SwiGLU output)
        for name, module in model.named_modules():
            if 'mlp.c_Mproj' in name and isinstance(module, nn.Linear):
                clean_name = name.replace('.', '_').replace('/', '_')
                hook = module.register_forward_hook(
                    lambda m, inp, out, n=clean_name: swiglu_hook_fn(m, inp, out, n)
                )
                self.activation_hooks.append(hook)

    def register_qk_logits_hooks(self, model: nn.Module):
        """Register hooks on c_q and c_k to compute max QK logits."""
        # Build module dict for looking up attention modules
        module_dict = dict(model.named_modules())

        def c_q_hook(module, input, output, layer_name):
            """Store q tensor temporarily when monitoring."""
            if self.should_monitor(self.step_count):
                # output shape: (B, T, n_head * head_dim)
                self.qk_temp_storage[layer_name] = output.detach()

        def c_k_hook(module, input, output, layer_name, head_dim):
            """Compute max QK logits immediately, then clear q."""
            if self.should_monitor(self.step_count):
                if layer_name not in self.qk_temp_storage:
                    return

                q = self.qk_temp_storage[layer_name]  # (B, T, n_head * head_dim)
                k = output.detach()                    # (B, T, n_kv_head * head_dim)

                # Reshape to (B, T, H, D) then transpose to (B, H, T, D)
                B, T, _ = q.shape
                n_head = q.shape[-1] // head_dim
                n_kv_head = k.shape[-1] // head_dim

                q = q.view(B, T, n_head, head_dim).transpose(1, 2)      # (B, H, T, D)
                k = k.view(B, T, n_kv_head, head_dim).transpose(1, 2)   # (B, Hk, T, D)

                # Handle MQA: repeat k heads to match q heads
                if n_kv_head < n_head:
                    nrep = n_head // n_kv_head
                    k = k.repeat_interleave(nrep, dim=1)  # (B, H, T, D)

                # Compute scaled QK^T and take global max
                # QK^T shape: (B, H, T, T) → take max across all dims → scalar
                scale = 1.0 / math.sqrt(head_dim)
                qk_max = (torch.matmul(q, k.transpose(-2, -1)) * scale).max().item()

                self.qk_logits_max[layer_name] = qk_max

                # Clear temporary q storage to save memory
                del self.qk_temp_storage[layer_name]

        # Register hooks for each attention layer
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear) and '.c_q' in name:
                layer_name = name.rsplit('.c_q', 1)[0]  # e.g., "transformer.h.0.attn" or "module.transformer.h.0.attn"
                # Get head_dim from the attention module
                if layer_name in module_dict:
                    attn_module = module_dict[layer_name]
                    if hasattr(attn_module, 'head_dim'):
                        head_dim = attn_module.head_dim

                        hook = module.register_forward_hook(
                            lambda m, inp, out, ln=layer_name: c_q_hook(m, inp, out, ln)
                        )
                        self.activation_hooks.append(hook)

            elif isinstance(module, nn.Linear) and '.c_k' in name:
                layer_name = name.rsplit('.c_k', 1)[0]
                if layer_name in module_dict:
                    attn_module = module_dict[layer_name]
                    if hasattr(attn_module, 'head_dim'):
                        head_dim = attn_module.head_dim

                        hook = module.register_forward_hook(
                            lambda m, inp, out, ln=layer_name, hd=head_dim: c_k_hook(m, inp, out, ln, hd)
                        )
                        self.activation_hooks.append(hook)

    def get_qk_logits_metrics(self) -> Dict[str, float]:
        """Get QK logits metrics and clear storage."""
        metrics = {}

        if self.qk_logits_max:
            global_max = max(self.qk_logits_max.values())
            metrics["qk_logits_max_global"] = global_max

            # Per-layer metrics
            for layer_name, max_val in self.qk_logits_max.items():
                clean_name = layer_name.replace('.', '_')
                metrics[f"qk_logits_max_{clean_name}"] = max_val

        # Clear storage
        self.qk_logits_max.clear()
        self.qk_temp_storage.clear()

        return metrics

    def monitor_activations(self) -> Dict[str, float]:
        """
        Monitor activation function outputs.

        Returns:
            Dictionary with activation metrics
        """
        activation_metrics = {}

        for name, output in self.activation_outputs.items():
            if output.ndim == 2:
                # Compute rank metrics for activation outputs (using Nuclear norm instead of input_norm)
                activation_svd = self.compute_activation_metrics(output, f"activation_{name}")
                activation_metrics.update(activation_svd)

        # Clear stored activations to save memory
        self.activation_outputs.clear()

        return activation_metrics

    def monitor_swiglu_activations(self) -> Dict[str, float]:
        """
        Monitor all layers' SwiGLU activation values using activation metrics.

        Returns:
            Dictionary with SwiGLU activation metrics (Nuclear, Spectral, Frobenius, output_max, abs_max, Erank)
        """
        metrics = {}
        for name, tensor in self.swiglu_outputs.items():
            # Reshape (B, T, D) to 2D (B*T, D) for SVD computation
            if tensor.ndim == 3:
                B, T, D = tensor.shape
                tensor_2d = tensor.view(B * T, D)
            else:
                tensor_2d = tensor

            # Use compute_activation_metrics (Nuclear norm instead of input_norm)
            stats = self.compute_activation_metrics(tensor_2d, f"swiglu_{name}")
            metrics.update(stats)
        self.swiglu_outputs.clear()
        return metrics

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
                precond_metrics = self.monitor_optimizer_state(optimizer)
                if precond_metrics["preconditioners"]:
                    all_metrics["preconditioners"] = precond_metrics["preconditioners"]
                    if self.rank == 0:
                        print(f"[Monitor] Step {step}: Preconditioners OK")
                if precond_metrics["diag_preconds"]:
                    all_metrics["diag_preconds"] = precond_metrics["diag_preconds"]
                    if self.rank == 0:
                        print(f"[Monitor] Step {step}: Diagonal Preconditioners OK")
                if precond_metrics["updates"]:
                    all_metrics["updates"] = precond_metrics["updates"]
                    if self.rank == 0:
                        print(f"[Monitor] Step {step}: Updates OK")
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

            # Monitor SwiGLU activations
            try:
                swiglu_metrics = self.monitor_swiglu_activations()
                if swiglu_metrics:
                    all_metrics["swiglu_activations"] = swiglu_metrics
                    if self.rank == 0:
                        print(f"[Monitor] Step {step}: SwiGLU activations OK")
            except Exception as e:
                if self.rank == 0:
                    print(f"[Monitor] Step {step}: SwiGLU monitoring failed: {e}")

            # Monitor QK logits (hooks already computed during forward pass)
            try:
                qk_metrics = self.get_qk_logits_metrics()
                if qk_metrics:
                    all_metrics["qk_logits"] = qk_metrics
                    if self.rank == 0:
                        print(f"[Monitor] Step {step}: QK logits OK")
            except Exception as e:
                if self.rank == 0:
                    print(f"[Monitor] Step {step}: QK logits monitoring failed: {e}")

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
        self.swiglu_outputs.clear()
        self.qk_logits_max.clear()
        self.qk_temp_storage.clear()