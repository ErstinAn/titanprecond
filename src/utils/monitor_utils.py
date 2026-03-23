import torch
import torch.nn as nn
import math
import wandb
from typing import Dict, List, Optional, Tuple
import numpy as np
from collections import defaultdict

def power_iteration_random_init(W, steps=20):
    """
    针对 Update Direction 使用：随机初始化并多步迭代
    """
    is_3d = W.ndim == 3
    if not is_3d: W = W.unsqueeze(0)
    b, m, n = W.shape

    u = torch.randn(b, m, 1, device=W.device, dtype=W.dtype)
    u = u / (u.norm(dim=1, keepdim=True) + 1e-8)

    v = None
    for _ in range(steps):
        v = torch.bmm(W.transpose(1, 2), u)
        v = v / (v.norm(dim=1, keepdim=True) + 1e-8)
        u = torch.bmm(W, v)
        u = u / (u.norm(dim=1, keepdim=True) + 1e-8)

    sigma = torch.bmm(torch.bmm(u.transpose(1, 2), W), v)
    if not is_3d: sigma = sigma.squeeze(0).squeeze(-1).squeeze(-1)
    return sigma

class TrainingMonitor:
    """Comprehensive training monitor for tracking various metrics during training."""

    def __init__(self, monitor_interval: int = 100, rank: int = 0):
        self.monitor_interval = monitor_interval
        self.rank = rank
        self.activation_hooks = []
        self.swiglu_inputs = {}  # Store activation = Swish(xW) ⊙ xV (c_Mproj input)
        self.swiglu_gate = {}   # Store Swish(xW) — output of silu module
        self.swiglu_up = {}     # Store xV — output of c_fc2 module
        # QK logits monitoring storage
        self.qk_temp_storage = {}      # Temporary storage for q tensors (cleared after k hook)
        self.qk_logits_max = {}        # Store max QK logits per layer (scalar)

    def should_monitor(self, step: int) -> bool:
        """Check if current step should be monitored."""
        return step % self.monitor_interval == 0 and self.rank == 0
    

    def compute_svd_metrics(self, tensor: torch.Tensor, name: str = "") -> Dict[str, float]:
        """
        Compute metrics using power iteration for a 2D tensor.

        Args:
            tensor: 2D tensor to analyze
            name: Name identifier for the tensor

        Returns:
            Dictionary containing several norm and rank metrics
        """
        if tensor.ndim != 2:
            return {}

        tensor_float = tensor.detach().float()  # Keep on original device

        try:
            if torch.isnan(tensor_float).any() or torch.isinf(tensor_float).any():
                print(f"Warning: NaN/Inf detected in tensor {name}, skipping")
                return {}

            # Use power iteration to compute spectral norm
            spectral_norm = power_iteration_random_init(tensor_float, steps=20).item()

            # Frobenius norm
            frobenius_norm = torch.norm(tensor_float, p='fro').item()

            # output-wise max norm
            output_max_norm = torch.max(torch.norm(tensor_float, dim=-1, p=2)).item()

            # input-wise max norm
            input_max_norm = torch.max(torch.norm(tensor_float, dim=-2, p=2)).item()

            # abs max
            abs_max = torch.max(torch.abs(tensor_float)).item()

            # Stable rank = frobenius^2 / spectral^2
            if spectral_norm > 1e-12:
                stable_rank = (frobenius_norm ** 2) / (spectral_norm ** 2)
            else:
                stable_rank = 0.0

            return {
                f"{name}_input_norm": input_max_norm,
                f"{name}_Spectral": spectral_norm,
                f"{name}_output_max": output_max_norm,
                f"{name}_abs_max": abs_max,
                f"{name}_Srank": stable_rank,
                f"{name}_Frobenius": frobenius_norm,
            }

        except Exception as e:
            print(f"Warning: Metrics computation failed for {name}: {e}")
            return {}

    def compute_simple_vector_metrics(self, tensor: torch.Tensor, name: str = "") -> Dict[str, float]:
        """
        Compute simple vector metrics: L1 norm, L2 norm, max absolute value.
        Flattens the tensor to a 1D vector before computing.

        Args:
            tensor: Tensor of any shape
            name: Name identifier for the tensor

        Returns:
            Dictionary containing l1_norm, l2_norm, abs_max
        """
        flat = tensor.detach().float().flatten()

        try:
            if torch.isnan(flat).any() or torch.isinf(flat).any():
                print(f"Warning: NaN/Inf detected in tensor {name}, skipping")
                return {}

            l1_norm = torch.sum(torch.abs(flat)).item()
            l2_norm = torch.norm(flat, p=2).item()
            abs_max = torch.max(torch.abs(flat)).item()

            return {
                f"{name}_l1_norm": l1_norm,
                f"{name}_l2_norm": l2_norm,
                f"{name}_abs_max": abs_max,
            }

        except Exception as e:
            print(f"Warning: Vector metrics computation failed for {name}: {e}")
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

    def monitor_optimizer_state_light(self, optimizer) -> Dict[str, float]:
        """
        Read pre-computed similarity and angle_rotation from optimizer state.
        Designed to be called every step (no computation, just reads state).

        Returns:
            Flat dictionary of metrics ready for wandb.log().
        """
        metrics = {}

        if hasattr(optimizer, 'optimizers'):
            for opt_idx, opt in enumerate(optimizer.optimizers):
                if not (hasattr(opt, 'param_groups') and hasattr(opt, 'state')):
                    continue
                for group in opt.param_groups:
                    param_name = group.get('name', f'unknown_param_{opt_idx}')
                    clean_name = param_name.replace('.', '_').replace('/', '_')
                    for param in group['params']:
                        if param not in opt.state:
                            continue
                        state = opt.state[param]

                        for key in ('similarity', 'angle_rotation', 'similarity_u', 'similarity_v', 'angle_rotation_bound'):
                            if key not in state:
                                continue
                            val = state[key]
                            if val.ndim == 0:
                                # Scalar
                                metrics[f"rotation/{clean_name}_{key}"] = val.item()
                            else:
                                # Per-head tensor
                                for i in range(val.numel()):
                                    metrics[f"rotation/{clean_name}_head{i}_{key}"] = val[i].item()

        return metrics

    def monitor_optimizer_state(self, optimizer) -> Dict[str, float]:
        """
        Monitor optimizer state (e.g., h_func).
        similarity and angle_rotation are logged per-step via monitor_optimizer_state_light.

        Returns:
            Dictionary with optimizer state metrics
        """
        FuncValue_metrics = {}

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
                                if 'h_func' in state:
                                    FuncValue_metrics[f"func_value_{clean_name}"] = state['h_func'] if isinstance(state['h_func'], float) else state['h_func'].item()

        return {"h_func": FuncValue_metrics}

    def register_monitoring_hooks(self, model: nn.Module):
        """Register forward hooks for monitoring SwiGLU internals and QK logits.

        Hooks registered:
        - mlp.silu: captures Swish(xW) gate activation
        - mlp.c_fc2: captures xV up projection
        - mlp.c_Mproj: captures input = Swish(xW) ⊙ xV (gated activation)
        - c_q / c_k: captures QK logits

        Called lazily only on monitoring steps, then removed after processing.
        """
        def gate_hook_fn(module, input, output, name):
            self.swiglu_gate[name] = output.detach().cpu()

        def up_hook_fn(module, input, output, name):
            self.swiglu_up[name] = output.detach().cpu()

        def swiglu_hook_fn(module, input, output, name):
            if isinstance(input, tuple) and len(input) > 0:
                self.swiglu_inputs[name] = input[0].detach().cpu()

        module_dict = dict(model.named_modules())

        def c_q_hook(module, input, output, layer_name):
            self.qk_temp_storage[layer_name] = output.detach()

        def c_k_hook(module, input, output, layer_name, head_dim):
            if layer_name not in self.qk_temp_storage:
                return

            q = self.qk_temp_storage[layer_name]  # (B, T, n_head * head_dim)
            k = output.detach()                    # (B, T, n_kv_head * head_dim)

            B, T, _ = q.shape
            n_head = q.shape[-1] // head_dim
            n_kv_head = k.shape[-1] // head_dim

            q = q.view(B, T, n_head, head_dim).transpose(1, 2)      # (B, H, T, D)
            k = k.view(B, T, n_kv_head, head_dim).transpose(1, 2)   # (B, Hk, T, D)

            if n_kv_head < n_head:
                nrep = n_head // n_kv_head
                k = k.repeat_interleave(nrep, dim=1)  # (B, H, T, D)

            scale = 1.0 / math.sqrt(head_dim)
            chunk_size = 128
            global_max = float('-inf')
            for i in range(0, T, chunk_size):
                end_i = min(i + chunk_size, T)
                q_chunk = q[:, :, i:end_i, :]
                chunk_qk = torch.matmul(q_chunk, k.transpose(-2, -1)) * scale
                chunk_max = chunk_qk.max().item()
                global_max = max(global_max, chunk_max)
                del chunk_qk

            self.qk_logits_max[layer_name] = global_max

            del self.qk_temp_storage[layer_name]
            del q, k

        for name, module in model.named_modules():
            clean_name = name.replace('.', '_').replace('/', '_')

            # Swish(xW) — gate activation output
            if 'mlp.silu' in name and isinstance(module, nn.SiLU):
                hook = module.register_forward_hook(
                    lambda m, inp, out, n=clean_name: gate_hook_fn(m, inp, out, n)
                )
                self.activation_hooks.append(hook)

            # xV — up projection output
            elif 'mlp.c_fc2' in name and isinstance(module, nn.Linear):
                hook = module.register_forward_hook(
                    lambda m, inp, out, n=clean_name: up_hook_fn(m, inp, out, n)
                )
                self.activation_hooks.append(hook)

            # activation = Swish(xW) ⊙ xV — input to c_Mproj
            elif 'mlp.c_Mproj' in name and isinstance(module, nn.Linear):
                hook = module.register_forward_hook(
                    lambda m, inp, out, n=clean_name: swiglu_hook_fn(m, inp, out, n)
                )
                self.activation_hooks.append(hook)

            # QK logits hooks
            elif isinstance(module, nn.Linear) and '.c_q' in name:
                layer_name = name.rsplit('.c_q', 1)[0]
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

    def unregister_monitoring_hooks(self):
        """Remove all monitoring hooks and clear captured data."""
        for hook in self.activation_hooks:
            hook.remove()
        self.activation_hooks.clear()
        self.swiglu_inputs.clear()
        self.swiglu_gate.clear()
        self.swiglu_up.clear()
        self.qk_temp_storage.clear()
        self.qk_logits_max.clear()

    def get_qk_logits_metrics(self) -> Dict[str, float]:
        """Get QK logits metrics (without clearing — unregister handles that)."""
        metrics = {}

        if self.qk_logits_max:
            global_max = max(self.qk_logits_max.values())
            metrics["qk_logits_max_global"] = global_max

            for layer_name, max_val in self.qk_logits_max.items():
                clean_name = layer_name.replace('.', '_')
                metrics[f"qk_logits_max_{clean_name}"] = max_val

        return metrics

    def monitor_swiglu_inputs(self) -> Dict[str, Dict[str, float]]:
        """
        Monitor all SwiGLU internal activations using simple vector metrics.

        Monitors three signals per MLP block:
        - Swish(xW): gate activation (output of silu)
        - xV: up projection (output of c_fc2)
        - Swish(xW) ⊙ xV: gated activation (input to c_Mproj)

        Returns:
            Dict of dicts, each key is a separate WandB category:
            - swiglu_gate: Swish(xW) metrics
            - swiglu_up: xV metrics
            - swiglu_act: Swish(xW) ⊙ xV metrics
        """
        result = {}
        # Swish(xW) — gate activation
        gate_metrics = {}
        for name, tensor in self.swiglu_gate.items():
            gate_metrics.update(self.compute_simple_vector_metrics(tensor, f"Swish_{name}"))
        if gate_metrics:
            result["Swish"] = gate_metrics

        # xV — up projection
        up_metrics = {}
        for name, tensor in self.swiglu_up.items():
            up_metrics.update(self.compute_simple_vector_metrics(tensor, f"Up_xV_{name}"))
        if up_metrics:
            result["Vx_up"] = up_metrics

        # Swish(xW) ⊙ xV — gated activation
        act_metrics = {}
        for name, tensor in self.swiglu_inputs.items():
            act_metrics.update(self.compute_simple_vector_metrics(tensor, f"SwiGLU_{name}"))
        if act_metrics:
            result["swiglu_act"] = act_metrics

        return result

    def monitor_rmsnorm_parameters(self, model: nn.Module) -> Dict[str, float]:
        """
        Monitor RMSNorm layer weights using simple vector metrics.

        Returns:
            Dictionary with L1 norm, L2 norm, abs_max per RMSNorm layer
        """
        metrics = {}
        for name, module in model.named_modules():
            if isinstance(module, nn.RMSNorm):
                clean_name = name.replace('.', '_').replace('/', '_')
                stats = self.compute_simple_vector_metrics(module.weight, clean_name)
                metrics.update(stats)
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
            combined_wandb_dict["global_step"] = step
            wandb.log(combined_wandb_dict)

    def full_monitoring_step(self, model: nn.Module, optimizer, step: int):
        """
        Perform complete monitoring step including all metrics.
        Caller is responsible for checking should_monitor() and registering hooks beforehand.

        Args:
            model: The model being trained
            optimizer: The optimizer being used
            step: Current training step
        """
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

            # Monitor optimizer state (h_func only; similarity/angle logged per-step)
            try:
                opt_state_metrics = self.monitor_optimizer_state(optimizer)
                if opt_state_metrics.get("h_func"):
                    all_metrics["h_func"] = opt_state_metrics["h_func"]
                    if self.rank == 0:
                        print(f"[Monitor] Step {step}: Lagrange Func Value OK")
            except Exception as e:
                if self.rank == 0:
                    print(f"[Monitor] Step {step}: Optimizer state monitoring failed: {e}")

            # Monitor SwiGLU inputs (c_Mproj input captured by hooks)
            try:
                swiglu_metrics = self.monitor_swiglu_inputs()
                # Immediately free CPU memory from hook-captured tensors
                self.swiglu_inputs.clear()
                self.swiglu_gate.clear()
                self.swiglu_up.clear()
                if swiglu_metrics:
                    all_metrics.update(swiglu_metrics)  # each key is its own WandB category
                    if self.rank == 0:
                        print(f"[Monitor] Step {step}: SwiGLU inputs OK")
            except Exception as e:
                if self.rank == 0:
                    print(f"[Monitor] Step {step}: SwiGLU monitoring failed: {e}")

            # Monitor RMSNorm parameters (no hooks needed)
            try:
                rmsnorm_metrics = self.monitor_rmsnorm_parameters(model)
                if rmsnorm_metrics:
                    all_metrics["rmsnorm"] = rmsnorm_metrics
                    if self.rank == 0:
                        print(f"[Monitor] Step {step}: RMSNorm parameters OK")
            except Exception as e:
                if self.rank == 0:
                    print(f"[Monitor] Step {step}: RMSNorm monitoring failed: {e}")

            # Monitor QK logits (hooks already computed during forward pass)
            try:
                qk_metrics = self.get_qk_logits_metrics()
                # Immediately free GPU memory from QK hook data
                self.qk_logits_max.clear()
                self.qk_temp_storage.clear()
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
        """Remove all registered hooks and clear all captured data."""
        for hook in self.activation_hooks:
            hook.remove()
        self.activation_hooks.clear()
        self.swiglu_inputs.clear()
        self.swiglu_gate.clear()
        self.swiglu_up.clear()
        self.qk_logits_max.clear()
        self.qk_temp_storage.clear()