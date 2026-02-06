import torch
import math
from config import *
from optimizers.utils.matrix_decom import zeropower_via_PolarExpress
from einops import rearrange

# This is Reimannian Spectral Gradient optimizer with various constraints:
# The update method is following the Projected Gradient Descent (PGD) framework on manifolds:
# W_{t+1} = Retract( W_t - lr * R * Normalize(Msign{T_{W_t}M}(M_t))) where M_t is the momentum

def power_iteration_warm_start(W, u_init, steps=1):
    """
    针对 W 使用：利用缓存的 u_init 进行快速更新 (Warm Start)
    """
    is_3d = W.ndim == 3
    if not is_3d:
        W = W.unsqueeze(0)
        if u_init.ndim == 2:
            u_init = u_init.unsqueeze(0)

    u = u_init
    v = None
    for _ in range(steps):
        v = torch.bmm(W.transpose(1, 2), u)
        v = v / (v.norm(dim=1, keepdim=True) + 1e-8)
        u = torch.bmm(W, v)
        u = u / (u.norm(dim=1, keepdim=True) + 1e-8)

    sigma = torch.bmm(torch.bmm(u.transpose(1, 2), W), v)

    if not is_3d:
        u, v, sigma = u.squeeze(0), v.squeeze(0), sigma.squeeze(0).squeeze(-1).squeeze(-1)
    return u, v, sigma


def power_iteration_random_init(W, steps=10):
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


class RSG(torch.optim.Optimizer):
    def __init__(self, params, names, cfg):
        defaults = dict(
            lr=cfg.optimizer.learning_rate,
            weight_decay=cfg.optimizer.weight_decay,
            momentum=cfg.optimizer.beta1,
            constraint_type=getattr(cfg.optimizer, 'constraint_type', 'spectral'),
            radius_scale=getattr(cfg.optimizer, 'radius_scale', 2.0),
            use_retraction=getattr(cfg.optimizer, 'use_retraction', True)
        )
        optim_groups = []
        for name, param in zip(names, params):
            optim_groups.append({'name': name, 'params': param})
        super().__init__(optim_groups, defaults)

        # QK split configuration
        self.q_names = {"c_q"} if getattr(cfg.optimizer, 'qkv_split', False) else {}
        self.kv_names = {"c_k", "c_v"} if getattr(cfg.optimizer, 'qkv_split', False) else {}
        self.n_head = cfg.model.n_head
        self.n_kv_head = cfg.model.n_kv_head

        # Update logging configuration
        self.log_update = getattr(cfg.train, 'log_update', False)

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr = group['lr']
            momentum = group['momentum']
            c = group['radius_scale']
            use_retraction = group['use_retraction']
            ctype = group['constraint_type']

            for p in group['params']:
                if p.grad is None:
                    continue

                # === 1. Reshape Logic ===
                # NOTE: nn.Linear weight shape is (out_features, in_features)
                # For c_q: (n_head * head_dim, n_embd) -> we split FIRST dim by heads
                # For c_k/v: (n_kv_head * head_dim, n_embd) -> we split FIRST dim by heads
                is_reshaped = False
                if any(qname in group['name'] for qname in self.q_names) and p.ndim >= 2:
                    grad = rearrange(p.grad, '(h d) n -> h d n', h=self.n_head)
                    weight_view = rearrange(p.data, '(h d) n -> h d n', h=self.n_head)
                    is_reshaped = True
                    reshape_heads = self.n_head
                elif any(kvname in group['name'] for kvname in self.kv_names) and p.ndim >= 2:
                    grad = rearrange(p.grad, '(h d) n -> h d n', h=self.n_kv_head)
                    weight_view = rearrange(p.data, '(h d) n -> h d n', h=self.n_kv_head)
                    is_reshaped = True
                    reshape_heads = self.n_kv_head
                else:
                    grad = p.grad
                    weight_view = p.data

                # === 2. Muon Momentum & Msign ===
                state = self.state[p]
                if len(state) == 0:
                    state['momentum_buffer'] = torch.zeros_like(grad)
                    state['step'] = 0
                    if self.log_update:
                        state['update'] = torch.zeros_like(p.grad)
                    if ctype == 'spectral':
                        b, m, _ = (weight_view.shape if weight_view.ndim == 3 else (1, *weight_view.shape))
                        state['u'] = torch.randn(b, m, 1, device=p.device, dtype=p.dtype)
                        state['u'] = state['u'] / (state['u'].norm(dim=1, keepdim=True) + 1e-8)

                buf = state['momentum_buffer']
                buf.lerp_(grad, 1 - momentum)
                
                # === 3. Project momentum to tangent space ===

                d_out, d_in = weight_view.shape[-2], weight_view.shape[-1]

                if ctype == 'spectral':
                    u_cached = state['u']
                    u, v, sigma = power_iteration_warm_start(weight_view, u_cached, steps=1)
                    state['u'] = u

                    R = c * math.sqrt(d_out / d_in)
                    Mv = torch.matmul(buf, v)
                    alpha = torch.matmul(u.transpose(-2, -1), Mv)
                    projection_term = torch.matmul(alpha * u, v.transpose(-2, -1))

                elif 'frobenius' in ctype:
                    dim_reduce = (-2, -1) if weight_view.ndim == 3 else None
                    w_norm = weight_view.norm(p='fro', dim=dim_reduce, keepdim=True)
                    R = c * math.sqrt(d_out) if ctype == 'kaiyue_frobenius' else (c * d_out) / (math.sqrt(d_out) + math.sqrt(d_in))
                    W_dir = weight_view / (w_norm ** 2 + 1e-8)
                    if weight_view.ndim == 3:
                        alpha = (buf * W_dir).sum(dim=(-2, -1), keepdim=True)
                    else:
                        alpha = (buf * W_dir).sum()
                    projection_term = alpha * W_dir
                

                elif ctype == 'output_oblique':
                    # Row normalization: each output neuron has norm R = c * sqrt(d_in)
                    R = c * math.sqrt(d_in)
                    row_norms = weight_view.norm(p=2, dim=-1, keepdim=True)
                    W_rows_normed = weight_view / (row_norms + 1e-8)
                    dots = (buf * W_rows_normed).sum(dim=-1, keepdim=True)
                    projection_term = dots * W_rows_normed

                elif ctype == 'input_oblique':
                    # Column normalization: each input neuron has norm R = c * sqrt(d_out)
                    R = c * math.sqrt(d_out)
                    col_norms = weight_view.norm(p=2, dim=-2, keepdim=True)
                    W_cols_normed = weight_view / (col_norms + 1e-8)
                    dots = (buf * W_cols_normed).sum(dim=-2, keepdim=True)
                    projection_term = dots * W_cols_normed

                else:
                    raise ValueError(f"Invalid constraint_type: {ctype}. Expected 'spectral', 'frobenius', 'output_oblique', or 'input_oblique'.")

                Rie_buf = buf - projection_term

                # === 4. Compute the Muon update direction by Msign ===
                if Rie_buf.ndim == 4:
                    Rie_buf = Rie_buf.view(len(buf), -1)
                else:
                    Rie_buf = Rie_buf

                update_direction = zeropower_via_PolarExpress(Rie_buf, steps=10)
                if update_direction.shape != weight_view.shape:
                    update_direction = update_direction.view_as(weight_view)
                update_direction = update_direction.to(weight_view.dtype)
                

                # === 5. Normalization of Update O ===
                if ctype == 'spectral':
                    sigma_update = power_iteration_random_init(update_direction, steps=10)
                    update_direction.div_(sigma_update + 1e-8)

                elif 'frobenius' in ctype:
                    dim_reduce = (-2, -1) if update_direction.ndim == 3 else None
                    norm_update = update_direction.norm(p='fro', dim=dim_reduce, keepdim=True)
                    update_direction.div_(norm_update + 1e-8)

                elif ctype == 'output_oblique':
                    row_norms_update = update_direction.norm(p=2, dim=-1, keepdim=True)
                    update_direction.div_(row_norms_update + 1e-8)

                elif ctype == 'input_oblique':
                    col_norms_update = update_direction.norm(p=2, dim=-2, keepdim=True)
                    update_direction.div_(col_norms_update + 1e-8)
                else:
                    raise ValueError(f"Invalid constraint_type: {ctype}. Expected 'spectral', 'frobenius', 'output_oblique', or 'input_oblique'.")
                # === 5. Update ===
                state['step'] += 1

                if group['weight_decay'] > 0:
                    weight_view.mul_(1 - lr * group['weight_decay'])

                # Store update direction for monitoring (including scale)
                if self.log_update:
                    if is_reshaped:
                        state['update'].copy_(rearrange(update_direction, 'h d n -> (h d) n', h=reshape_heads))
                    else:
                        state['update'].copy_(update_direction)

                weight_view.add_(update_direction, alpha=-lr * R)

                # === 6. Retraction ===
                if use_retraction:
                    if ctype == 'spectral':
                        _, _, current_val = power_iteration_warm_start(weight_view, state['u'], steps=2)
                    elif 'frobenius' in ctype:
                        dim_reduce = (-2, -1) if weight_view.ndim == 3 else None
                        current_val = weight_view.norm(p='fro', dim=dim_reduce, keepdim=True)
                    elif ctype == 'output_oblique':
                        current_val = weight_view.norm(p=2, dim=-1, keepdim=True)

                    elif ctype == 'input_oblique':
                        current_val = weight_view.norm(p=2, dim=-2, keepdim=True)

                    scale_factor = R / (current_val + 1e-8)
                    weight_view.mul_(scale_factor)

                # === 7. Copy Back ===
                if is_reshaped:
                    if any(qname in group['name'] for qname in self.q_names):
                        p.data.copy_(rearrange(weight_view, 'h d n -> (h d) n', h=self.n_head))
                    elif any(kvname in group['name'] for kvname in self.kv_names):
                        p.data.copy_(rearrange(weight_view, 'h d n -> (h d) n', h=self.n_kv_head))

        return
