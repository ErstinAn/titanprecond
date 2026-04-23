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


class RSSGD(torch.optim.Optimizer):
    def __init__(self, params, names, cfg):
        defaults = dict(
            lr=cfg.optimizer.learning_rate,
            weight_decay=cfg.optimizer.weight_decay,
            momentum=cfg.optimizer.beta1,
            constraint_type=getattr(cfg.optimizer, 'constraint_type', 'fro'),
            radius_scale=getattr(cfg.optimizer, 'radius_scale', 2.0),
            update_radius_ratio = getattr(cfg.optimizer, 'update_radius_ratio', 1.0)
        )

        # Read QK split config (needed for reshape when computing R)
        q_names = {"c_q"} if getattr(cfg.optimizer, 'qkv_split', False) else {}
        kv_names = {"c_k", "c_v"} if getattr(cfg.optimizer, 'qkv_split', False) else {}
        n_head = cfg.model.n_head
        n_kv_head = cfg.model.n_kv_head
        ctype = getattr(cfg.optimizer, 'constraint_type', 'fro')
        c = getattr(cfg.optimizer, 'radius_scale', 2.0)

        optim_groups = []
        # Compute the radius for each layer
        for name, param in zip(names, params):
            # QK reshape (same logic as step())
            if any(q in name for q in q_names) and param.ndim >= 2:
                weight_view = rearrange(param.data, '(h d) n -> h d n', h=n_head)
            elif any(kv in name for kv in kv_names) and param.ndim >= 2:
                weight_view = rearrange(param.data, '(h d) n -> h d n', h=n_kv_head)
            else:
                weight_view = param.data

            d_out, d_in = weight_view.shape[-2], weight_view.shape[-1]

            # Compute R based on constraint type
            if ctype == 'kaiyue_spec':
                R = power_iteration_random_init(weight_view, steps=20)
                if R.numel() == 1:
                    R = R.item()
            elif ctype == 'kaiyue_frob':
                if weight_view.ndim == 3:
                    R = weight_view.norm(p='fro', dim=(-2, -1), keepdim=True)  # (h,1,1) per head
                else:
                    R = weight_view.norm(p='fro').item()
            elif ctype == 'spec':
                R = c * math.sqrt(d_out / d_in)
            elif ctype == 'frob':
                # R = c * math.sqrt(d_out) * min(math.sqrt(d_out / d_in), 1.0)
                # R = c * math.sqrt(d_out)
                R = c * math.sqrt(d_out / d_in) 
            elif ctype == 'oobl':
                # R = c * min(math.sqrt(d_out / d_in), 1.0)
                R = c
            elif ctype == 'iobl':
                # R = c * math.sqrt(d_out / d_in) * min(math.sqrt(d_out / d_in), 1.0)
                R = c * math.sqrt(d_out / d_in)
            else:
                raise ValueError(f"Invalid constraint_type: {ctype}")

            optim_groups.append({'name': name, 'params': param, 'radius': R})

        super().__init__(optim_groups, defaults)

        # Store as instance attributes (used in step())
        self.q_names = q_names
        self.kv_names = kv_names
        self.n_head = n_head
        self.n_kv_head = n_kv_head

        # Update logging configuration
        self.log_update = getattr(cfg.train, 'log_update', False)

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr = group['lr']
            momentum = group['momentum']
            ctype = group['constraint_type']
            R = group['radius']
            update_ratio = group['update_radius_ratio']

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
                    if 'frob' in ctype:
                        state['similarity'] = torch.tensor(0.0)
                        state['angle_rotation'] = torch.tensor(0.0)
                    if 'spec' in ctype:
                        state['similarity_u'] = torch.tensor(0.0)
                        state['similarity_v'] = torch.tensor(0.0)
                        # state['angle_rotation_bound'] = torch.tensor(0.0)
                    if self.log_update:
                        state['update'] = torch.zeros_like(p.grad)
                    if 'spec' in ctype:
                        b, m, _ = (weight_view.shape if weight_view.ndim == 3 else (1, *weight_view.shape))
                        u_init = torch.randn(b, m, 1, device=p.device, dtype=p.dtype)
                        u_init = u_init / (u_init.norm(dim=1, keepdim=True) + 1e-8)
                        u, v, sigma = power_iteration_warm_start(weight_view, u_init, steps=5)
                        state['u'] = u
                        state['v'] = v
                        state['sigma'] = sigma

                buf = state['momentum_buffer']
                buf.lerp_(grad, 1 - momentum)
                
                # === 3. Project momentum to tangent space ===

                if 'spec' in ctype:
                    u = state['u']
                    # Compute v = W^T u / ||W^T u|| (reuse u from last retraction, no power iteration)
                    v = torch.matmul(weight_view.transpose(-2, -1), u)
                    v = v / (v.norm(dim=-2, keepdim=True) + 1e-8)
                    Theta = u @ v.transpose(-2, -1)

                    Mv = torch.matmul(buf, v)
                    alpha = torch.matmul(u.transpose(-2, -1), Mv)
                    projection_term = torch.matmul(alpha * u, v.transpose(-2, -1))

                elif 'frob' in ctype:
                    dim_reduce = (-2, -1) if weight_view.ndim == 3 else None
                    w_norm = weight_view.norm(p='fro', dim=dim_reduce, keepdim=True)
                    W_dir = weight_view / (w_norm ** 2 + 1e-8)
                    Theta = W_dir
                    if weight_view.ndim == 3:
                        alpha = (buf * W_dir).sum(dim=(-2, -1), keepdim=True)
                    else:
                        alpha = (buf * W_dir).sum()
                    projection_term = alpha * weight_view

                elif ctype == 'oobl':
                    row_norms = weight_view.norm(p=2, dim=-1, keepdim=True)
                    W_rows_normed = weight_view / (row_norms + 1e-8)
                    dots = (buf * W_rows_normed).sum(dim=-1, keepdim=True)
                    projection_term = dots * W_rows_normed

                elif ctype == 'iobl':
                    col_norms = weight_view.norm(p=2, dim=-2, keepdim=True)
                    W_cols_normed = weight_view / (col_norms + 1e-8)
                    dots = (buf * W_cols_normed).sum(dim=-2, keepdim=True)
                    projection_term = dots * W_cols_normed

                else:
                    raise ValueError(f"Invalid constraint_type: {ctype}. Expected 'spec', 'kaiyue_spec', 'frob', 'kaiyue_frob', 'oobl', or 'iobl'.")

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

                # Compute cosine similarity for monitoring (only for spec/frob which define Theta)
                if 'spec' in ctype or 'frob' in ctype:
                    if update_direction.ndim == 3:
                        # Per-head cosine similarity for 3D tensors
                        num = (Theta * update_direction).sum(dim=(-2, -1))
                        den = Theta.norm(dim=(-2, -1)) * update_direction.norm(dim=(-2, -1)) + 1e-8
                        state['similarity'] = num / den  # shape (h,)
                    else:
                        state['similarity'] = torch.sum(Theta * update_direction) / (Theta.norm() * update_direction.norm() + 1e-8)

                # === 5. Normalization of Update O ===
                if 'spec' in ctype:
                    sigma_update = power_iteration_random_init(update_direction, steps=10)
                    update_direction.div_(sigma_update + 1e-8)

                elif 'frob' in ctype:
                    dim_reduce = (-2, -1) if update_direction.ndim == 3 else None
                    norm_update = update_direction.norm(p='fro', dim=dim_reduce, keepdim=True)
                    update_direction.div_(norm_update + 1e-8)

                elif ctype == 'oobl':
                    row_norms_update = update_direction.norm(p=2, dim=-1, keepdim=True)
                    max_row_norm = row_norms_update.max(dim=-2, keepdim=True)[0]
                    update_direction.div_(max_row_norm + 1e-8)

                elif ctype == 'iobl':
                    col_norms_update = update_direction.norm(p=2, dim=-2, keepdim=True)
                    max_col_norm = col_norms_update.max(dim=-1, keepdim=True)[0]
                    update_direction.div_(max_col_norm + 1e-8)
                else:
                    raise ValueError(f"Invalid constraint_type: {ctype}. Expected 'spec', 'kaiyue_spec', 'frob', 'kaiyue_frob', 'oobl', or 'iobl'.")
                # === 5. Update ===
                state['step'] += 1
                old_weight = weight_view.clone()
                if group['weight_decay'] > 0:
                    weight_view.mul_(1 - lr * group['weight_decay'])

                # Store update direction for monitoring (including scale)
                if self.log_update:
                    if is_reshaped:
                        state['update'].copy_(rearrange(update_direction, 'h d n -> (h d) n', h=reshape_heads))
                    else:
                        state['update'].copy_(update_direction)
                if isinstance(R, (int, float)):
                    weight_view.add_(update_direction, alpha=-lr * update_ratio *R)
                else:
                    weight_view.add_(-lr * update_direction * update_ratio * R)

                # === 6. Retraction ===
                if 'spec' in ctype:
                    u_ret, v_ret, sigma_ret = power_iteration_warm_start(weight_view, state['u'], steps=5)
                    scale_factor = R / (sigma_ret + 1e-8)
                    weight_view.mul_(scale_factor)
                    state['similarity_u'] = 1 - (torch.sum(state['u'] * u_ret) / (state['u'].norm() * u_ret.norm())) ** 2
                    state['similarity_u'].sqrt_()
                    state['similarity_v'] = 1 - (torch.sum(state['v'] * v_ret) / (state['v'].norm() * v_ret.norm())) ** 2
                    state['similarity_v'].sqrt_()
                    # sigma_2 = power_iteration_random_init(weight_view - R * u_ret @ v_ret.transpose(-2, -1), steps=20)
                    # if R - sigma_2 > 1e-8:
                    #     state['angle_rotation_bound'] = (lr * update_ratio * R) / (R - sigma_2)
                    # else:
                    #     state['angle_rotation_bound'] = torch.tensor(0.0)
                    state['u'] = u_ret
                    state['v'] = v_ret
                    state['sigma'] = sigma_ret
                elif 'frob' in ctype:
                    dim_reduce = (-2, -1) if weight_view.ndim == 3 else None
                    current_val = weight_view.norm(p='fro', dim=dim_reduce, keepdim=True)
                    scale_factor = R / (current_val + 1e-8)
                    weight_view.mul_(scale_factor)
                elif ctype == 'oobl':
                    current_val = weight_view.norm(p=2, dim=-1, keepdim=True)
                    scale_factor = R / (current_val + 1e-8)
                    weight_view.mul_(scale_factor)
                elif ctype == 'iobl':
                    current_val = weight_view.norm(p=2, dim=-2, keepdim=True)
                    scale_factor = R / (current_val + 1e-8)
                    weight_view.mul_(scale_factor)

                
                # Compute angle of rotation in radians for monitoring
                if 'frob' in ctype:
                    if old_weight.ndim == 3:
                        # Per-head angle for 3D tensors
                        cos_angle = (old_weight * weight_view).sum(dim=(-2, -1)) / (old_weight.norm(dim=(-2, -1)) * weight_view.norm(dim=(-2, -1)))
                        state['angle_rotation'] = torch.acos(cos_angle.clamp(-1, 1))  # shape (h,)
                    else:
                        cos_angle = (old_weight * weight_view).sum() / (old_weight.norm() * weight_view.norm())
                        state['angle_rotation'] = torch.acos(cos_angle.clamp(-1, 1))
                del old_weight  # Free memory
                # === 7. Copy Back ===
                if is_reshaped:
                    if any(qname in group['name'] for qname in self.q_names):
                        p.data.copy_(rearrange(weight_view, 'h d n -> (h d) n', h=self.n_head))
                    elif any(kvname in group['name'] for kvname in self.kv_names):
                        p.data.copy_(rearrange(weight_view, 'h d n -> (h d) n', h=self.n_kv_head))

        return
