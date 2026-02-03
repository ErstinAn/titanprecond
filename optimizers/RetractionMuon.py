import torch
import math
from config import *
from optimizers.utils.matrix_decom import zeropower_via_newtonschulz5
from einops import rearrange


def power_iteration_warm_start(W, u_init, steps=1):
    """
    Power iteration with warm start for computing top singular value/vectors.
    Uses cached left singular vector u_init for faster convergence.

    Args:
        W: Weight matrix of shape (d_out, d_in) or (batch, d_out, d_in)
        u_init: Cached left singular vector
        steps: Number of power iteration steps

    Returns:
        u: Updated left singular vector
        v: Right singular vector
        sigma: Top singular value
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


class RetractionMuon(torch.optim.Optimizer):
    """
    RetractionMuon - Muon with Manifold Retraction

    Combines Muon's momentum-orthogonalized update with manifold retraction to
    constrain weights to lie on specific geometric manifolds.

    Algorithm:
    1. Momentum Update: M_t = beta * M_{t-1} + G_t
    2. Orthogonalize: O = msign(M_t) via Newton-Schulz
    3. Scale: update = 0.2 * sqrt(max(d_out, d_in)) * O / (1 - beta^t)
    4. Update: W = W - lr * update
    5. Retraction: Project W back to manifold based on constraint_type

    Constraint Types:
    - 'spectral': ||W||_2 = R (spectral norm constraint)
    - 'frobenius': ||W||_F = R (Frobenius norm constraint)
    - 'output_oblique': ||w_i||_2 = R for each row (output neuron constraint)
    - 'input_oblique': ||w_j||_2 = R for each column (input neuron constraint)

    where R = radius_scale * sqrt(d_out / d_in) for spectral,
          R = radius_scale * sqrt(d_out) for frobenius,
          R = radius_scale * sqrt(d_in) for output_oblique,
          R = radius_scale * sqrt(d_out) for input_oblique.

    Arguments:
        params: Iterable of parameters to optimize
        names: Parameter names for QK split logic
        cfg: Hydra config object containing optimizer settings
            - optimizer.learning_rate: Learning rate (default: 0.01)
            - optimizer.beta1: Momentum coefficient (default: 0.9)
            - optimizer.weight_decay: L2 regularization (default: 0.0)
            - optimizer.nesterov: Use Nesterov momentum (default: False)
            - optimizer.constraint_type: 'spectral', 'frobenius', 'output_oblique', or 'input_oblique'
            - optimizer.radius_scale: Scale factor c for target radius (default: 2.0)
            - optimizer.use_retraction: Whether to apply retraction (default: True)
            - optimizer.qk_split: Separate Q/K head treatment (default: False)
    """
    def __init__(self, params, names, cfg):
        defaults = dict(
            lr=cfg.optimizer.learning_rate,
            weight_decay=cfg.optimizer.weight_decay,
            momentum=cfg.optimizer.beta1,
            nesterov=getattr(cfg.optimizer, 'nesterov', False),
            constraint_type=getattr(cfg.optimizer, 'constraint_type', 'spectral'),
            radius_scale=getattr(cfg.optimizer, 'radius_scale', 2.0),
            use_retraction=getattr(cfg.optimizer, 'use_retraction', True)
        )
        optim_groups = []
        for name, param in zip(names, params):
            state = {
                'name': name,
                'params': param,
            }
            optim_groups.append(state)
        super().__init__(optim_groups, defaults)

        # QK split configuration (for GQA support)
        self.q_names = {"c_q"} if getattr(cfg.optimizer, 'qk_split', False) else {}
        self.kv_names = {"c_k", "c_v"} if getattr(cfg.optimizer, 'qk_split', False) else {}
        self.n_head = cfg.model.n_head
        self.n_kv_head = cfg.model.n_kv_head

        # Update logging configuration
        self.log_update = getattr(cfg.train, 'log_update', False)

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            name = group['name']
            lr = group['lr']
            momentum = group['momentum']
            nesterov = group['nesterov']
            c = group['radius_scale']
            use_retraction = group['use_retraction']
            ctype = group['constraint_type']

            for p in group['params']:
                if p.grad is None:
                    continue

                # === 1. Reshape Logic (GQA-aware) ===
                # NOTE: nn.Linear weight shape is (out_features, in_features)
                # For c_q: (n_head * head_dim, n_embd) -> split FIRST dim by n_head
                # For c_k/v: (n_kv_head * head_dim, n_embd) -> split FIRST dim by n_kv_head
                is_reshaped = False
                if any(qname in name for qname in self.q_names) and p.ndim >= 2:
                    grad = rearrange(p.grad, '(h d) n -> h d n', h=self.n_head)
                    weight_view = rearrange(p.data, '(h d) n -> h d n', h=self.n_head)
                    is_reshaped = True
                    reshape_heads = self.n_head
                elif any(kvname in name for kvname in self.kv_names) and p.ndim >= 2:
                    grad = rearrange(p.grad, '(h d) n -> h d n', h=self.n_kv_head)
                    weight_view = rearrange(p.data, '(h d) n -> h d n', h=self.n_kv_head)
                    is_reshaped = True
                    reshape_heads = self.n_kv_head
                else:
                    grad = p.grad
                    weight_view = p.data

                # === 2. Initialize State ===
                state = self.state[p]
                if len(state) == 0:
                    state['momentum_buffer'] = torch.zeros_like(grad)
                    state['step'] = 0
                    if self.log_update:
                        state['update'] = torch.zeros_like(p.grad)  # Use original 2D shape
                    # Initialize cached singular vector for spectral constraint
                    if ctype == 'spectral':
                        if weight_view.ndim == 3:
                            b, m, _ = weight_view.shape
                        else:
                            b, m = 1, weight_view.shape[0]
                        state['u'] = torch.randn(b, m, 1, device=p.device, dtype=p.dtype)
                        state['u'] = state['u'] / (state['u'].norm(dim=1, keepdim=True) + 1e-8)

                # === 3. Muon Momentum Update ===
                # buf = beta * buf + grad (standard momentum, not EMA)
                buf = state['momentum_buffer']
                buf.mul_(momentum).add_(grad)

                if nesterov:
                    update = grad.add(buf, alpha=momentum)
                else:
                    update = buf.clone()

                # === 4. Newton-Schulz Orthogonalization ===
                assert p.ndim >= 2, "RetractionMuon only works for parameters with ndim >= 2"
                if update.ndim == 4:
                    update = update.view(len(update), -1)

                update = zeropower_via_newtonschulz5(update, steps=5)

                # Reshape back to p.shape only for 4D case (Conv layers)
                if p.ndim == 4:
                    update = update.view(p.shape)
                # Note: For qk_split case, keep update in 3D until weight update

                # === 5. Scale Update (Muon scaling) ===
                state['step'] += 1
                # Bias correction
                update = update / (1 - momentum ** state['step'])
                # Muon scaling factor
                scale = 0.2 * math.sqrt(max(weight_view.size(-2), weight_view.size(-1)))
                update = scale * update

                if self.log_update:
                    if is_reshaped:
                        state['update'].copy_(rearrange(update, 'h d n -> (h d) n', h=reshape_heads))
                    else:
                        state['update'].copy_(update)

                # === 6. Apply Weight Decay ===
                if group['weight_decay'] > 0:
                    p.mul_(1 - lr * group['weight_decay'])

                # === 7. Apply Update ===
                weight_view.add_(update, alpha=-lr)

                # === 8. Manifold Retraction ===
                if use_retraction:
                    # Get dimensions for radius calculation
                    # Use weight_view dimensions (which may be 3D for qk_split)
                    d_out, d_in = weight_view.shape[-2], weight_view.shape[-1]

                    if ctype == 'spectral':
                        # Spectral ball: constrain ||W||_2 = R
                        R = c * math.sqrt(d_out / d_in)

                        # Power iteration with warm start
                        u_cached = state['u']
                        # Handle shape for power iteration
                        if weight_view.ndim == 2:
                            weight_for_pi = weight_view.unsqueeze(0)
                            if u_cached.ndim == 2:
                                u_cached = u_cached.unsqueeze(0)
                        else:
                            weight_for_pi = weight_view

                        u, v, sigma = power_iteration_warm_start(weight_for_pi, u_cached, steps=2)
                        state['u'] = u

                        # Safety check: skip retraction if sigma is near zero
                        sigma_scalar = sigma.abs().min().item() if sigma.numel() > 1 else sigma.abs().item()
                        if sigma_scalar < 1e-4:
                            pass  # Skip retraction but continue to write-back
                        else:
                            scale_factor = R / (sigma + 1e-8)
                            if weight_view.ndim == 2:
                                weight_view.mul_(scale_factor.item())
                            else:
                                weight_view.mul_(scale_factor.view(-1, 1, 1))

                    elif ctype == 'frobenius':
                        # Frobenius ball: constrain ||W||_F = R
                        R = c * math.sqrt(d_out)

                        if weight_view.ndim == 3:
                            current_norm = weight_view.norm(p='fro', dim=(-2, -1), keepdim=True)
                        else:
                            current_norm = weight_view.norm(p='fro')

                        # Safety check
                        norm_scalar = current_norm.abs().min().item() if current_norm.numel() > 1 else current_norm.abs().item()
                        if norm_scalar < 1e-4:
                            pass  # Skip retraction but continue to write-back
                        else:
                            scale_factor = R / (current_norm + 1e-8)
                            weight_view.mul_(scale_factor)

                    elif ctype == 'output_oblique':
                        # Output oblique manifold: constrain each row ||w_i||_2 = R
                        R = c * math.sqrt(d_in)

                        row_norms = weight_view.norm(p=2, dim=-1, keepdim=True)

                        # Safety check
                        min_norm = row_norms.abs().min().item()
                        if min_norm < 1e-4:
                            pass  # Skip retraction but continue to write-back
                        else:
                            scale_factor = R / (row_norms + 1e-8)
                            weight_view.mul_(scale_factor)

                    elif ctype == 'input_oblique':
                        # Input oblique manifold: constrain each column ||w_j||_2 = R
                        R = c * math.sqrt(d_out)

                        col_norms = weight_view.norm(p=2, dim=-2, keepdim=True)

                        # Safety check
                        min_norm = col_norms.abs().min().item()
                        if min_norm < 1e-4:
                            pass  # Skip retraction but continue to write-back
                        else:
                            scale_factor = R / (col_norms + 1e-8)
                            weight_view.mul_(scale_factor)

                    else:
                        raise ValueError(f"Invalid constraint_type: {ctype}. Expected 'spectral', 'frobenius', 'output_oblique', or 'input_oblique'.")

                # === 9. Write Back ===
                # einops.rearrange() may return a copy, not a view, so we must
                # explicitly copy the updated weight_view back to p.data
                if is_reshaped:
                    if any(qname in group['name'] for qname in self.q_names):
                        p.data.copy_(rearrange(weight_view, 'h d n -> (h d) n', h=self.n_head))
                    elif any(kvname in group['name'] for kvname in self.kv_names):
                        p.data.copy_(rearrange(weight_view, 'h d n -> (h d) n', h=self.n_kv_head))

        return
