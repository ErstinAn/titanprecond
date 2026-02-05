import torch
from config import *
import math

class RAdam(torch.optim.Optimizer):
    """
    RAdam - Adam with Retraction

    This implements the AdamW optimizer with weight retraction

    The key difference from standard Adam is that weight decay is applied
    directly to the parameters, not incorporated into the gradient:
    
    - AdamW: update with g, then θ = θ - lr * wd * θ
    - RAdam: update with g, then θ = θ - lr * wd * θ, followed by retraction to a constraint set (θ = clamp(θ, -R, R) for infinity norm constraint)

    Arguments:
        lr: Learning rate (default: 0.001)
        beta1: Exponential decay rate for the first moment estimates (default: 0.9)
        beta2: Exponential decay rate for the second moment estimates (default: 0.999)
        eps: Small constant for numerical stability (default: 1e-8)
        weight_decay: Decoupled weight decay coefficient (default: 0.01)
        R: Retraction radius for constraint (default: 1.0)
    """
    def __init__(self, params, names, cfg):
        defaults = dict(
            lr=cfg.optimizer.learning_rate,
            weight_decay=cfg.optimizer.weight_decay,
            beta1=cfg.optimizer.beta1,
            beta2=cfg.optimizer.beta2,
            eps=cfg.optimizer.eps
        )
        optim_groups = []
        for name, param in zip(names, params):
            state = {
                'name': name,
                'params': param,
            }
            optim_groups.append(state)
        self.ctype = cfg.optimizer.constraint_type
        self.radius_scale = cfg.optimizer.radius_scale
        super().__init__(optim_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            name = group['name']
            for p in group['params']:
                if p.grad is None:
                    continue
                fan_out, fan_in = p.shape[-2], p.shape[-1]
                if self.ctype == "inf":
                    if any(emb_name in name for emb_name in ["wte", "lm_head"]):
                        R = self.radius_scale
                    else:
                        R = self.radius_scale  / math.sqrt(fan_in) * min(1.0, math.sqrt(fan_out / fan_in))
                elif self.ctype == "kaiyue_frobenius":
                    R = self.radius_scale * (fan_out ** 0.5)
                elif self.ctype == "spectral_frobenius":
                    R = (self.radius_scale * fan_out) / (math.sqrt(fan_out) + math.sqrt(fan_in))
                else:
                    raise NotImplementedError(f"Unknown constraint type: {self.ctype}")
                grad = p.grad

                # Get state for this parameter
                state = self.state[p]
                if len(state) == 0:
                    state['m'] = torch.zeros_like(grad)  # First moment (mean)
                    state['v'] = torch.zeros_like(grad)  # Second moment (uncentered variance)
                    state['update'] = torch.zeros_like(grad)
                    state['step'] = 0

                state['step'] += 1

                m = state['m']
                v = state['v']
                beta1 = group['beta1']
                beta2 = group['beta2']
                eps = group['eps']
                lr = group['lr']
                step = state['step']

                # Update first moment: m_t = β1 * m_{t-1} + (1 - β1) * g_t
                m.mul_(beta1).add_(grad, alpha=1 - beta1)

                # Update second moment: v_t = β2 * v_{t-1} + (1 - β2) * g_t²
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # Bias correction
                bias_correction1 = 1 - beta1 ** step
                bias_correction2 = 1 - beta2 ** step

                # Compute bias-corrected estimates: m̂_t = m_t / (1 - β1^t), v̂_t = v_t / (1 - β2^t)
                m_hat = m / bias_correction1
                v_hat = v / bias_correction2

                # Compute update: m̂_t / (√v̂_t + ε)
                update = m_hat / (v_hat.sqrt() + eps)

                state['update'].copy_(update)

                # Apply decoupled weight decay: θ = θ - lr * wd * θ
                if group['weight_decay'] > 0:
                    p.mul_(1 - lr * group['weight_decay'])

                # Apply the update: θ = θ - lr * update
                p.add_(update, alpha=-lr)
                if self.ctype == "inf":
                    torch.clamp_(p, -R, R)
                else:
                    raise NotImplementedError(f"Retraction for constraint type {self.ctype} is not implemented yet.")

        return
