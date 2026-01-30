import torch
import math
from config import *
from optimizers.utils.matrix_decom import zeropower_via_newtonschulz5
import math
from einops import rearrange

class muon(torch.optim.Optimizer):
    """
    Muon - MomentUm Orthogonalized by Newton-schulz

    https://kellerjordan.github.io/posts/muon/

    Muon internally runs standard SGD-momentum, and then performs an orthogonalization post-
    processing step, in which each 2D parameter's update is replaced with the nearest orthogonal
    matrix. To efficiently orthogonalize each update, we use a Newton-Schulz iteration, which has
    the advantage that it can be stably run in bfloat16 on the GPU.

    Some warnings:
    - This optimizer should not be used for the embedding layer, the final fully connected layer,
    or any {0,1}-D parameters; those should all be optimized by a standard method (e.g., AdamW).
    - To use it with 4D convolutional filters, it works well to just flatten their last 3 dimensions.

    Arguments:
        lr: The learning rate used by the internal SGD.
        momentum: The momentum used by the internal SGD.
        nesterov: Whether to use Nesterov-style momentum in the internal SGD. (recommended)
        ns_steps: The number of Newton-Schulz iteration steps to use.
    """
    def __init__(self, params, names, cfg):
        defaults = dict(lr=cfg.optimizer.learning_rate, weight_decay=cfg.optimizer.weight_decay,
        momentum=cfg.optimizer.beta1, beta2=cfg.optimizer.beta2, damping=cfg.optimizer.damping, nesterov=cfg.optimizer.nesterov)
        optim_groups = []
        for name, param in zip(names, params):
            state = {
                'name': name,
                'params': param,
            }
            optim_groups.append(state)
        super().__init__(optim_groups, defaults)
        # QK split configuration (for GQA support)
        self.q_names = {"c_q"} if cfg.optimizer.qk_split else {}
        self.kv_names = {"c_k", "c_v"} if cfg.optimizer.qk_split else {}
        self.n_head = cfg.model.n_head
        self.n_kv_head = cfg.model.n_kv_head

    @torch.no_grad()
    def step(self, closure = None):
        for group in self.param_groups:
            name = group['name']
            for p in group['params']:
                if p.grad is None:
                    continue

                # === 1. Reshape Logic (GQA-aware) ===
                # NOTE: nn.Linear weight shape is (out_features, in_features)
                # For c_q: (n_head * head_dim, n_embd) -> we split FIRST dim by n_head
                # For c_k/v: (n_kv_head * head_dim, n_embd) -> we split FIRST dim by n_kv_head
                is_reshaped = False
                if any(qname in name for qname in self.q_names) and p.ndim >= 2:
                    grad = rearrange(p.grad, '(h d) n -> h d n', h=self.n_head)
                    is_reshaped = True
                    reshape_heads = self.n_head
                elif any(kvname in name for kvname in self.kv_names) and p.ndim >= 2:
                    grad = rearrange(p.grad, '(h d) n -> h d n', h=self.n_kv_head)
                    is_reshaped = True
                    reshape_heads = self.n_kv_head
                else:
                    grad = p.grad

                # Get state for this parameter
                state = self.state[p]
                if len(state) == 0:
                    state['momentum_buffer'] = torch.zeros_like(grad)
                    state['update'] = torch.zeros_like(grad)
                    state['step'] = 0
                    if p.ndim == 1:
                        state['v'] = torch.zeros_like(grad)

                # Apply momentum: buf = beta * buf + grad (simple momentum, not EMA)
                buf = state['momentum_buffer']
                buf.mul_(group['momentum']).add_(grad)

                if group['nesterov']:
                    update = grad.add(buf, alpha=group['momentum'])
                else:
                    update = buf.clone()

                # Apply orthogonalization only for parameters with ndim >= 2
                assert p.ndim >= 2, "This optimizer now only works for parameters with ndim >= 2"
                if update.ndim == 4:
                    update = update.view(len(update), -1)

                # Apply Newton-Schulz orthogonalization
                update = zeropower_via_newtonschulz5(update, steps = 5)

                state['update'].copy_(update)

                # Reshape back if needed
                if p.ndim == 4:
                    update = update.view(p.shape)
                elif is_reshaped:
                    if state['step'] == 0:
                        print(f'reshaping 3D qk update back to 2D for {name}')
                    update = rearrange(update, 'h d n -> (h d) n', h=reshape_heads)

                state['step'] += 1
                update = update / (1 - group['momentum'] ** state['step'])
                update = (0.2 * math.sqrt(max(p.size(-2), p.size(-1))) * update)

                # Apply weight decay
                if group['weight_decay'] > 0:
                    p.mul_(1 - group['lr'] * group['weight_decay'])

                # Apply the update
                p.add_(update, alpha=-group['lr'])

        return