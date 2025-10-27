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
        momentum=cfg.optimizer.beta1, beta2=cfg.optimizer.beta2, damping=cfg.optimizer.damping)


        optim_groups = []
        for name, param in zip(names, params):
            state = {
                'name': name,
                'params': param,
            }
            optim_groups.append(state)
        super().__init__(optim_groups, defaults)
        self.wqk_names = {"to_q", "to_k"} if cfg.optimizer.qk_layer else {}
        try:
            self.n_heads = cfg.model.heads
        except:
            self.n_heads = cfg.model.n_head

    @torch.no_grad()
    def step(self, closure = None):
        for group in self.param_groups:
            name = group['name']
            for p in group['params']:
                if p.grad is None:
                    continue
                if any(qkname in name for qkname in self.wqk_names) and p.ndim >= 2:
                    grad = rearrange(p.grad, 'n (h d) -> h n d', h = self.n_heads)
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
                
                # Apply momentum
                buf = state['momentum_buffer']
                buf.lerp_(grad, 1 - group['momentum'])
                
                # Skip the Nesterov momentum here to make the comparison fair
                # if group['nesterov']:
                #     update = grad.lerp(buf, group['momentum'])
                # else:
                #     update = buf.clone()
                
                # Apply orthogonalization only for parameters with ndim >= 2
                if p.ndim == 1:
                    # For 1D parameters, use the momentum update directly
                    # No orthogonalization, no special scaling
                    state['v'].lerp_(grad * grad, 1 - group['beta2'])
                    state['step'] += 1
                    scale = math.sqrt(1 - group['beta2'] ** state['step']) / (1 - group['momentum'] ** state['step'])
                    update = state['momentum_buffer'] / state['v'].add(group['damping']).sqrt()
                elif p.ndim >= 2:
                    # Reshape 4D convolutional filters
                    if buf.ndim == 4:
                        buf = buf.view(len(buf), -1)
                        
                    # Apply Newton-Schulz orthogonalization
                    # u, _, vh = torch.linalg.svd(buf, full_matrices = False)
                    # update = u @ vh
                    update = zeropower_via_newtonschulz5(buf, steps = 5)

                    state['update'].copy_(update)
                    # Reshape back if needed
                    if p.ndim == 4:
                        update = update.view(p.shape)
                    elif any(qkname in group['name'] for qkname in self.wqk_names):
                        update = rearrange(update, 'h n d -> n (h d)', h = self.n_heads)
                    state['step'] += 1
                    update = update / (1 - group['momentum'] ** state['step'])
                    update = (0.2 * math.sqrt(max(p.size(-2), p.size(-1))) * update)
                    # Apply the scaled update
                    # scale = (max(1, p.size(-2) / p.size(-1)) ** 0.5) / (1 - group['momentum'] ** state['step'])
                else:
                    raise ValueError('Missing Training Param')
                    
                
                # Apply weight decay
                if group['weight_decay'] > 0:
                    p.mul_(1 - group['lr'] * group['weight_decay'])
                
                # Apply the update
                p.add_(update, alpha=-group['lr'])

        return