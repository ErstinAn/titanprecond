import torch
import math

class SCALE(torch.optim.Optimizer):
    """
     SCALE: Stochastic Column-normalized Last-layer Momentum Optimizer
    """

    def __init__(self, 
                params,
                names, 
                lr=1e-4,
                wd=0.0,
                momentum=0.9):


        defaults = dict(
            lr=lr,
            wd=wd,
            momentum=momentum,
        )
        optim_groups = []
        for name, param in zip(names, params):
            state = {
                'name': name,
                'params': param,
            }
            optim_groups.append(state)
        super().__init__(optim_groups, defaults)

    def step(self, closure=None):
        """Perform a single optimization step.
        
        Args:
            closure (Callable, optional): A closure that reevaluates the model
                and returns the loss.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
                
                
        for group in self.param_groups:

            #############################
            #   Main+Secondary Params   #
            #############################
            name = group["name"]
            lr = group["lr"]
            wd = group["wd"]
            momentum = group["momentum"]

            for p in group["params"]:
                # sanity check
                grad = p.grad
                if grad is None:
                    continue
                if grad.ndim > 2:
                    grad = grad.view(grad.size(0), -1)
                assert grad is not None
                if p.grad.size(0) > p.grad.size(1):
                    grad = grad.t()
                
                assert grad.size(0) < grad.size(1), "This optimizer only do the column normalization for parameters with shape (m,n) where m < n"
                
                # calc update
                state = self.state[p]
                if len(state) == 0:
                    state['momentum_buffer'] = torch.zeros_like(grad)
                    state['update'] = torch.zeros_like(p.data)  # For monitor the update norm
                    state['step'] = 0
                
                buf = state['momentum_buffer']
                buf.lerp_(grad, 1 - momentum)
                state['step'] += 1
                col_norm = torch.norm(buf, dim=0, p=2, keepdim=True)
                assert col_norm.size(-1) == grad.size(1), "Mismatch in column dimensions"
                update = buf / col_norm.clamp_min_(1e-8)
                try:
                    state['update'].copy_(update)
                except:
                    state['update'].copy_(update.t())
                update.mul_(math.sqrt(grad.size(0)))
                update = update.t()
                # if self.alignment:
                # update.mul_((0.2 * math.sqrt(grad.size(0) * grad.size(1))) / (torch.linalg.matrix_norm(update, ord='fro').item()))
                bias_correction = 1 - momentum ** state['step']
                # apply weight decay
                if wd > 0:
                    p.data.mul_(1 - lr * wd)
                # RMS alignment
                # update.mul_((0.2 * math.sqrt(p.grad.size(0) * p.grad.size(1))) / (torch.linalg.matrix_norm(update, ord='fro').item()))

                # apply update

                p.data.add_(update, alpha=-lr / bias_correction)

                # re-normalize weight
                if p.data.size(0) > p.data.size(1):
                    weight_norm = torch.norm(p.data, dim = 1, p = 2, keepdim=True)
                else:
                    weight_norm = torch.norm(p.data, dim = 0, p = 2, keepdim=True)
                weight_norm = weight_norm.clamp_min_(1e-8)
                p.data.div_(weight_norm)

        return 