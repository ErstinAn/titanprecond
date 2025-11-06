import torch
import math



class SCALE(torch.optim.Optimizer):
    """
     SCALE: Stochastic Column-normalized Last-layer Momentum Optimizer
    """

    def __init__(self, 
                params, 
                names, 
                cfg,
                is_embed = False,
                is_output = False
                ):


        defaults = dict(
            lr=cfg.optimizer.learning_rate,
            wd=cfg.optimizer.weight_decay,
            momentum=cfg.optimizer.beta1,
            retraction=cfg.optimizer.retraction,
            lam = cfg.optimizer.landing_lambda
        )
        optim_groups = []
        for name, param in zip(names, params):
            state = {
                'name': name,
                'params': param,
                'is_embed': is_embed,
                'is_output': is_output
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
            lr = group["lr"]
            wd = group["wd"]
            momentum = group["momentum"]
            is_embed = group["is_embed"]
            is_output = group["is_output"]
            lam = group["lam"]
            retraction = group["retraction"]
            assert is_embed or is_output, "SCALE optimizer should only be used for embedding or output layer"
            for p in group["params"]:
                # sanity check
                grad = p.grad
                weight = p.data
                if grad is None:
                    continue
                if grad.ndim > 2:
                    grad = grad.view(grad.size(0), -1)
                assert grad is not None
                # both embedding and output parameters are tall matrix by the definition in Pytorch
                if (is_embed or is_output):
                    grad = grad.t()
                    weight = p.data.t()
                    assert grad.size(0) < grad.size(1), "This optimizer only do the column normalization for parameters with shape (m,n) where m < n"
                
                # calc update
                state = self.state[p]
                if len(state) == 0:
                    state['momentum_buffer'] = torch.zeros_like(grad)
                    state['update'] = torch.zeros_like(p.grad.data)  # For monitor the update norm
                    state['step'] = 0
                
                buf = state['momentum_buffer']
                buf.lerp_(grad, 1 - momentum)
                state['step'] += 1
                col_norm = torch.norm(buf, dim=0, p=2, keepdim=True)
                assert col_norm.size(-1) == grad.size(1), "Mismatch in column dimensions"
                update = buf / col_norm.clamp_min_(1e-8)
                # Do the bias correction and spectral condition here
                if is_embed:
                    scale = math.sqrt(grad.size(0)) / (1 - momentum ** state['step'])
                elif is_output:
                    scale = 1 / (math.sqrt(grad.size(0)) * (1 - momentum ** state['step']))
                else:
                    scale = math.sqrt(grad.size(0)) / (math.sqrt(grad.size(1)) * (1 - momentum ** state['step']))
                if (is_embed or is_output):
                    update = update.t()
                state['update'].copy_(update)
                # apply weight decay
                if wd > 0:
                    p.data.mul_(1 - lr * wd)

                # apply update

                p.data.add_(update, alpha=-lr * scale)
                if is_output:
                    return
                # Begin the retraction step: row_norm or landing
                # Because weight of embedding layer is usually tall matrix, we do the row normalization for both embedding and output layer
                if is_embed:
                        p.data.div_(torch.norm(p.data, dim=1, p=2, keepdim=True).clamp_min_(1e-8))
                        p.data.mul_(math.sqrt(p.data.size(1)))
                elif is_output:
                    raise NotImplementedError("Output layer should not use msign retraction.")
                else:
                    p.data.div_(torch.norm(p.data, dim=0, p=2, keepdim=True).clamp_min_(1e-8))
                    raise NotImplementedError("Other layers should not use SCALE optimizer.")
                # if retraction == 'msign':
                #     if is_embed:
                #         p.data.div_(torch.norm(p.data, dim=1, p=2, keepdim=True).clamp_min_(1e-8))
                #         p.data.mul_(math.sqrt(p.data.size(1)))
                #     elif is_output:
                #         raise NotImplementedError("Output layer should not use msign retraction.")
                #     else:
                #         p.data.div_(torch.norm(p.data, dim=0, p=2, keepdim=True).clamp_min_(1e-8))
                #         raise NotImplementedError("Other layers should not use SCALE optimizer.")
                # elif retraction == 'mclip':
                #     if is_embed:
                #         scale = math.sqrt(p.data.size(1))
                #         p.data.mul_(torch.clamp(scale / (torch.norm(p.data, p=2, dim=1, keepdim=True) + 1e-6), max=1.0))
                #     elif is_output:
                #         raise NotImplementedError("Output layer should not use mclip retraction.")
                #     else:
                #         p.data.copy_(mclip(p.data, -1, 1))
                # elif retraction == 'landing':
                #     assert lam > 0, "Landing lambda should be positive for landing retraction."
                #     if is_embed:
                #         landing_update = (torch.sum(p.data * p.data, dim=1, keepdim=True) - p.data.size(1)) * p.data
                #         p.data.add_(landing_update, alpha=-lam * lr)
                #     elif is_output:
                #         raise NotImplementedError("Output layer should not use landing retraction.")
                # else:
                #     raise NotImplementedError(f"Retraction {self.retraction} not implemented.")

        return