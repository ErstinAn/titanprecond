import torch
import math
from torch.optim import AdamW
from optimizers.utils.matrix_decom import zeropower_via_newtonschulz5

class adamw_msign(torch.optim.Optimizer):
    """
    AdamW + MSign (Orthogonalized AdamW)
    """

    def __init__(self, params, names, cfg):
        # initialize inner (official) AdamW
        self.inner_optim = AdamW(
            params,
            lr=cfg.optimizer.learning_rate,
            betas=(cfg.optimizer.beta1, cfg.optimizer.beta2),
            weight_decay=cfg.optimizer.weight_decay,
            eps=cfg.optimizer.damping,
        )
        self.param_groups = self.inner_optim.param_groups
        self.names = names 

    @torch.no_grad()
    def step(self, closure=None):
        loss = self.inner_optim.step(closure)

        # Apply Newton–Schulz orthogonalization
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None or p.ndim < 2:
                    continue
                flat_p = p.view(p.size(0), -1) if p.ndim > 2 else p
                ortho_p = zeropower_via_newtonschulz5(flat_p, steps=5)
                if p.ndim > 2:
                    ortho_p = ortho_p.view_as(p)
                p.copy_(ortho_p)
        return loss

    def zero_grad(self, set_to_none=True):
        self.inner_optim.zero_grad(set_to_none=set_to_none)
