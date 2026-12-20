"""Sign updates with momentum and decoupled weight decay."""

from collections.abc import Callable

import torch
from torch.optim.optimizer import ParamsT

from titanprecond.distributed import local_tensor_view
from titanprecond.optimizers.normalized_sgd import _ValidatedMomentumOptimizer


class SignSGDWithMomentum(_ValidatedMomentumOptimizer):
    """Use the sign of the momentum or its Nesterov look-ahead for each update."""

    _required_options = ("lr", "weight_decay", "beta1", "update_scale")
    _bool_options = ("nesterov",)

    def __init__(
        self,
        params: ParamsT,
        *,
        lr: float,
        beta1: float,
        weight_decay: float = 0.0,
        update_scale: float = 0.2,
        nesterov: bool = True,
    ) -> None:
        defaults = {
            "lr": lr,
            "beta1": beta1,
            "weight_decay": weight_decay,
            "update_scale": update_scale,
            "nesterov": nesterov,
        }
        self.nesterov = nesterov
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1 = float(group["beta1"])
            weight_decay = float(group["weight_decay"])
            update_scale = float(group["update_scale"])
            nesterov = bool(group["nesterov"])
            for param in group["params"]:
                if param.grad is None:
                    continue

                param_local = local_tensor_view(param)
                grad_local = local_tensor_view(param.grad)
                state = self.state[param]
                if len(state) == 0:
                    state["momentum_buffer"] = torch.zeros_like(grad_local)

                momentum_buffer = state["momentum_buffer"]
                grad_state = grad_local.to(dtype=momentum_buffer.dtype)
                # Heavy-ball momentum and its matching Nesterov look-ahead.
                momentum_buffer.mul_(beta1).add_(grad_state)
                if nesterov:
                    update = grad_state.add(momentum_buffer, alpha=beta1)
                else:
                    update = momentum_buffer
                # Apply update_scale only to the sign step.
                if weight_decay != 0.0:
                    param_local.mul_(1.0 - lr * weight_decay)
                param_local.add_(
                    torch.sign(update).to(dtype=param_local.dtype),
                    alpha=-lr * update_scale,
                )

        return loss
