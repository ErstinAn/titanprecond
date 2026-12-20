"""Normalized gradient descent with momentum for the vector parameter group.

The vector-side counterpart of the manifold matrix optimizers: where those
orthogonalize the momentum (msign) and rescale, this normalizes it. Two regimes,
dispatched on parameter rank:

  ndim == 2 (embedding / lm_head): token-wise. Each row is one token's embedding
      and is normalized independently, so a rare token takes the same step as a
      frequent one.
  ndim == 1 (RMSNorm scales, biases): whole-tensor normalization.

Rank is a sufficient discriminator: ``classify_params`` sends only
tok_embeddings / lm_head / norm and the 1-D params inside layers to this group,
so the only 2-D tensors reaching here are the embeddings.

Update scale (at update_alignment=null). A manifold matrix step has
RMS(dW) = lr * c / sqrt(d_in) with c = radius_scale. A token-wise step of L2
length lr * c puts an embedding row at RMS = lr * c / sqrt(d_model), and the
embedding's fan-in IS d_model, so passing the matrix optimizer's radius_scale in
as ``update_scale`` puts both groups on one law. Two gaps are not fixable by a
scalar here: the spectral manifold on wide matrices (d_out < d_in) departs by
sqrt(d_out/d_in), and a 1-D tensor of length L moves at lr * c / sqrt(L), which
matches only at L == d_model.

Any positive scalar on the momentum cancels, since the same buffer feeds both the
numerator and the norm below it. So heavy-ball and EMA give identical directions
(EMA is used, to match macro/sso), and Adam-style bias correction is a no-op --
hence no step counter in the optimizer state.
"""

import math

import torch
from torch.distributed.tensor import DTensor, Shard


def _local_view(t: torch.Tensor) -> torch.Tensor:
    """Full local tensor of a param/grad.

    Row-wise norms stay correct under row (dim-0) sharding because a shard holds
    complete rows; last-dim sharding is rejected in ``_validate_placements``.
    """
    return t.to_local() if isinstance(t, DTensor) else t


class _ValidatedMomentumOptimizer(torch.optim.Optimizer):
    """Validate the effective options before PyTorch installs any vector group."""

    _required_options: tuple[str, ...]
    _bool_options: tuple[str, ...] = ()

    def __init__(self, params, defaults):
        self._validate_group(defaults)
        super().__init__(params, defaults)

    def _validate_group(self, options):
        if not isinstance(options, dict):
            raise ValueError("Expected a parameter group dictionary")
        for key in (*self._required_options, "initial_lr"):
            if key == "initial_lr" and key not in options:
                continue
            value = options.get(key)
            if type(value) not in (float, int) or not math.isfinite(value):
                raise ValueError(f"{key} must be finite, got {value}")
            if key in ("beta1", "momentum") and not 0 <= value < 1:
                raise ValueError(f"{key} must be in [0, 1), got {value}")
            if key in ("eps", "update_scale") and value <= 0:
                raise ValueError(f"{key} must be positive, got {value}")
            if value < 0:
                raise ValueError(f"{key} must be non-negative, got {value}")
        for key in self._bool_options:
            value = options.get(key)
            if type(value) is not bool:
                raise ValueError(f"{key} must be a bool, got {value!r}")

    def add_param_group(self, param_group):
        self._validate_group({**self.defaults, **param_group})
        super().add_param_group(param_group)

    def load_state_dict(self, state_dict):
        for group in state_dict["param_groups"]:
            self._validate_group(group)
        super().load_state_dict(state_dict)


class NormalizedSGD(_ValidatedMomentumOptimizer):
    """Normalized SGD with momentum, token-wise on 2-D params.

    Args:
        params: parameters to optimize (the vector group).
        lr: learning rate.
        momentum: EMA coefficient (beta) on the gradient.
        update_scale: multiplier on the step, so every normalized step has L2
            length ``lr * update_scale``. Pass the matrix optimizer's
            ``radius_scale`` to keep both groups on one update-RMS law (see the
            module docstring). ``1.0`` is plain NGD, and is also the correct
            value for ``method=muon``, which has no radius.
        weight_decay: decoupled weight decay, applied as ``(1 - lr * wd)``.
        eps: floor on the norm denominator. It only guards division by zero for
            an exactly-zero momentum buffer (reachable only before the first
            nonzero gradient); it does NOT damp a small-momentum row, which
            keeps taking a full-length step.
    """

    _required_options = ("lr", "weight_decay", "momentum", "update_scale", "eps")

    def __init__(
        self,
        params,
        *,
        lr: float,
        momentum: float = 0.9,
        update_scale: float = 1.0,
        weight_decay: float = 0.1,
        eps: float = 1e-8,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            update_scale=update_scale,
            weight_decay=weight_decay,
            eps=eps,
        )
        super().__init__(params, defaults)

    def add_param_group(self, param_group):
        params = param_group["params"]
        if isinstance(params, set):
            raise TypeError("NormalizedSGD requires an ordered parameter collection")
        params = [params] if isinstance(params, torch.Tensor) else list(params)
        self._validate_placements(params)
        super().add_param_group({**param_group, "params": params})

    @staticmethod
    def _validate_placements(params) -> None:
        """Reject a 2-D param sharded along its last dim.

        Token-wise normalization divides by ``buf.norm(dim=-1)``, which a rank
        can only form if it holds whole rows. Under last-dim sharding it would
        divide by a partial norm and scale the step wrong -- no error, just a
        quietly different optimizer. Replicate and dim-0 sharding both keep rows
        intact and are fine.
        """
        for item in params:
            p = item[1] if isinstance(item, tuple) else item
            if not isinstance(p, DTensor) or p.ndim < 2:
                continue
            for placement in p.placements:
                if isinstance(placement, Shard) and placement.dim % p.ndim == p.ndim - 1:
                    raise ValueError(
                        "NormalizedSGD normalizes 2-D params row-wise, so it "
                        "cannot run on one sharded along its last dim: shape "
                        f"{tuple(p.shape)}, placements {p.placements}. Shard "
                        "dim 0 or replicate instead."
                    )

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            update_scale = group["update_scale"]
            weight_decay = group["weight_decay"]
            eps = group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                # In-place ops on this view alias p.data's local storage, so the
                # writes below land on the parameter itself.
                p_local = _local_view(p.data)
                g = _local_view(p.grad)
                if len(state) == 0:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.lerp_(g, 1 - momentum)  # buf = momentum*buf + (1-momentum)*g
                if p_local.ndim >= 2:
                    denom = buf.norm(dim=-1, keepdim=True)  # per token
                else:
                    denom = buf.norm()
                direction = buf / denom.clamp_min(eps)
                if weight_decay > 0:
                    p_local.mul_(1 - lr * weight_decay)
                p_local.add_(direction, alpha=-lr * update_scale)
