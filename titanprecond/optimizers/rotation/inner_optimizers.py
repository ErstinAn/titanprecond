from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import MutableMapping
from typing import Any

import torch

from titanprecond.optimizers.rotation.state import (
    INNER_STATE,
    LEFT_ROTATION,
    RIGHT_ROTATION,
)

OptimizerState = MutableMapping[str, Any]

EXP_AVG = "exp_avg"
EXP_AVG_SQ = "exp_avg_sq"
EXP_AVG_UPDATE = "exp_avg_update"


class InnerOptimizer(ABC):
    """Computes a rotated-space update direction from a rotated gradient."""

    @abstractmethod
    def initialize(self, reference: torch.Tensor, state: OptimizerState) -> None:
        raise NotImplementedError

    @abstractmethod
    def update(
        self,
        rotated_grad: torch.Tensor,
        state: OptimizerState,
        *,
        step: int,
    ) -> torch.Tensor:
        raise NotImplementedError


class SignSGDInnerOptimizer(InnerOptimizer):
    def __init__(self, *, config: Any) -> None:
        # beta1 is the shared name for the first-moment coefficient across both inner
        # optimizers -- adam just additionally uses beta2/epsilon. Required rather than
        # defaulted, like adam's, so a config that omits it fails loudly instead of
        # silently degrading to memoryless sign-SGD (and, under SOAPBATH, to no exp_avg
        # buffer for the rotation to build on).
        self.beta1 = float(config.beta1)
        if not 0.0 <= self.beta1 < 1.0:
            raise ValueError(f"beta1 must be in [0, 1), got {self.beta1}.")
        # Defaulted, unlike beta1, because it picks between two well-defined update rules
        # rather than leaving a buffer unallocated; True matches torch.optim.Muon.
        self.nesterov = bool(getattr(config, "nesterov", True))
        self.state_dtype = _resolve_torch_dtype(getattr(config, "state_dtype", torch.float32))

    def initialize(self, reference: torch.Tensor, state: OptimizerState) -> None:
        inner_state: dict[str, torch.Tensor] = {}
        if self.beta1 > 0.0:
            inner_state[EXP_AVG] = torch.zeros_like(reference, dtype=self.state_dtype)
        state[INNER_STATE] = inner_state

    def update(
        self,
        rotated_grad: torch.Tensor,
        state: OptimizerState,
        *,
        step: int,
    ) -> torch.Tensor:
        if self.beta1 == 0.0:
            return 0.2 * torch.sign(rotated_grad)

        grad = rotated_grad.to(dtype=self.state_dtype)
        inner_state = state[INNER_STATE]
        exp_avg = inner_state[EXP_AVG]
        # Unnormalized heavy ball, m_k = beta1 * m_{k-1} + g_k -- Keller Jordan's Muon
        # convention, not torch.optim.Muon's normalized `buf.lerp_(grad, 1 - momentum)`.
        # By linearity this buffer is exactly 1 / (1 - beta1) times the normalized EMA, so
        # under sign() both branches below give the same direction as the normalized
        # spelling; only what the buffer holds changes. EXP_AVG keeps its name despite no
        # longer being an average, because it is a checkpoint key.
        exp_avg.mul_(self.beta1).add_(grad)
        if self.nesterov:
            # The look-ahead that pairs with THIS convention: g_k + beta1 * m_k, i.e.
            # Keller's `g.add(buf, alpha=momentum)`. It has to move together with the
            # recurrence above -- (1 - beta1) * g + beta1 * m belongs to the normalized
            # buffer, and crossing the two rescales the momentum's share of the direction
            # by 1 / (1 - beta1) (10x at beta1 = 0.9).
            update = grad.add(exp_avg, alpha=self.beta1)
        else:
            update = exp_avg
        return 0.2 * torch.sign(update)


class AdamInnerOptimizer(InnerOptimizer):
    def __init__(self, *, config: Any) -> None:
        betas = getattr(config, "betas", None)
        if betas is None:
            self.beta1 = float(config.beta1)
            self.beta2 = float(config.beta2)
        else:
            if len(betas) != 2:
                raise ValueError("betas must contain two coefficients.")
            self.beta1 = float(betas[0])
            self.beta2 = float(betas[1])

        if not 0.0 <= self.beta1 < 1.0:
            raise ValueError(f"beta1 must be in [0, 1), got {self.beta1}.")
        if not 0.0 <= self.beta2 < 1.0:
            raise ValueError(f"beta2 must be in [0, 1), got {self.beta2}.")

        self.epsilon = float(getattr(config, "epsilon", getattr(config, "eps", 1e-8)))
        if not math.isfinite(self.epsilon) or self.epsilon <= 0.0:
            raise ValueError(f"epsilon must be positive, got {self.epsilon}.")
        self.use_bias_correction = bool(getattr(config, "use_bias_correction", True))
        self.state_dtype = _resolve_torch_dtype(getattr(config, "state_dtype", torch.float32))

    def initialize(self, reference: torch.Tensor, state: OptimizerState) -> None:
        state[INNER_STATE] = {
            EXP_AVG: torch.zeros_like(reference, dtype=self.state_dtype),
            EXP_AVG_SQ: torch.zeros_like(reference, dtype=self.state_dtype),
        }

    def update(
        self,
        rotated_grad: torch.Tensor,
        state: OptimizerState,
        *,
        step: int,
    ) -> torch.Tensor:
        grad = rotated_grad.to(dtype=self.state_dtype)
        inner_state = state[INNER_STATE]
        exp_avg = inner_state[EXP_AVG]
        exp_avg_sq = inner_state[EXP_AVG_SQ]

        exp_avg.lerp_(grad, 1.0 - self.beta1)
        exp_avg_sq.mul_(self.beta2).addcmul_(grad, grad, value=1.0 - self.beta2)

        if self.use_bias_correction:
            exp_avg = exp_avg / (1.0 - self.beta1**step)
            exp_avg_sq = exp_avg_sq / (1.0 - self.beta2**step)

        return exp_avg / (exp_avg_sq.sqrt() + self.epsilon)


def _resolve_torch_dtype(dtype: torch.dtype | str) -> torch.dtype:
    value = getattr(torch, dtype.removeprefix("torch."), None) if isinstance(dtype, str) else dtype
    if value in (torch.float32, torch.bfloat16):
        return value
    raise ValueError(f"Inner state_dtype must be float32 or bfloat16, got {dtype}.")


class UpdateAvgSignSGDInnerOptimizer(InnerOptimizer):
    def __init__(self, *, config: Any) -> None:
        # beta1 is the shared name for the first-moment coefficient across both inner
        # optimizers -- adam just additionally uses beta2/epsilon. Required rather than
        # defaulted, like adam's, so a config that omits it fails loudly instead of
        # silently degrading to memoryless sign-SGD (and, under SOAPBATH, to no exp_avg
        # buffer for the rotation to build on).
        self.beta1 = float(config.beta1)
        if not 0.0 <= self.beta1 < 1.0:
            raise ValueError(f"beta1 must be in [0, 1), got {self.beta1}.")
        self.state_dtype = _resolve_torch_dtype(getattr(config, "state_dtype", torch.float32))

    def initialize(self, reference: torch.Tensor, state: OptimizerState) -> None:
        inner_state: dict[str, torch.Tensor] = {}
        if self.beta1 > 0.0:
            inner_state[EXP_AVG_UPDATE] = torch.zeros_like(reference, dtype=self.state_dtype)
        state[INNER_STATE] = inner_state

    def update(
        self,
        rotated_grad: torch.Tensor,
        state: OptimizerState,
        *,
        step: int,
    ) -> torch.Tensor:
        grad = rotated_grad.to(dtype=self.state_dtype)
        rotation_dtype = state[LEFT_ROTATION].dtype
        update = (
            state[LEFT_ROTATION]
            @ torch.sign(grad).to(dtype=rotation_dtype)
            @ state[RIGHT_ROTATION].mT
        )
        if self.beta1 == 0.0:
            return update
        inner_state = state[INNER_STATE]
        exp_avg_update = inner_state[EXP_AVG_UPDATE]
        exp_avg_update.mul_(self.beta1).add_(
            update.to(dtype=exp_avg_update.dtype),
            alpha=1.0 - self.beta1,
        )
        return exp_avg_update


class LionInnerOptimizer(InnerOptimizer):
    # Implementation of Lion (https://arxiv.org/abs/2302.06675) as an inner optimizer.
    def __init__(self, *, config: Any) -> None:
        # Keep the framework's beta1 name for the persistent EMA (paper beta2).
        # beta3 mixes the old momentum with the current gradient (paper beta1).
        self.beta1 = float(config.beta1)
        self.beta3 = float(config.beta3)
        if not 0.0 < self.beta1 < 1.0:
            raise ValueError(f"beta1 must be in (0, 1), got {self.beta1}.")
        if not 0.0 <= self.beta3 < 1.0:
            raise ValueError(f"beta3 must be in [0, 1), got {self.beta3}.")
        self.state_dtype = _resolve_torch_dtype(getattr(config, "state_dtype", torch.float32))

    def initialize(self, reference: torch.Tensor, state: OptimizerState) -> None:
        state[INNER_STATE] = {
            EXP_AVG: torch.zeros_like(reference, dtype=self.state_dtype),
        }

    def update(
        self,
        rotated_grad: torch.Tensor,
        state: OptimizerState,
        *,
        step: int,
    ) -> torch.Tensor:
        grad = rotated_grad.to(dtype=self.state_dtype)
        inner_state = state[INNER_STATE]
        exp_avg = inner_state[EXP_AVG]
        update = exp_avg.mul(self.beta3).add_(grad, alpha=1.0 - self.beta3)
        exp_avg.mul_(self.beta1).add_(grad, alpha=1.0 - self.beta1)
        # Match the project's SignSGD/AdamW step scale; outer weight decay uses raw lr.
        return 0.2 * torch.sign(update)
