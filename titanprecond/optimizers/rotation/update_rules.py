from __future__ import annotations

from typing import Protocol

import torch

from titanprecond.optimizers.rotation.state import RotationParameterState


class UpdateRule(Protocol):
    """Applies parameter-space updates after rotation is undone."""

    def apply(
        self,
        param: torch.Tensor,
        update: torch.Tensor,
        state: RotationParameterState,
        *,
        lr: float,
        weight_decay: float,
    ) -> None:
        """Update a parameter in place."""
        ...
