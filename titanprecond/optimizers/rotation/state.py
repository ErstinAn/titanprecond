from __future__ import annotations

from typing import Final, TypeAlias, TypedDict

import torch

InnerOptimizerState: TypeAlias = dict[str, torch.Tensor]


class RotationParameterState(TypedDict, total=False):
    """Plain optimizer state dict for one matrix parameter.

    This is a schema for ``torch.optim.Optimizer.state[param]``. It must remain
    a plain dict at runtime so TorchTitan optimizer checkpoint helpers can
    flatten and reload tensor leaves without special dataclass handling.
    """

    step: int
    left_stat: torch.Tensor
    right_stat: torch.Tensor
    left_rotation: torch.Tensor
    right_rotation: torch.Tensor
    inner_state: InnerOptimizerState


STEP: Final[str] = "step"
LEFT_STAT: Final[str] = "left_stat"
RIGHT_STAT: Final[str] = "right_stat"
LEFT_ROTATION: Final[str] = "left_rotation"
RIGHT_ROTATION: Final[str] = "right_rotation"
INNER_STATE: Final[str] = "inner_state"
