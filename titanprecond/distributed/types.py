from dataclasses import dataclass

import torch


@dataclass(frozen=True, eq=False)
class ParameterRecord:
    """Optimizer metadata for one complete parameter, before ownership assignment."""

    stable_id: str
    parameter: torch.Tensor
    group_index: int
    estimated_cost: float | None = None
    state_bytes: int | None = None


@dataclass(frozen=True, eq=False)
class StepItem:
    record: ParameterRecord
    parameter_view: torch.Tensor
    gradient_view: torch.Tensor
