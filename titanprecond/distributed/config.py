from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class DistributorConfig:
    mode: Literal["replicated", "zero1"] = "replicated"
    validate_distributed_inputs: bool = True

    def __post_init__(self) -> None:
        if self.mode not in ("replicated", "zero1"):
            raise ValueError(f"Unsupported distributor mode: {self.mode!r}.")
        if not isinstance(self.validate_distributed_inputs, bool):
            raise ValueError("validate_distributed_inputs must be a bool.")
