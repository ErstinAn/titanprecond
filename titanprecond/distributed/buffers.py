from dataclasses import dataclass

import torch

from titanprecond.distributed.types import ParameterRecord


@dataclass(frozen=True)
class BufferSlot:
    record: ParameterRecord
    owner: int
    offset: int
    numel: int


@dataclass
class ParameterBuffer:
    slots: tuple[BufferSlot, ...]
    send: torch.Tensor
    receive: torch.Tensor

    @classmethod
    def create(
        cls,
        records: tuple[ParameterRecord, ...],
        owners: tuple[int, ...],
        *,
        dtype: torch.dtype,
        device: torch.device,
        world_size: int,
    ) -> "ParameterBuffer":
        element_size = torch.empty((), dtype=dtype).element_size()
        alignment = 64 // element_size
        offsets = [0] * world_size
        slots = []
        for record, owner in zip(records, owners):
            if record.parameter.dtype != dtype:
                continue
            numel = record.parameter.numel()
            slots.append(BufferSlot(record, owner, offsets[owner], numel))
            offsets[owner] += ((numel + alignment - 1) // alignment) * alignment
        size = max(max(offsets), alignment)
        return cls(
            slots=tuple(slots),
            send=torch.zeros(size, dtype=dtype, device=device),
            receive=torch.empty(size * world_size, dtype=dtype, device=device),
        )
