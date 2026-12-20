from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
import torch.distributed as dist

from titanprecond.distributed.buffers import ParameterBuffer
from titanprecond.distributed.config import DistributorConfig
from titanprecond.distributed.distributor import (
    Distributor,
    _local_tensor_view,
    _MeshValidationContext,
)
from titanprecond.distributed.types import ParameterRecord, StepItem


class Zero1Distributor(Distributor):
    def __init__(
        self,
        records: Iterable[ParameterRecord],
        config: DistributorConfig,
        *,
        process_group: dist.ProcessGroup | None,
    ) -> None:
        if config.mode != "zero1":
            raise ValueError("Zero1Distributor requires mode='zero1'.")
        super().__init__(records, config, process_group=process_group)
        self._buffers = tuple(
            ParameterBuffer.create(
                self.records,
                self.owner_ranks,
                dtype=dtype,
                device=self._devices[0],
                world_size=self.world_size,
            )
            for dtype in sorted({p.parameter.dtype for p in self.records}, key=str)
        )
        if dist.get_backend(process_group) == "nccl":
            validation_device = (
                self._devices[0]
                if self._devices
                else torch.device("cuda", torch.cuda.current_device())
            )
        else:
            validation_device = torch.device("cpu")
        self._validation_buffer = torch.zeros(
            len(self.records) + 1, dtype=torch.int64, device=validation_device
        )

    @torch.no_grad()
    def prepare_step(self, *, validation_error: str | None = None) -> tuple[StepItem, ...]:
        if not self.config.validate_distributed_inputs:
            return super().prepare_step(validation_error=validation_error)
        error = validation_error
        items: tuple[StepItem, ...] = ()
        mask = [False] * len(self.records)
        try:
            if error is not None:
                raise ValueError(error)
            items, mask = self._step_items()
        except (ValueError, TypeError, RuntimeError) as exc:
            error = str(exc)
        self._validation_buffer.copy_(torch.tensor([error is not None, *mask], dtype=torch.int64))
        dist.all_reduce(self._validation_buffer, group=self.process_group)
        counts = self._validation_buffer.tolist()
        if counts[0]:
            errors: list[Any] = [None] * self.world_size
            dist.all_gather_object(errors, error, group=self.process_group)
            raise ValueError("Invalid step inputs: " + "; ".join(str(e) for e in errors if e))
        if any(count not in (0, self.world_size) for count in counts[1:]):
            raise ValueError("Gradient presence masks differ across the DP process group.")
        return items

    @torch.no_grad()
    def synchronize_parameters(self) -> None:
        # Pack every owned parameter, even when its gradient was absent. Buffers
        # never supply stale values when a parameter becomes active again.
        mesh_context = _MeshValidationContext(self.process_group)
        for buffer in self._buffers:
            for slot in buffer.slots:
                if slot.owner == self.rank:
                    local = _local_tensor_view(
                        slot.record.parameter,
                        process_group=self.process_group,
                        mesh_context=mesh_context,
                    )
                    buffer.send.narrow(0, slot.offset, slot.numel).copy_(local.reshape(-1))
            dist.all_gather_into_tensor(buffer.receive, buffer.send, group=self.process_group)
            for slot in buffer.slots:
                # The owner already holds the final native-dtype parameter value.
                if slot.owner == self.rank:
                    continue
                local = _local_tensor_view(
                    slot.record.parameter,
                    process_group=self.process_group,
                    mesh_context=mesh_context,
                )
                start = slot.owner * buffer.send.numel() + slot.offset
                local.copy_(buffer.receive.narrow(0, start, slot.numel).view(local.shape))

    @property
    def communication_buffer_bytes(self) -> int:
        """Parameter send/receive bytes; excludes the gradient-mask validation scratch."""
        return sum(
            (buffer.send.numel() + buffer.receive.numel()) * buffer.send.element_size()
            for buffer in self._buffers
        )
