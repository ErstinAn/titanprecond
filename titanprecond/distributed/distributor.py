from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Replicate, Shard

from titanprecond.distributed.assignment import assign_owners
from titanprecond.distributed.config import DistributorConfig
from titanprecond.distributed.types import ParameterRecord, StepItem


def _mesh_signature(tensor: torch.Tensor) -> dict[str, Any] | None:
    if not isinstance(tensor, DTensor):
        return None
    mesh = tensor.device_mesh
    return {
        "ranks": mesh.mesh.flatten().tolist(),
        "shape": list(mesh.shape),
        "axis_names": list(mesh.mesh_dim_names) if mesh.mesh_dim_names else None,
    }


class _MeshValidationContext:
    """Reuse current mesh metadata within one method call, never tensor views."""

    def __init__(self, process_group: dist.ProcessGroup | None) -> None:
        self.process_group = process_group
        # Hold a mesh reference alongside its identity: neither DeviceMesh hashing
        # nor equality is needed, and identities cannot be reused within this call.
        self._signatures: dict[int, tuple[object, dict[str, Any]]] = {}
        self._validated_memberships: set[int] = set()
        self._group_ranks: list[int] | None = None

    def signature(self, tensor: torch.Tensor) -> dict[str, Any] | None:
        if not isinstance(tensor, DTensor):
            return None
        mesh = tensor.device_mesh
        key = id(mesh)
        if key not in self._signatures:
            signature = _mesh_signature(tensor)
            assert signature is not None
            self._signatures[key] = (mesh, signature)
        return self._signatures[key][1]

    def validate_membership(self, tensor: DTensor) -> None:
        if self.process_group is None:
            return
        key = id(tensor.device_mesh)
        if key in self._validated_memberships:
            return
        if self._group_ranks is None:
            self._group_ranks = sorted(dist.get_process_group_ranks(self.process_group))
        signature = self.signature(tensor)
        assert signature is not None
        if sorted(signature["ranks"]) != self._group_ranks:
            raise ValueError("DTensor mesh membership differs from the DP process group.")
        self._validated_memberships.add(key)


def local_tensor_view(
    tensor: torch.Tensor, *, process_group: dist.ProcessGroup | None = None
) -> torch.Tensor:
    """Return an alias of a dense, complete local tensor; never redistribute it.

    A size-one Shard axis is permitted because it still contains the whole
    tensor. Partial values and actual shards do not satisfy this contract.
    """
    return _local_tensor_view(tensor, process_group=process_group)


@torch.no_grad()
def _local_tensor_view(
    tensor: torch.Tensor,
    *,
    process_group: dist.ProcessGroup | None = None,
    mesh_context: _MeshValidationContext | None = None,
) -> torch.Tensor:
    if isinstance(tensor, DTensor):
        mesh = tensor.device_mesh
        for axis, placement in enumerate(tensor.placements):
            if isinstance(placement, Replicate):
                continue
            if isinstance(placement, Shard) and mesh.size(axis) == 1:
                continue
            raise ValueError(
                f"Expected a full replicated tensor, got {tensor.placements} "
                f"on mesh {tuple(mesh.shape)}."
            )
        if process_group is not None:
            if mesh_context is not None:
                mesh_context.validate_membership(tensor)
            else:
                ranks = dist.get_process_group_ranks(process_group)
                if sorted(mesh.mesh.flatten().tolist()) != sorted(ranks):
                    raise ValueError("DTensor mesh membership differs from the DP process group.")
        local = tensor.to_local()
        if tuple(local.shape) != tuple(tensor.shape):
            raise ValueError("The local tensor does not contain the complete global shape.")
    else:
        local = tensor.detach()
    if local.layout != torch.strided:
        raise ValueError("Only dense strided parameters and gradients are supported.")
    # This supports transposes and ordinary strided slices, while excluding
    # overlapping as_strided/expanded views whose in-place writes are ambiguous.
    span = 1
    for stride, size in sorted(zip(local.stride(), local.shape)):
        if size <= 1:
            continue
        if stride < span:
            raise ValueError("Overlapping or unsupported strided tensor layout.")
        span += (size - 1) * stride
    return local


def _parameter_layout(
    record: ParameterRecord,
    local: torch.Tensor,
    *,
    mesh_context: _MeshValidationContext | None = None,
) -> dict[str, Any]:
    return {
        "stable_id": record.stable_id,
        "group_index": record.group_index,
        "shape": list(local.shape),
        "stride": list(local.stride()),
        "dtype": str(local.dtype),
        "device_type": local.device.type,
        "mesh": (
            mesh_context.signature(record.parameter)
            if mesh_context is not None
            else _mesh_signature(record.parameter)
        ),
        "placements": (
            [str(p) for p in record.parameter.placements]
            if isinstance(record.parameter, DTensor)
            else None
        ),
        "estimated_cost": (
            float(record.estimated_cost) if record.estimated_cost is not None else None
        ),
        "state_bytes": record.state_bytes,
    }


class Distributor:
    """Replicated execution with the same owner/step interface as ZeRO-1.

    Records keep references to original parameters, but local tensor views and
    gradients are resolved afresh. Optimizer state and math are never stored here.
    """

    def __init__(
        self,
        records: Iterable[ParameterRecord],
        config: DistributorConfig,
        *,
        process_group: dist.ProcessGroup | None = None,
    ) -> None:
        if type(self) is Distributor and config.mode != "replicated":
            raise ValueError("Use create_distributor() to construct a zero1 Distributor.")
        self.config = config
        self.process_group = process_group
        self.rank = 0
        self.world_size = 1
        self.group_ranks: tuple[int, ...] = ()
        if config.mode == "zero1":
            if process_group is None or not dist.is_initialized():
                raise ValueError("zero1 requires an explicit initialized DP process group.")
            self.rank = dist.get_rank(process_group)
            self.world_size = dist.get_world_size(process_group)
            if self.rank < 0:
                raise ValueError("This rank is not a member of the supplied DP process group.")
            self.group_ranks = tuple(dist.get_process_group_ranks(process_group))

        error = None
        self.records: tuple[ParameterRecord, ...] = ()
        self._layouts: tuple[dict[str, Any], ...] = ()
        self._devices: tuple[torch.device, ...] = ()
        try:
            self._initialize_records(records)
            self.owner_ranks = assign_owners(self.records, self.world_size)
        except (ValueError, TypeError, RuntimeError) as exc:
            error = str(exc)
        if config.mode == "zero1":
            # Initialization is collective even when validation of one rank fails.
            # Setup validation is always enabled; the flag controls hot-path checks.
            payload = {"error": error, "layout": self._layouts}
            gathered: list[Any] = [None] * self.world_size
            dist.all_gather_object(gathered, payload, group=process_group)
            errors = [f"rank {rank}: {p['error']}" for rank, p in enumerate(gathered) if p["error"]]
            if errors:
                raise ValueError("Invalid distributor inputs: " + "; ".join(errors))
            if any(p["layout"] != gathered[0]["layout"] for p in gathered[1:]):
                raise ValueError("Parameter layouts differ across the DP process group.")
        elif error:
            raise ValueError(error)

        self.owned_parameters = tuple(
            record for record, owner in zip(self.records, self.owner_ranks) if owner == self.rank
        )
        self.layout_fingerprint = hashlib.sha256(
            json.dumps(self._layouts, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    def _initialize_records(self, records: Iterable[ParameterRecord]) -> None:
        unique: list[ParameterRecord] = []
        identities: dict[int, ParameterRecord] = {}
        names: set[str] = set()
        intervals: dict[tuple[torch.device, int], list[tuple[int, int]]] = {}
        layouts = []
        devices = []
        for record in records:
            if not isinstance(record, ParameterRecord):
                raise TypeError("records must contain ParameterRecord objects.")
            if not isinstance(record.stable_id, str) or not record.stable_id:
                raise ValueError("Every parameter requires a nonempty stable_id.")
            if not isinstance(record.group_index, int) or record.group_index < 0:
                raise ValueError("group_index must be a nonnegative integer.")
            if not isinstance(record.parameter, torch.Tensor):
                raise TypeError("ParameterRecord.parameter must be a Tensor.")
            prior = identities.get(id(record.parameter))
            if prior is not None:
                if prior.group_index != record.group_index:
                    raise ValueError("The same parameter appears in different optimizer groups.")
                continue
            if record.stable_id in names:
                raise ValueError(f"Duplicate stable_id: {record.stable_id!r}.")
            local = local_tensor_view(record.parameter, process_group=self.process_group)
            if local.device.type == "meta":
                raise ValueError("Materialize parameters before constructing a Distributor.")
            if local.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
                raise ValueError(f"Unsupported parameter dtype: {local.dtype}.")
            if local.numel():
                storage_key = (local.device, local.untyped_storage().data_ptr())
                start = local.storage_offset() * local.element_size()
                span = 1 + sum((n - 1) * s for n, s in zip(local.shape, local.stride()))
                end = start + span * local.element_size()
                prior_intervals = intervals.setdefault(storage_key, [])
                if any(
                    start < old_end and old_start < end for old_start, old_end in prior_intervals
                ):
                    raise ValueError(
                        "Distinct parameters with overlapping storage spans are unsupported."
                    )
                prior_intervals.append((start, end))
            identities[id(record.parameter)] = record
            names.add(record.stable_id)
            unique.append(record)
            layouts.append(_parameter_layout(record, local))
            devices.append(local.device)
        if len(set(devices)) > 1:
            raise ValueError("One Distributor supports one local device per rank.")
        if (
            self.config.mode == "zero1"
            and dist.get_backend(self.process_group) == "nccl"
            and any(device.type != "cuda" for device in devices)
        ):
            raise ValueError("NCCL parameter synchronization requires CUDA parameters.")
        self.records = tuple(unique)
        self._layouts = tuple(layouts)
        self._devices = tuple(devices)

    @torch.no_grad()
    def _step_items(self) -> tuple[tuple[StepItem, ...], list[bool]]:
        items = []
        mask = []
        mesh_context = _MeshValidationContext(self.process_group)
        for index, (record, owner) in enumerate(zip(self.records, self.owner_ranks)):
            parameter_view = _local_tensor_view(
                record.parameter, process_group=self.process_group, mesh_context=mesh_context
            )
            layout = _parameter_layout(record, parameter_view, mesh_context=mesh_context)
            if layout != self._layouts[index] or parameter_view.device != self._devices[index]:
                raise ValueError(
                    f"Parameter layout changed for {record.stable_id!r}; rebuild the Distributor."
                )
            gradient = record.parameter.grad
            mask.append(gradient is not None)
            if gradient is None:
                continue
            gradient_view = _local_tensor_view(
                gradient, process_group=self.process_group, mesh_context=mesh_context
            )
            if (
                gradient_view.shape != parameter_view.shape
                or gradient_view.device != parameter_view.device
            ):
                raise ValueError(
                    f"Parameter/gradient shape or device mismatch for {record.stable_id!r}."
                )
            if isinstance(record.parameter, DTensor) and isinstance(gradient, DTensor):
                if mesh_context.signature(record.parameter) != mesh_context.signature(gradient):
                    raise ValueError(
                        f"Parameter/gradient DTensor meshes differ for {record.stable_id!r}."
                    )
            if owner == self.rank:
                items.append(StepItem(record, parameter_view, gradient_view))
        return tuple(items), mask

    def prepare_step(self, *, validation_error: str | None = None) -> tuple[StepItem, ...]:
        if validation_error is not None:
            raise ValueError(validation_error)
        return self._step_items()[0]

    def synchronize_parameters(self) -> None:
        """Replicated mode already updated every local parameter and needs no communication."""

    def checkpoint_metadata(self) -> dict[str, Any]:
        """Rank-independent compatibility data; it contains no runtime tensor state."""
        return {
            "schema_version": 1,
            "mode": self.config.mode,
            "group_ranks": list(self.group_ranks),
            "owner_ranks": list(self.owner_ranks),
            "layout_fingerprint": self.layout_fingerprint,
            "parameters": json.loads(json.dumps(self._layouts)),
        }

    @property
    def communication_buffer_bytes(self) -> int:
        return 0


def create_distributor(
    records: Iterable[ParameterRecord],
    config: DistributorConfig,
    *,
    process_group: dist.ProcessGroup | None = None,
) -> Distributor:
    if config.mode == "zero1":
        from titanprecond.distributed.zero1_distributor import Zero1Distributor

        return Zero1Distributor(records, config, process_group=process_group)
    return Distributor(records, config, process_group=process_group)
