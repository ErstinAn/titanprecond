from __future__ import annotations

import copy
import json
import math
from collections import defaultdict
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.optim.optimizer import Optimizer, ParamsT

from titanprecond.distributed import (
    DistributorConfig,
    ParameterRecord,
    create_distributor,
)
from titanprecond.distributed.checkpoint import (
    copy_state_,
    encode_state,
    state_strides,
    validate_state,
)
from titanprecond.optimizers.rotation.accumulators import (
    SecondOrderAccumulator,
    ShampooEmaAccumulator,
    validate_matrix,
)
from titanprecond.optimizers.rotation.basis_updates import (
    BasisExecutor,
    matrix_layout_supported,
    validate_basis_execution,
)
from titanprecond.optimizers.rotation.inner_optimizers import (
    AdamInnerOptimizer,
    InnerOptimizer,
    LionInnerOptimizer,
    SignSGDInnerOptimizer,
)
from titanprecond.optimizers.rotation.matrix_alg import qr_streaming_eigh_decomposition
from titanprecond.optimizers.rotation.rotations import (
    ARORotationProvider,
    RotationProvider,
    SOAPBATHRotationProvider,
    SOAPRotationProvider,
)
from titanprecond.optimizers.rotation.state import (
    LEFT_ROTATION,
    LEFT_STAT,
    RIGHT_ROTATION,
    RIGHT_STAT,
    STEP,
)

OptimizerState = MutableMapping[str, Any]


def _validate_rates(lr: float, weight_decay: float) -> None:
    for key, value in (("lr", lr), ("weight_decay", weight_decay)):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and non-negative, got {value}.")


class RotationOptimizer(Optimizer):
    """Double-side rotation updates with optional whole-parameter ZeRO-1.

    Gradients must already be synchronized over the explicitly supplied DP group.
    The default replicated distributor retains the original mathematical update.
    """

    def __init__(
        self,
        params: ParamsT,
        *,
        lr: float,
        weight_decay: float,
        accumulator: SecondOrderAccumulator,
        rotation_provider: RotationProvider,
        inner_optimizer: InnerOptimizer,
        distributor_config: DistributorConfig | None = None,
        process_group: ProcessGroup | None = None,
        parameter_names: Mapping[torch.Tensor, str] | None = None,
        basis_execution: str = "serial",
    ) -> None:
        distributor_config = distributor_config or DistributorConfig()
        # All ranks must leave setup together, even if only one received an
        # invalid shape. No accumulator or owner buffers exist at this point.
        error = None
        try:
            _validate_rates(lr, weight_decay)
            super().__init__(params, {"lr": lr, "weight_decay": weight_decay})
        except (TypeError, ValueError) as exc:
            if distributor_config.mode != "zero1" or process_group is None:
                raise
            error = str(exc)
        if distributor_config.mode == "zero1" and process_group is not None:
            errors = [None] * dist.get_world_size(process_group)
            dist.all_gather_object(errors, error, group=process_group)
            if any(errors):
                raise ValueError(f"Invalid rotation parameter groups by rank: {errors}")

        if (
            isinstance(rotation_provider, (SOAPBATHRotationProvider, ARORotationProvider))
            and isinstance(inner_optimizer, SignSGDInnerOptimizer)
            and inner_optimizer.beta1 == 0
        ):
            raise ValueError("soapbath and aro with signsgd require beta1 > 0 for momentum.")
        validate_basis_execution(basis_execution)

        self.accumulator = accumulator
        self.rotation_provider = rotation_provider
        self.inner_optimizer = inner_optimizer
        # Execution policy is deliberately excluded from checkpoint metadata.
        self.basis_execution = basis_execution
        self._basis_executor = BasisExecutor(basis_execution)
        records = []
        for group_index, group in enumerate(self.param_groups):
            # Preserve the native pre-schedule format for constant frequencies.
            if (
                distributor_config.mode == "replicated"
                and rotation_provider.frequency_schedule is not None
            ):
                group["frequency_schedule"] = rotation_provider.frequency_schedule
            names = []
            unique_params = []
            seen_parameters = set()
            supplied_names = group.get("param_names")
            if supplied_names is not None and len(supplied_names) != len(group["params"]):
                raise ValueError("param_names must match the number of parameters")
            for index, param in enumerate(group["params"]):
                if id(param) in seen_parameters:
                    continue
                seen_parameters.add(id(param))
                unique_params.append(param)
                if parameter_names is not None:
                    if param not in parameter_names:
                        raise ValueError("parameter_names must name every parameter")
                    name = parameter_names[param]
                    if supplied_names is not None and supplied_names[index] != name:
                        raise ValueError("Conflicting parameter_names and param_names")
                elif supplied_names is not None:
                    name = supplied_names[index]
                else:
                    name = f"parameter_{len(records)}"
                names.append(name)
                # Only ZeRO-1 needs an ownership cost. Keeping the replicated path
                # free of meta initialization preserves support for custom components
                # whose initialize() implementation does not accept meta tensors.
                state_bytes = None
                if distributor_config.mode == "zero1":
                    state_bytes = _tensor_bytes(self._state_template(param))
                records.append(
                    ParameterRecord(
                        stable_id=name,
                        parameter=param,
                        group_index=group_index,
                        estimated_cost=(
                            float(state_bytes) if state_bytes is not None else None
                        ),
                        state_bytes=state_bytes,
                    )
                )
            if (
                distributor_config.mode == "zero1"
                or supplied_names is not None
                or parameter_names is not None
            ):
                group["param_names"] = names
            group["params"] = unique_params
        self.distributor = create_distributor(
            records, distributor_config, process_group=process_group
        )
        # Register empty per-parameter dictionaries before PyTorch's checkpoint
        # helpers can run a synthetic step. Keep the large tensor buffers lazy.
        for record in self.distributor.owned_parameters:
            self.state[record.parameter] = {}
        self._parameter_group_layout = tuple(
            tuple(id(param) for param in group["params"]) for group in self.param_groups
        )
        self._parameter_names = [
            group.get("param_names", []).copy() for group in self.param_groups
        ]

    def _parameter_layout_error(self) -> str | None:
        current = tuple(
            tuple(id(param) for param in group["params"]) for group in self.param_groups
        )
        if current != self._parameter_group_layout:
            return "Optimizer parameter groups changed; construct a new optimizer for a new parameter layout"
        for group, names in zip(self.param_groups, self._parameter_names, strict=True):
            if group.get("param_names", []) != names:
                return "Optimizer canonical parameter names changed; construct a new optimizer"
        return None

    def _require_parameter_layout(self) -> None:
        error = self._parameter_layout_error()
        if error is not None:
            raise ValueError(error)

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        options = {**self.defaults, **param_group}
        _validate_rates(options["lr"], options["weight_decay"])
        if "initial_lr" in options:
            _validate_rates(options["initial_lr"], options["weight_decay"])
        params = param_group["params"]
        if isinstance(params, set):
            raise TypeError("RotationOptimizer requires an ordered parameter collection")
        params = [params] if isinstance(params, torch.Tensor) else list(params)
        for item in params:
            param = item[1] if isinstance(item, tuple) else item
            if isinstance(param, torch.Tensor):
                validate_matrix(param, "RotationOptimizer")
        if hasattr(self, "distributor"):
            raise RuntimeError(
                "Distributor parameter layout is fixed; construct a new optimizer to add parameters"
            )
        super().add_param_group({**param_group, "params": params})

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self.step_owned_parameters(
            self.distributor.prepare_step(validation_error=self._parameter_layout_error())
        )
        self.distributor.synchronize_parameters()
        return loss

    @torch.no_grad()
    def step_owned_parameters(self, batch: Sequence[Any]) -> None:
        """Execute the original algorithm on fresh views selected by the distributor."""
        self._basis_executor.begin_step(
            self.basis_execution,
            active_tensors=len(batch),
        )
        for item in batch:
            group = self.param_groups[item.record.group_index]
            lr = float(group["lr"])
            weight_decay = float(group["weight_decay"])
            param_local = item.parameter_view
            grad_local = item.gradient_view
            state = self.state[item.record.parameter]
            if len(state) == 0:
                self._initialize_param_state(param_local, state)

            state[STEP] += 1
            step = int(state[STEP])
            self.accumulator.update(grad_local, state, step=step)
            self._maybe_update_basis(item, state, step=step)
            rotated_grad = self.rotation_provider.rotate_grad(grad_local, state)
            rotated_update = self.inner_optimizer.update(rotated_grad, state, step=step)
            update = self.rotation_provider.rotate_update_back(rotated_update, state)
            apply_decoupled_update(param_local, update, lr=lr, weight_decay=weight_decay)

    def basis_execution_stats(self) -> dict[str, Any]:
        """Return execution telemetry without exposing mutable optimizer state."""
        return copy.deepcopy(self._basis_executor.stats)

    def _basis_fallback_reason(
        self,
        item: Any,
        state: OptimizerState,
    ) -> str | None:
        if (
            type(self.accumulator) is not ShampooEmaAccumulator
            or type(self.rotation_provider) is not SOAPRotationProvider
            or type(self.inner_optimizer)
            not in (AdamInnerOptimizer, LionInnerOptimizer, SignSGDInnerOptimizer)
        ):
            return "unsupported_components"
        if (
            self.rotation_provider.matrix_decomposition_fn
            is not qr_streaming_eigh_decomposition
        ):
            return "unsupported_solver"

        param = item.parameter_view
        grad = item.gradient_view
        if param.device.type != "cuda":
            return "non_cuda"
        if not param.is_contiguous() or not grad.is_contiguous():
            return "noncontiguous_parameter_or_gradient"
        if (
            self.rotation_provider.rotation_dtype != torch.float32
            or self.accumulator.stat_dtype != torch.float32
        ):
            return "unsupported_basis_dtype"

        for stat_key, rotation_key, dimension in (
            (LEFT_STAT, LEFT_ROTATION, param.shape[0]),
            (RIGHT_STAT, RIGHT_ROTATION, param.shape[1]),
        ):
            if dimension == 0:
                return "empty_matrix"
            stat = state[stat_key]
            rotation = state[rotation_key]
            for tensor in (stat, rotation):
                if tensor.device != param.device or tensor.dtype != torch.float32:
                    return "unsupported_basis_dtype_or_device"
                if tensor.shape != (dimension, dimension):
                    return "unsupported_basis_shape"
                if not matrix_layout_supported(tensor):
                    return "unsupported_basis_layout"
        return None

    def _maybe_update_basis(
        self,
        item: Any,
        state: OptimizerState,
        *,
        step: int,
    ) -> None:
        provider = self.rotation_provider

        # Preserve the original call path and operation order in serial mode.
        if self.basis_execution == "serial":
            if provider.maybe_update(state, item.gradient_view, step=step):
                self._basis_executor.record_refresh(parallel=False)
            return

        # Avoid eligibility inspection on steps that do not refresh the basis.
        if not provider.should_update_rotation(step):
            return

        fallback = self._basis_fallback_reason(item, state)
        if fallback is not None:
            if provider.maybe_update(state, item.gradient_view, step=step):
                self._basis_executor.record_refresh(
                    parallel=False,
                    fallback=fallback,
                )
            return

        updated = provider.maybe_update(
            state,
            item.gradient_view,
            step=step,
            basis_executor=self._basis_executor,
        )
        if not updated:
            raise RuntimeError("Eligible basis refresh was not executed.")

    def _state_template(self, param: torch.Tensor) -> dict[str, Any]:
        state: dict[str, Any] = {}
        self._initialize_param_state(
            torch.empty(tuple(param.shape), dtype=param.dtype, device="meta"), state
        )
        return state

    @torch.no_grad()
    def materialize_owned_state(self) -> None:
        """Allocate missing owner state without changing the optimization trajectory."""
        self._require_zero1_checkpointing()
        self._require_parameter_layout()
        for record in self.distributor.owned_parameters:
            state = self.state.get(record.parameter)
            if not state:
                state = {}
                self._initialize_param_state(local_matrix_view(record.parameter), state)
                self.state[record.parameter] = state
            else:
                validate_state(state, self._state_template(record.parameter))
                if state[STEP] < 0:
                    raise ValueError("Optimizer step must be non-negative")

    def checkpoint_algorithm(self, *, replicated_dcp: bool = False) -> list[dict[str, Any]]:
        algorithm = [
            _component_config(component)
            for component in (self.accumulator, self.rotation_provider, self.inner_optimizer)
        ]
        if replicated_dcp:
            # DCP must distinguish an absent legacy field from an explicit null.
            schedule = self.rotation_provider.frequency_schedule
            algorithm[1]["frequency_schedule"] = (
                None if schedule is None else [list(phase) for phase in schedule]
            )
        return algorithm

    def _checkpoint_metadata(self) -> str:
        metadata = {
            "schema_version": 1,
            "distributor": self.distributor.checkpoint_metadata(),
            "algorithm": self.checkpoint_algorithm(),
        }
        return json.dumps(metadata, sort_keys=True, separators=(",", ":"))

    def _initial_state(self, param: torch.Tensor) -> dict[str, Any]:
        """Create an independent step-zero template without touching live state."""
        state: dict[str, Any] = {}
        self._initialize_param_state(local_matrix_view(param), state)
        return state

    @torch.no_grad()
    def materialize_replicated_state(self, *, fresh: bool = False) -> dict[torch.Tensor, dict]:
        """Build a complete checkpoint view without inserting lazy slots into live state."""
        self._require_parameter_layout()
        if self.distributor.config.mode != "replicated":
            raise ValueError("Cannot materialize a replicated checkpoint from ZeRO-1")
        result = {}
        for record in self.distributor.records:
            param = record.parameter
            current = None if fresh else self.state.get(param)
            result[param] = current or self._initial_state(param)
        return result

    def distributed_state_dict(self) -> dict[str, Any]:
        """Expose owned buffers and privately fill lazy slots for a DCP request."""
        self._require_zero1_checkpointing()
        self._require_parameter_layout()
        buffers = {
            record.stable_id: self.state.get(record.parameter)
            or self._initial_state(record.parameter)
            for record in self.distributor.owned_parameters
        }
        return {
            "metadata": self._checkpoint_metadata(),
            "state": {name: encode_state(state) for name, state in buffers.items()},
            "state_layouts": {
                name: json.dumps(state_strides(state), sort_keys=True)
                for name, state in buffers.items()
            },
            "param_groups": self._named_param_groups(),
        }

    def _named_param_groups(self) -> list[dict[str, Any]]:
        self._require_parameter_layout()
        groups = []
        for index, group in enumerate(self.param_groups):
            saved = {
                key: copy.deepcopy(value)
                for key, value in group.items()
                if key not in ("params", "param_names")
            }
            saved["params"] = [
                record.stable_id
                for record in self.distributor.records
                if record.group_index == index
            ]
            groups.append(saved)
        return groups

    @torch.no_grad()
    def stage_distributed_state_dict(self, state_dict: Mapping[str, Any]) -> dict[str, Any]:
        """Prepare private owner buffers so a container can commit all optimizers together."""
        self._require_zero1_checkpointing()
        if not isinstance(state_dict, Mapping) or set(state_dict) != {
            "metadata",
            "param_groups",
            "state",
            "state_layouts",
        }:
            raise ValueError("Invalid distributed optimizer checkpoint keys")
        if state_dict.get("metadata") != self._checkpoint_metadata():
            raise ValueError(
                "Incompatible matrix optimizer checkpoint schema, layout, ownership or algorithm"
            )
        expected_groups = self._named_param_groups()
        loaded_groups = state_dict["param_groups"]
        self.validate_checkpoint_groups(loaded_groups, expected_groups)
        for source, target in zip(loaded_groups, expected_groups, strict=True):
            if set(source) != set(target):
                raise ValueError("Checkpoint matrix parameter group options do not match")
        owned = self.distributor.owned_parameters
        if not all(isinstance(state_dict[key], Mapping) for key in ("state", "state_layouts")):
            raise ValueError("Expected dictionaries for optimizer state and layouts")
        if set(state_dict["state"]) != {record.stable_id for record in owned}:
            raise ValueError(
                "Checkpoint owner state keys do not match this rank's owned parameters"
            )
        if set(state_dict["state_layouts"]) != set(state_dict["state"]):
            raise ValueError("Checkpoint state layout keys do not match owned parameters")
        layouts = {
            name: json.loads(layout) for name, layout in state_dict["state_layouts"].items()
        }
        staged = defaultdict(dict)
        for record in owned:
            loaded = state_dict["state"][record.stable_id]
            target = self._initial_state(record.parameter)
            validate_state(
                loaded,
                target,
                encoded=True,
                strides=layouts[record.stable_id],
                path=record.stable_id,
            )
            if loaded[STEP] < 0:
                raise ValueError("Optimizer step must be non-negative")
            staged[record.parameter] = copy_state_(
                loaded,
                target,
                encoded=True,
                strides=layouts[record.stable_id],
            )
        return {"state": staged, "param_groups": self._restored_groups(loaded_groups)}

    def load_distributed_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        self.__setstate__(self.stage_distributed_state_dict(state_dict))

    @staticmethod
    def validate_checkpoint_groups(
        loaded: Sequence[Mapping[str, Any]],
        expected: Sequence[Mapping[str, Any]],
    ) -> None:
        if not isinstance(loaded, Sequence) or len(loaded) != len(expected):
            raise ValueError("Checkpoint parameter group count does not match")
        for source, target in zip(loaded, expected):
            if not isinstance(source, Mapping) or source.get("params") != target["params"]:
                raise ValueError("Checkpoint parameter names/order do not match")
            if not {"lr", "weight_decay"}.issubset(source):
                raise ValueError("Checkpoint is missing required group hyperparameters")
            _validate_rates(source["lr"], source["weight_decay"])
            if "initial_lr" in source:
                _validate_rates(source["initial_lr"], source["weight_decay"])

    def _restored_groups(self, loaded: Sequence[Mapping[str, Any]]) -> list[dict]:
        return [
            {
                **copy.deepcopy(source),
                "params": group["params"],
                "param_names": list(source["params"]),
            }
            for group, source in zip(self.param_groups, loaded, strict=True)
        ]

    def _require_zero1_checkpointing(self) -> None:
        if self.distributor.config.mode != "zero1":
            raise RuntimeError(
                "Owner-aware distributed checkpoints are only used in zero1 mode."
            )

    def state_dict(self) -> dict[str, Any]:
        self._require_parameter_layout()
        result = super().state_dict()
        if self.distributor.config.mode != "zero1":
            # Direct get_optimizer_state_dict requires every trainable FQN
            # even when its first gradient has yet to arrive.
            for group, saved in zip(self.param_groups, result["param_groups"], strict=True):
                for param, key in zip(group["params"], saved["params"], strict=True):
                    if not result["state"].get(key):
                        result["state"][key] = self._initial_state(param)
            return result
        result["matrix_distributor"] = self._checkpoint_metadata()
        result["matrix_initialized_parameters"] = [
            record.stable_id
            for record in self.distributor.owned_parameters
            if self.state.get(record.parameter)
        ]
        return result

    def validate_checkpoint_schedule(self, schedule: Any) -> None:
        if schedule != self.rotation_provider.frequency_schedule:
            raise ValueError("Incompatible rotation optimizer checkpoint frequency_schedule")

    def _stage_replicated_load(self, state_dict: dict[str, Any]) -> dict[str, Any]:
        """Prepare a complete replacement. PyTorch's default cast loses FP32 state."""
        if set(state_dict) != {"state", "param_groups"}:
            raise ValueError(
                "Incompatible replicated optimizer schema (ZeRO-1 import is unsupported)"
            )
        groups = copy.deepcopy(state_dict["param_groups"])
        if not isinstance(groups, list) or len(groups) != len(self.param_groups):
            raise ValueError("Checkpoint parameter group count does not match")
        by_id = {}
        for saved, current in zip(groups, self.param_groups, strict=True):
            if not isinstance(saved, dict):
                raise ValueError("Invalid checkpoint parameter group")
            self.validate_checkpoint_schedule(saved.get("frequency_schedule"))
            params = current["params"]
            ids = saved.get("params")
            if not isinstance(ids, list) or len(ids) != len(params):
                raise ValueError("Checkpoint parameter group size does not match")
            if saved.get("param_names") != current.get("param_names"):
                raise ValueError("Checkpoint parameter names/order do not match")
            names = saved.get("param_names", ids)
            if not isinstance(names, list) or len(names) != len(ids):
                raise ValueError("Checkpoint parameter name count does not match")
            for key, param, name in zip(ids, params, names, strict=True):
                # Native state_dict uses integer IDs. PyTorch's distributed
                # get/set helpers pass the model's fully qualified names.
                if type(key) not in (int, str) or key == "" or key in by_id:
                    raise ValueError("Invalid or duplicate checkpoint parameter ID")
                by_id[key] = (param, name)
            saved["params"] = params
        self.validate_checkpoint_groups(groups, self.param_groups)
        source = state_dict["state"]
        if not isinstance(source, Mapping) or any(
            type(k) not in (int, str) or k not in by_id for k in source
        ):
            raise ValueError("Checkpoint contains unknown optimizer state")
        staged = defaultdict(dict, {param: {} for param, _ in by_id.values()})
        for key, value in source.items():
            param, name = by_id[key]
            if isinstance(value, Mapping) and not value:
                continue  # Native lazy state may have been accessed before step one.
            target = self._initial_state(param)
            validate_state(value, target, path=str(name))
            if value[STEP] < 0:
                raise ValueError("Optimizer step must be non-negative")
            staged[param] = copy_state_(value, target)
        return {"state": staged, "param_groups": groups}

    @torch.no_grad()
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load native optimizer checkpoints without PyTorch's parameter-dtype cast."""
        self._require_parameter_layout()
        state_dict = state_dict.copy()
        for hook in self._optimizer_load_state_dict_pre_hooks.values():
            replacement = hook(self, state_dict)
            if replacement is not None:
                state_dict = replacement
        if self.distributor.config.mode == "replicated":
            self.__setstate__(self._stage_replicated_load(state_dict))
        else:
            self._load_zero1_state_dict(state_dict)
        for hook in self._optimizer_load_state_dict_post_hooks.values():
            hook(self)

    def _load_zero1_state_dict(self, state_dict: dict[str, Any]) -> None:
        metadata = state_dict.get("matrix_distributor")
        if metadata is None:
            raise ValueError(
                "A ZeRO-1 checkpoint requires ownership metadata; legacy import is not supported"
            )
        elif metadata != self._checkpoint_metadata():
            raise ValueError("Incompatible matrix optimizer checkpoint metadata")
        loaded_groups = state_dict["param_groups"]
        expected_groups = self._named_param_groups()
        if len(loaded_groups) != len(expected_groups):
            raise ValueError("Checkpoint parameter group count does not match")
        records_by_param = {id(record.parameter): record for record in self.distributor.records}
        id_to_record = {}
        named_groups = []
        for saved, current, expected in zip(loaded_groups, self.param_groups, expected_groups):
            if len(saved["params"]) != len(current["params"]):
                raise ValueError("Checkpoint parameter group size does not match")
            for saved_id, param in zip(saved["params"], current["params"]):
                id_to_record[saved_id] = records_by_param[id(param)]
            if "param_names" in saved and saved["param_names"] != expected["params"]:
                raise ValueError("Checkpoint parameter names/order do not match")
            named = {key: value for key, value in saved.items() if key != "param_names"}
            named["params"] = expected["params"]
            named_groups.append(named)
        self.validate_checkpoint_groups(named_groups, expected_groups)
        owned_ids = {id(record.parameter) for record in self.distributor.owned_parameters}
        initialized = []
        for saved_id, state in state_dict["state"].items():
            if saved_id not in id_to_record:
                raise ValueError("Checkpoint contains an unknown parameter state ID")
            record = id_to_record[saved_id]
            if id(record.parameter) not in owned_ids:
                raise ValueError("Checkpoint contains state belonging to another owner")
            if state:
                initialized.append(record.stable_id)
                validate_state(
                    state, self._state_template(record.parameter), path=record.stable_id
                )
                if state[STEP] < 0:
                    raise ValueError("Optimizer step must be non-negative")
        if metadata is not None:
            saved_initialized = state_dict.get("matrix_initialized_parameters")
            if not isinstance(saved_initialized, list) or sorted(initialized) != sorted(
                saved_initialized
            ):
                raise ValueError(
                    "Checkpoint initialized parameter state is incomplete or inconsistent"
                )
        self.state.clear()
        for saved_id, source in state_dict["state"].items():
            if source:
                record = id_to_record[saved_id]
                target: dict[str, Any] = {}
                self._initialize_param_state(local_matrix_view(record.parameter), target)
                copy_state_(source, target)
                self.state[record.parameter] = target
        self.param_groups = self._restored_groups(named_groups)

    def _initialize_param_state(
        self,
        param: torch.Tensor,
        state: OptimizerState,
    ) -> None:
        state[STEP] = 0
        self.accumulator.initialize(param, state)
        self.rotation_provider.initialize(param, state)
        self.inner_optimizer.initialize(param, state)


def local_matrix_view(tensor: torch.Tensor) -> torch.Tensor:
    if isinstance(tensor, DTensor):
        mesh = tensor.device_mesh
        for axis, placement in enumerate(tensor.placements):
            # A Shard on a size-1 mesh axis is degenerate: to_local() still returns the
            # whole matrix. torchtitan's DDP setup (data_parallel_shard_degree=1) wraps
            # params with fully_shard over a ("dp_replicate", "fsdp") mesh regardless, so
            # placements are (Replicate(), Shard(0)) with fsdp of size 1. Rejecting those
            # would fail every multi-GPU run while rejecting nothing that is really split.
            if not isinstance(placement, Replicate) and not (
                isinstance(placement, Shard) and mesh.size(axis) == 1
            ):
                raise ValueError(
                    "RotationOptimizer requires an unsharded matrix on every "
                    f"rank, got placements {tensor.placements} on mesh axes "
                    f"{mesh.mesh_dim_names} of shape {tuple(mesh.shape)}."
                )
        local = tensor.to_local()
        if tuple(local.shape) != tuple(tensor.shape):
            raise ValueError("RotationOptimizer requires a complete local matrix")
        return local
    return tensor


def apply_decoupled_update(
    param: torch.Tensor,
    update: torch.Tensor,
    *,
    lr: float,
    weight_decay: float,
) -> None:
    if weight_decay != 0.0:
        param.mul_(1.0 - lr * weight_decay)
    param.add_(update.to(dtype=param.dtype), alpha=-lr)


def _tensor_bytes(value: Any) -> int:
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, Mapping):
        return sum(_tensor_bytes(item) for item in value.values())
    return 0


def _component_config(component: Any) -> dict[str, Any]:
    """Describe the actual algorithm fields, excluding duplicated configuration objects."""
    result = {"class": f"{type(component).__module__}.{type(component).__qualname__}"}
    for key, value in vars(component).items():
        if key == "config":
            continue
        if key == "frequency_schedule":
            # Omit the absent field to preserve pre-schedule checkpoint bytes.
            if value is not None:
                result[key] = value
            continue
        if callable(value):
            result[key] = f"{value.__module__}.{value.__qualname__}"
        elif isinstance(value, torch.dtype):
            result[key] = str(value)
        elif type(value) in (int, float, bool, str) or value is None:
            result[key] = value
        else:
            raise TypeError(
                f"Unsupported algorithm metadata field {key}: {type(value).__name__}"
            )
    return result
