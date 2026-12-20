"""Checkpoint compatibility for rotation optimizers."""

import copy
import json
import math
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.stateful import Stateful
from torch.distributed.tensor import DTensor
from torch.optim import Optimizer
from torchtitan.components.checkpoint import MODEL, OPTIMIZER, CheckpointManager

from titanprecond.distributed.checkpoint import (
    copy_state_,
    state_strides,
    validate_state,
)
from titanprecond.optimizers import (
    NormalizedSGD,
    RotationOptimizer,
    SignSGDWithMomentum,
)


class RotationLoadPlanner(dcp.DefaultLoadPlanner):
    """Validate the original storage metadata before DCP can cast any tensors."""

    def set_up_planner(
        self,
        state_dict: dict[str, Any],
        metadata: dcp.Metadata | None = None,
        is_coordinator: bool = False,
    ) -> None:
        super().set_up_planner(state_dict, metadata, is_coordinator)
        if metadata is None:
            if OPTIMIZER in state_dict:
                raise ValueError("Missing optimizer checkpoint metadata")
            return

        # DCP otherwise ignores extra entries. Require the same metadata and
        # scheduler fields even if the file lacks all optimizer metadata.
        def schema_keys(keys):
            return {
                key
                for key in keys
                if key.startswith(f"{OPTIMIZER}.")
                and key.endswith((".metadata", ".initial_lr"))
            }

        if schema_keys(self.state_dict) != schema_keys(metadata.state_dict_metadata):
            raise ValueError("Incomplete or incompatible optimizer checkpoint metadata")
        # The default planner has now flattened both the owner dictionaries
        # and the vector keys. Only request owner tensors assigned to this rank.
        for key, value in self.state_dict.items():
            if not key.startswith(f"{OPTIMIZER}."):
                continue
            entry = metadata.state_dict_metadata.get(key)
            if isinstance(value, torch.Tensor):
                if not isinstance(entry, dcp.TensorStorageMetadata):
                    raise ValueError(f"Missing optimizer tensor metadata for {key}")
                if entry.properties.dtype != value.dtype or entry.size != value.size():
                    raise ValueError(f"Incompatible optimizer checkpoint shape/dtype for {key}")
            elif isinstance(entry, dcp.TensorStorageMetadata):
                raise ValueError(f"Unexpected optimizer tensor for {key}")


class RotationCheckpointManager(CheckpointManager):
    @dataclass(kw_only=True, slots=True)
    class Config(CheckpointManager.Config):
        pass

    @torch.no_grad()
    def dcp_load(
        self,
        state_dict: dict[str, Any],
        checkpoint_id: str,
        from_hf: bool,
        from_quantized: bool,
    ) -> None:
        optim = state_dict.get(OPTIMIZER)
        if from_hf or optim is None:
            return super().dcp_load(state_dict, checkpoint_id, from_hf, from_quantized)
        # DCP normally writes directly into model tensors and restores the scheduler
        # before the optimizer. Defer both until optimizer validation succeeds.
        targets = {OPTIMIZER: optim}
        for key, value in state_dict.items():
            if key == OPTIMIZER:
                continue
            if isinstance(value, torch.Tensor):
                targets[key] = torch.empty_like(value)
            else:
                data = value.state_dict() if isinstance(value, Stateful) else value
                targets[key] = _checkpoint_snapshot(data)
        dcp.load(targets, checkpoint_id=checkpoint_id, planner=RotationLoadPlanner())
        model_keys = self.states[MODEL].state_dict().keys() if MODEL in self.states else ()
        for key, value in state_dict.items():
            if key == OPTIMIZER or key in model_keys:
                continue
            if isinstance(value, Stateful):
                value.load_state_dict(targets[key])
            elif isinstance(value, torch.Tensor):
                value.copy_(targets[key])
            else:
                state_dict[key] = targets[key]
        if MODEL in self.states:
            self.states[MODEL].load_state_dict(targets)

    def _save_last_step(self, curr_step: int) -> None:
        # Upstream save() returns immediately after the final synchronous save,
        # bypassing the normal purge. Apply retention only after it succeeds.
        super()._save_last_step(curr_step)
        self._purge_stale_checkpoints()

    def __init__(self, config: Config, *, optimizers: Any, **kwargs: Any) -> None:
        if (
            getattr(optimizers, "distributor_mode", "replicated") == "zero1"
            and config.async_mode != "disabled"
        ):
            raise ValueError(
                "Rotation zero1 supports synchronous checkpointing only; async "
                "staging has not been validated."
            )
        super().__init__(config, optimizers=optimizers, **kwargs)


def _local_tensor_view(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


@torch.no_grad()
def _materialize_vector_state(optimizer: Optimizer, states: dict | None = None) -> None:
    """Prepare vector state without a dummy step or changes to existing gradients."""
    if states is None:
        states = optimizer.state
    for group in optimizer.param_groups:
        for param in group["params"]:
            current = states.get(param)
            if isinstance(optimizer, torch.optim.AdamW):
                expected = {"step", "exp_avg", "exp_avg_sq"}
                if group.get("amsgrad"):
                    expected.add("max_exp_avg_sq")
                if current:
                    if set(current) != expected:
                        raise ValueError(
                            "Incomplete AdamW vector state cannot be materialized safely."
                        )
                    continue
                state = {
                    "step": torch.zeros(
                        (),
                        dtype=torch.float32,
                        device=(
                            param.device
                            if group.get("capturable") or group.get("fused")
                            else "cpu"
                        ),
                    ),
                    "exp_avg": torch.zeros_like(param, memory_format=torch.preserve_format),
                    "exp_avg_sq": torch.zeros_like(param, memory_format=torch.preserve_format),
                }
                if group.get("amsgrad"):
                    state["max_exp_avg_sq"] = torch.zeros_like(
                        param, memory_format=torch.preserve_format
                    )
            elif isinstance(optimizer, (SignSGDWithMomentum, NormalizedSGD)):
                if current:
                    if set(current) != {"momentum_buffer"}:
                        raise ValueError(
                            "Incomplete momentum state cannot be materialized safely."
                        )
                    continue
                state = {"momentum_buffer": torch.zeros_like(_local_tensor_view(param))}
            else:
                raise TypeError(
                    f"Explicit state materialization is unsupported for {type(optimizer).__name__}."
                )
            states[param] = state


def _checkpoint_snapshot(value: Any) -> Any:
    """DCP must validate metadata before copying its load targets into live state.

    This checkpoint-only snapshot costs one additional copy of each local state
    tensor. It also keeps a failed incompatible load from modifying live buffers.
    """
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, dict):
        return {key: _checkpoint_snapshot(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_checkpoint_snapshot(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_checkpoint_snapshot(item) for item in value)
    return value


def _replicated_buffers(optim: Optimizer, *, fresh: bool) -> dict:
    """Fill lazy slots in a private mapping, including parameters with no gradient."""
    if isinstance(optim, RotationOptimizer):
        return optim.materialize_replicated_state(fresh=fresh)
    states = {} if fresh else dict(optim.state)
    _materialize_vector_state(optim, states)
    return states


def _map_state(tree: dict, prefix: str, leaf: Callable) -> dict:
    """Map TorchTitan flat names to leaves, retaining empty subtrees."""
    result = {}
    for key, value in tree.items():
        path = f"{prefix}.{key}"
        result[key] = (
            _map_state(value, path, leaf) if isinstance(value, dict) else leaf(path, value)
        )
    return result


def _metadata_key(optim: Optimizer) -> str:
    kind = "rotation" if isinstance(optim, RotationOptimizer) else "vector"
    return f"{kind}_optimizer.{optim.param_groups[0]['param_names'][0]}.metadata"


def _replicated_metadata(optim: Optimizer, states: dict) -> dict:
    metadata = {
        "schema_version": 1,
        "mode": "replicated",
        "algorithm": type(optim).__name__,
        "state_strides": state_strides(states),
    }
    if isinstance(optim, RotationOptimizer):
        metadata["algorithm"] = optim.checkpoint_algorithm(replicated_dcp=True)
        metadata["initialized_parameters"] = [
            name for name, state in states.items() if state["step"] > 0
        ]
    return metadata


def _replicated_snapshot(optim: Optimizer, *, include_metadata: bool = True) -> dict[str, Any]:
    buffers = _replicated_buffers(optim, fresh=False)
    flat = {}
    states = {}
    for group in optim.param_groups:
        fields = {k: v for k, v in group.items() if k not in ("params", "param_names")}
        if isinstance(optim, RotationOptimizer):
            # Both destinations must request the same DCP keys, including nulls.
            fields["frequency_schedule"] = optim.rotation_provider.frequency_schedule
        for name, param in zip(group["param_names"], group["params"], strict=True):
            states[name] = buffers[param]
            _map_state(buffers[param], f"state.{name}", flat.__setitem__)
            for key, value in fields.items():
                flat[f"param_groups.{name}.{key}"] = value
    if include_metadata:
        flat[_metadata_key(optim)] = json.dumps(
            _replicated_metadata(optim, states), sort_keys=True
        )
    return _checkpoint_snapshot(flat)


def _validate_vector_group(fields: dict, group: dict) -> None:
    for key in ("lr", "weight_decay", "initial_lr", "eps", "update_scale", "beta1"):
        if key not in fields:
            continue
        value = fields[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid vector checkpoint {key}")
        if (key in ("eps", "update_scale") and value == 0) or (key == "beta1" and value >= 1):
            raise ValueError(f"Invalid vector checkpoint {key}")
    if "betas" in fields:
        betas = fields["betas"]
        if (
            not isinstance(betas, (list, tuple))
            or len(betas) != 2
            or not all(type(b) in (int, float) and 0 <= b < 1 for b in betas)
        ):
            raise ValueError("Invalid vector checkpoint betas")
    for key, value in fields.items():
        if (group[key] is None or isinstance(group[key], bool)) and value is not group[key]:
            raise ValueError(f"Incompatible vector checkpoint {key}")


def _stage_replicated_optimizer(
    optim: Optimizer, flat: dict[str, Any], *, zero1_vector: bool = False
) -> dict:
    """Consume and validate this optimizer's FQNs without touching any live storage."""
    matrix = isinstance(optim, RotationOptimizer)
    metadata = None
    key = _metadata_key(optim)
    if matrix or not zero1_vector:
        if key not in flat:
            raise ValueError(f"Missing replicated checkpoint metadata for {key}")
        metadata = json.loads(flat.pop(key))
        if not isinstance(metadata, dict) or not isinstance(
            metadata.get("state_strides"), dict
        ):
            raise ValueError("Missing replicated checkpoint metadata or layouts")

    buffers = _replicated_buffers(optim, fresh=True)
    groups = []
    states = {}
    for group in optim.param_groups:
        keys = group.keys() - {"params", "param_names", "frequency_schedule"}
        saved = None
        for name, param in zip(group["param_names"], group["params"], strict=True):
            prefix = f"param_groups.{name}."
            fields = {k: flat.pop(prefix + k) for k in keys}
            if matrix:
                schedule = flat.pop(prefix + "frequency_schedule")
                optim.validate_checkpoint_schedule(schedule)
                if schedule is not None:
                    fields["frequency_schedule"] = schedule
            else:
                _validate_vector_group(fields, group)
            if saved is not None and saved != fields:
                raise ValueError("Inconsistent checkpoint parameter group values")
            saved = fields
            target = buffers[param]
            source = _map_state(target, f"state.{name}", lambda path, _: flat.pop(path))
            strides = None if metadata is None else metadata["state_strides"][name]
            if matrix:
                validate_state(source, target, strides=strides, path=name)
                if source["step"] < 0:
                    raise ValueError("Optimizer step must be non-negative")
                copy_state_(source, target, strides=strides)
            else:
                # AdamW may use replicated DTensors. Copy into the local shard of
                # the new buffer so its device mesh and placements stay intact.
                for k, value in target.items():
                    src, dst = _local_tensor_view(source[k]), _local_tensor_view(value)
                    layout = None if strides is None else strides[k]
                    validate_state(src, dst, strides=layout, path=f"{name}.{k}")
                    if k == "step" and (src.item() < 0 or not float(src.item()).is_integer()):
                        raise ValueError(f"Invalid vector optimizer step for {name}")
                    copy_state_(src, dst, strides=layout)
            states[name] = target
        groups.append(
            {
                **copy.deepcopy(saved),
                "params": group["params"],
                "param_names": group["param_names"],
            }
        )
    RotationOptimizer.validate_checkpoint_groups(groups, optim.param_groups)
    if metadata is not None and metadata != _replicated_metadata(optim, states):
        raise ValueError(
            "Incompatible replicated checkpoint algorithm, frequency_schedule, layout or initialization"
        )
    return {"state": defaultdict(dict, buffers), "param_groups": groups}
