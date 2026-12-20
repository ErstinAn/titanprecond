"""Nested optimizer state helpers without optimizer or training-framework imports."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch.distributed.tensor import DTensor

EMPTY_DICT_KEY = "__matrix_optimizer_empty_dict_v1__"


def encode_state(value: Any) -> Any:
    """Expose tensor leaves and preserve empty dictionaries through DCP flattening.

    Tensor leaves alias live state. Callers must complete synchronous saving before
    the next update, or provide their own immutable snapshot for asynchronous IO.
    """
    if isinstance(value, Mapping):
        if EMPTY_DICT_KEY in value:
            raise ValueError(f"Reserved optimizer state key: {EMPTY_DICT_KEY}")
        if not value:
            return {EMPTY_DICT_KEY: True}
        return {key: encode_state(item) for key, item in value.items()}
    if isinstance(value, torch.Tensor) or type(value) in (int, float, bool, str):
        return value
    raise TypeError(f"Unsupported optimizer state leaf: {type(value).__name__}")


def state_strides(value: Any) -> Any:
    """Record tensor memory layouts separately because DCP copies into load templates."""
    if isinstance(value, Mapping):
        return {key: state_strides(item) for key, item in value.items()}
    if isinstance(value, torch.Tensor):
        return list(value.stride())
    return None


def _validate_dense_strides(shape: torch.Size, strides: Any, path: str) -> None:
    if not isinstance(strides, (tuple, list)) or len(strides) != len(shape):
        raise ValueError(f"{path}: invalid tensor strides")
    if any(type(stride) is not int or stride < 0 for stride in strides):
        raise ValueError(f"{path}: invalid tensor strides")
    span = 1
    for stride, size in sorted(zip(strides, shape)):
        if size > 1:
            if stride != span:
                raise ValueError(f"{path}: optimizer state must have dense non-overlapping storage")
            span *= size


def validate_state(
    source: Any, target: Any, *, encoded: bool = False, strides: Any = None, path: str = "state"
) -> None:
    """Validate the entire tree before mutating any destination tensor."""
    if isinstance(target, Mapping):
        if not isinstance(source, Mapping):
            raise ValueError(f"{path}: expected a dictionary")
        if strides is not None and (
            not isinstance(strides, Mapping) or set(strides) != set(target)
        ):
            raise ValueError(f"{path}: tensor layout keys differ")
        if encoded and not target:
            if dict(source) != {EMPTY_DICT_KEY: True}:
                raise ValueError(f"{path}: missing empty-dictionary marker")
            return
        if set(source) != set(target):
            missing = set(target) - set(source)
            extra = set(source) - set(target)
            raise ValueError(f"{path}: state keys differ (missing={missing}, extra={extra})")
        for key in target:
            validate_state(
                source[key],
                target[key],
                encoded=encoded,
                strides=strides[key] if strides is not None else None,
                path=f"{path}.{key}",
            )
    elif isinstance(target, torch.Tensor):
        if not isinstance(source, torch.Tensor):
            raise ValueError(f"{path}: expected a tensor")
        if (
            isinstance(source, DTensor)
            or source.device.type == "meta"
            or source.layout != torch.strided
        ):
            raise ValueError(f"{path}: expected a materialized plain strided tensor")
        if source.shape != target.shape or source.dtype != target.dtype:
            raise ValueError(
                f"{path}: expected shape/dtype {tuple(target.shape)}/{target.dtype}, "
                f"got {tuple(source.shape)}/{source.dtype}"
            )
        if encoded and strides is None:
            raise ValueError(f"{path}: checkpoint is missing tensor strides")
        _validate_dense_strides(target.shape, source.stride() if strides is None else strides, path)
    elif type(source) is not type(target):
        raise ValueError(f"{path}: expected {type(target).__name__}, got {type(source).__name__}")


@torch.no_grad()
def copy_state_(source: Any, target: Any, *, encoded: bool = False, strides: Any = None) -> Any:
    """Copy a previously validated tree, retaining destination dtype and device."""
    if isinstance(target, dict):
        if not target:
            return target
        for key in target:
            target[key] = copy_state_(
                source[key],
                target[key],
                encoded=encoded,
                strides=strides[key] if strides is not None else None,
            )
        return target
    if isinstance(target, torch.Tensor):
        layout = tuple(source.stride() if strides is None else strides)
        if target.stride() != layout:
            # Eigenvectors can be column-major. Restoring values into a row-major
            # identity changes subsequent GEMM rounding, even with identical data.
            # Dense layouts use the same storage span, retaining the target tensor.
            if target.untyped_storage().data_ptr() == source.untyped_storage().data_ptr():
                source = source.clone()
            target.as_strided_(target.shape, layout)
        target.copy_(source)
        return target
    return source
