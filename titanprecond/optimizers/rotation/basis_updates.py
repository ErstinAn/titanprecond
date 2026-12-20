"""Execution helpers for independent left and right SOAP basis updates."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch


def validate_basis_execution(value: str) -> None:
    if type(value) is not str:
        raise TypeError("basis_execution must be 'serial' or 'two_streams_full_qr'")
    if value not in ("serial", "two_streams_full_qr"):
        raise ValueError("basis_execution must be 'serial' or 'two_streams_full_qr'")


def matrix_layout_supported(tensor: torch.Tensor) -> bool:
    """Accept contiguous matrices and the column-major Q returned by CUDA QR."""
    return (
        tensor.layout == torch.strided
        and tensor.ndim == 2
        and (tensor.is_contiguous() or tensor.mT.is_contiguous())
    )


class BasisExecutor:
    """Run one block's independent left/right decompositions on two CUDA streams."""

    def __init__(self, requested: str = "serial") -> None:
        validate_basis_execution(requested)
        self._streams: dict[torch.device, tuple[torch.cuda.Stream, torch.cuda.Stream]] = {}
        self.begin_step(requested, active_tensors=0)

    def begin_step(self, requested: str, *, active_tensors: int) -> None:
        validate_basis_execution(requested)
        self.stats: dict[str, Any] = {
            "requested": requested,
            "effective": "none",
            "active_tensors": active_tensors,
            "refresh_tensors": 0,
            "eligible_refreshes": 0,
            "serial_refreshes": 0,
            "parallel_refreshes": 0,
            "fallback_reasons": {},
            "worker_streams_created": 0,
            "worker_streams_total": 2 * len(self._streams),
        }

    def record_refresh(self, *, parallel: bool, fallback: str | None = None) -> None:
        self.stats["refresh_tensors"] += 1
        key = "parallel_refreshes" if parallel else "serial_refreshes"
        self.stats[key] += 1
        if fallback is not None:
            reasons = self.stats["fallback_reasons"]
            reasons[fallback] = reasons.get(fallback, 0) + 1
        if self.stats["parallel_refreshes"] and self.stats["serial_refreshes"]:
            self.stats["effective"] = "mixed"
        elif self.stats["parallel_refreshes"]:
            self.stats["effective"] = self.stats["requested"]
        else:
            self.stats["effective"] = "serial"

    def _workers(self, device: torch.device) -> tuple[torch.cuda.Stream, torch.cuda.Stream]:
        streams = self._streams.get(device)
        if streams is None:
            streams = (
                torch.cuda.Stream(device=device),
                torch.cuda.Stream(device=device),
            )
            self._streams[device] = streams
            self.stats["worker_streams_created"] += 2
            self.stats["worker_streams_total"] = 2 * len(self._streams)
        return streams

    @staticmethod
    def _join_workers(
        main_stream: torch.cuda.Stream,
        streams: tuple[torch.cuda.Stream, torch.cuda.Stream],
        outputs: list[torch.Tensor],
    ) -> None:
        # Account for both streams even if one cleanup operation raises.
        first_error: BaseException | None = None
        for stream in streams:
            try:
                main_stream.wait_stream(stream)
            except BaseException as error:
                if first_error is None:
                    first_error = error
        for output in outputs:
            try:
                output.record_stream(main_stream)
            except BaseException as error:
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error

    @torch.no_grad()
    def decompose_pair(
        self,
        decomposition: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        left_stat: torch.Tensor,
        left_rotation: torch.Tensor,
        right_stat: torch.Tensor,
        right_rotation: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decompose one block's two independent bases and join the caller stream."""
        if self.stats["requested"] == "serial" or left_stat.device.type != "cuda":
            left = decomposition(left_stat, left_rotation)
            right = decomposition(right_stat, right_rotation)
            self.record_refresh(
                parallel=False,
                fallback=("non_cuda" if self.stats["requested"] != "serial" else None),
            )
            return left, right

        device = left_stat.device
        streams = self._workers(device)
        main_stream = torch.cuda.current_stream(device)
        pairs = (
            (left_stat, left_rotation),
            (right_stat, right_rotation),
        )
        self.stats["eligible_refreshes"] += 1
        outputs: list[torch.Tensor] = []
        pending_error: BaseException | None = None
        try:
            for stream in streams:
                stream.wait_stream(main_stream)
            for stream, (stat, rotation) in zip(streams, pairs, strict=True):
                with torch.cuda.stream(stream):
                    # State storage may be replaced by a basis refresh or restore.
                    stat.record_stream(stream)
                    rotation.record_stream(stream)
                    outputs.append(decomposition(stat, rotation))
        except BaseException as error:
            pending_error = error
            raise
        finally:
            try:
                self._join_workers(main_stream, streams, outputs)
            except BaseException as cleanup_error:
                if pending_error is None:
                    raise
                if hasattr(pending_error, "add_note"):
                    pending_error.add_note(f"Basis worker cleanup also failed: {cleanup_error!r}")

        if len(outputs) != 2:
            raise RuntimeError("Expected two completed basis decompositions.")
        self.record_refresh(parallel=True)
        return outputs[0], outputs[1]
