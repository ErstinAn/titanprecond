from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import MutableMapping
from typing import Any

import torch

from titanprecond.optimizers.rotation.basis_updates import BasisExecutor
from titanprecond.optimizers.rotation.inner_optimizers import EXP_AVG
from titanprecond.optimizers.rotation.matrix_alg import (
    MATRIX_DECOMPOSITION_FUNCTIONS,
    MatrixDecompositionFn,
    is_orthogonal,
    polar_express,
)
from titanprecond.optimizers.rotation.state import (
    INNER_STATE,
    LEFT_ROTATION,
    LEFT_STAT,
    RIGHT_ROTATION,
    RIGHT_STAT,
)

OptimizerState = MutableMapping[str, Any]


_SOLVERS = {
    "matrix_decomposition": {
        "torch_eigh",
        "torch_qr",
        "torch_eigen_polar",
        "qr_streaming_eigh",
        "cholesky_qr_streaming_eigh",
    },
    "rotation_decomposition": {"torch_qr", "torch_eigen_polar", "torch_eigh"},
    "residual_decomposition": set(MATRIX_DECOMPOSITION_FUNCTIONS),
}


def _provider_solver(config: Any, field: str, default: str) -> MatrixDecompositionFn:
    for other in _SOLVERS.keys() - {field}:
        if getattr(config, other, None) is not None:
            raise ValueError(f"Use {field} instead of {other} for this rotation provider.")
    name = getattr(config, field, default)
    if name not in _SOLVERS[field]:
        raise ValueError(f"Unsupported {field}={name!r}. Choose from {sorted(_SOLVERS[field])}.")
    return MATRIX_DECOMPOSITION_FUNCTIONS[name]


def _get_matrix_decomposition_fn(name: str) -> MatrixDecompositionFn:
    if name not in MATRIX_DECOMPOSITION_FUNCTIONS:
        raise ValueError(
            f"Unsupported matrix decomposition {name!r}. "
            f"Supported values: {sorted(MATRIX_DECOMPOSITION_FUNCTIONS)}."
        )
    return MATRIX_DECOMPOSITION_FUNCTIONS[name]


def parse_rotation_frequency_schedule(
    schedule: str | None,
) -> tuple[tuple[int, int], ...] | None:
    """Parse strictly increasing start:period phases beginning at step 1."""
    if schedule is None:
        return None
    if not isinstance(schedule, str) or not re.fullmatch(
        r"[0-9]+:[0-9]+(?:,[0-9]+:[0-9]+)*", schedule
    ):
        raise ValueError("rotation_frequency_schedule must be a string such as '1:1,201:4'.")
    phases = []
    for phase in schedule.split(","):
        start, period = map(int, phase.split(":"))
        if period < 1:
            raise ValueError("rotation_frequency_schedule periods must be positive.")
        if not phases and start != 1:
            raise ValueError("rotation_frequency_schedule must start at step 1.")
        if phases and start <= phases[-1][0]:
            raise ValueError("rotation_frequency_schedule starts must increase strictly.")
        phases.append((start, period))
    return tuple(phases)


class RotationProvider(ABC):
    frequency: int
    frequency_schedule: tuple[tuple[int, int], ...] | None = None

    def _init_rotation(self, config: Any) -> None:
        self.config = config
        self.frequency = config.frequency
        if type(self.frequency) is not int or self.frequency <= 0:
            raise ValueError(f"frequency must be a positive integer, got {self.frequency}.")
        self.frequency_schedule = parse_rotation_frequency_schedule(
            getattr(config, "frequency_schedule", None)
        )
        dtype = getattr(config, "rotation_dtype", torch.float32)
        if dtype not in (torch.float32, "torch.float32", "float32"):
            raise ValueError(f"rotation_dtype must be torch.float32, got {dtype}.")
        self.rotation_dtype = torch.float32

    def should_update_rotation(self, step: int) -> bool:
        """Use only the restored parameter step, with no mutable phase counter."""
        if step <= 0:
            raise ValueError(f"step must be positive, got {step}.")
        if self.frequency_schedule is None:
            return step > 1 and step % self.frequency == 0
        if step == 1:
            return False
        for start, period in reversed(self.frequency_schedule):
            if step >= start:
                # The first phase matches constant frequency. Later phases
                # refresh on the transition itself, then every period steps.
                return (step if start == 1 else step - start) % period == 0
        raise AssertionError("Missing initial rotation phase")

    @abstractmethod
    def initialize(self, param: torch.Tensor, state: OptimizerState) -> None:
        raise NotImplementedError

    def maybe_update(
        self,
        state: OptimizerState,
        grad: torch.Tensor,
        *,
        step: int,
        basis_executor: BasisExecutor | None = None,
    ) -> bool:
        if self.should_update_rotation(step):
            if basis_executor is None:
                self.rotation_update(state, grad, step=step)
            else:
                self.rotation_update_with_execution(
                    state,
                    grad,
                    step=step,
                    basis_executor=basis_executor,
                )
            return True
        return False

    def rotation_update_with_execution(
        self,
        state: OptimizerState,
        grad: torch.Tensor,
        *,
        step: int,
        basis_executor: BasisExecutor,
    ) -> None:
        """Optional execution hook; custom providers retain their original path."""
        self.rotation_update(state, grad, step=step)

    @abstractmethod
    def rotation_update(
        self,
        state: OptimizerState,
        grad: torch.Tensor | None = None,
        *,
        step: int,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def rotate_grad(
        self,
        grad: torch.Tensor,
        state: OptimizerState,
    ) -> torch.Tensor:
        raise NotImplementedError

    @abstractmethod
    def rotate_update_back(
        self,
        update: torch.Tensor,
        state: OptimizerState,
    ) -> torch.Tensor:
        raise NotImplementedError


class SOAPRotationProvider(RotationProvider):
    def __init__(self, *, config: Any) -> None:
        self._init_rotation(config)
        self.matrix_decomposition_fn = _provider_solver(
            config, "matrix_decomposition", "torch_eigh"
        )

    def initialize(self, param: torch.Tensor, state: OptimizerState) -> None:
        if param.ndim != 2:
            raise ValueError(
                f"SOAPRotationProvider expects a 2D parameter, got shape {tuple(param.shape)}."
            )
        out_dim, in_dim = param.shape
        state[LEFT_ROTATION] = torch.eye(
            out_dim,
            device=param.device,
            dtype=self.rotation_dtype,
        )
        state[RIGHT_ROTATION] = torch.eye(
            in_dim,
            device=param.device,
            dtype=self.rotation_dtype,
        )

    def rotation_update_with_execution(
        self,
        state: OptimizerState,
        grad: torch.Tensor,
        *,
        step: int,
        basis_executor: BasisExecutor,
    ) -> None:
        # Subclasses often replace the SOAP update formula. Keep those providers
        # on their own serial implementation unless they add an explicit hook.
        if type(self) is not SOAPRotationProvider:
            self.rotation_update(state, grad, step=step)
            return
        self.rotation_update(
            state,
            grad,
            step=step,
            basis_executor=basis_executor,
        )

    def rotation_update(
        self,
        state: OptimizerState,
        grad: torch.Tensor | None = None,
        *,
        step: int,
        basis_executor: BasisExecutor | None = None,
    ) -> None:
        left_stat = state[LEFT_STAT]
        right_stat = state[RIGHT_STAT]
        inner_state = state[INNER_STATE]
        exp_avg = inner_state.get(EXP_AVG)
        if isinstance(exp_avg, torch.Tensor):
            momentum_temp = (
                state[LEFT_ROTATION]
                @ exp_avg.to(dtype=state[LEFT_ROTATION].dtype)
                @ state[RIGHT_ROTATION].mT
            )
        if basis_executor is None:
            left_rotation = self.matrix_decomposition_fn(
                left_stat,
                state[LEFT_ROTATION],
            )
            right_rotation = self.matrix_decomposition_fn(
                right_stat,
                state[RIGHT_ROTATION],
            )
        else:
            left_rotation, right_rotation = basis_executor.decompose_pair(
                self.matrix_decomposition_fn,
                left_stat,
                state[LEFT_ROTATION],
                right_stat,
                state[RIGHT_ROTATION],
            )
        state[LEFT_ROTATION] = left_rotation
        state[RIGHT_ROTATION] = right_rotation
        if isinstance(exp_avg, torch.Tensor):
            exp_avg.copy_(
                (state[LEFT_ROTATION].mT @ momentum_temp @ state[RIGHT_ROTATION]).to(
                    dtype=exp_avg.dtype
                )
            )

    def rotate_grad(self, grad: torch.Tensor, state: OptimizerState) -> torch.Tensor:
        left_rotation = state[LEFT_ROTATION]
        right_rotation = state[RIGHT_ROTATION]
        return left_rotation.mT @ grad.to(dtype=left_rotation.dtype) @ right_rotation

    def rotate_update_back(
        self,
        update: torch.Tensor,
        state: OptimizerState,
    ) -> torch.Tensor:
        left_rotation = state[LEFT_ROTATION]
        right_rotation = state[RIGHT_ROTATION]
        return left_rotation @ update.to(dtype=left_rotation.dtype) @ right_rotation.mT


class SOAPTOPKRotationProvider(SOAPRotationProvider):
    def __init__(self, *, config: Any) -> None:
        super().__init__(config=config)
        if getattr(config, "matrix_decomposition", "torch_eigh") not in (
            "torch_eigh",
            "qr_streaming_eigh",
        ):
            raise ValueError("Top-k rotations require a solver that accepts a rank.")

        self.fixed_ratio = float(config.fixed_ratio)

        if not 0.0 <= self.fixed_ratio <= 1.0:
            raise ValueError(f"fixed_ratio must be in [0, 1], got {self.fixed_ratio}")

    def _compute_completed_rotation(
        self,
        stat: torch.Tensor,
        old_rotation: torch.Tensor,
        *,
        rank: int,
    ) -> torch.Tensor:
        dim = old_rotation.shape[0]

        if not 0 <= rank <= dim:
            raise ValueError(f"rank must be in [0, {dim}], got {rank}")

        # fixed_ratio = 0:
        # use the original coordinate basis.
        if rank == 0:
            return torch.eye(
                dim,
                device=old_rotation.device,
                dtype=old_rotation.dtype,
            )

        top_rotation = self.matrix_decomposition_fn(
            stat,
            old_rotation,
            rank=rank,
        )

        expected_shape = (dim, rank)
        if top_rotation.shape != expected_shape:
            raise RuntimeError(
                f"Expected top rotation shape {expected_shape}, got {tuple(top_rotation.shape)}"
            )

        # fixed_ratio = 1:
        # exactly use the full SOAP rotation.
        if rank == dim:
            return top_rotation

        # Deterministically complete the top-k orthonormal basis.
        #
        # For an orthonormal top_rotation, the first rank columns of Q
        # equal top_rotation up to column-wise signs.
        return torch.linalg.qr(
            top_rotation,
            mode="complete",
        ).Q

    @torch.no_grad()
    def rotation_update(
        self,
        state: OptimizerState,
        grad: torch.Tensor | None = None,
        *,
        step: int,
    ) -> None:
        left_stat = state[LEFT_STAT]
        right_stat = state[RIGHT_STAT]

        old_left_rotation = state[LEFT_ROTATION]
        old_right_rotation = state[RIGHT_ROTATION]

        m = old_left_rotation.shape[0]
        n = old_right_rotation.shape[0]

        left_fixed_rank = int(round(m * self.fixed_ratio))
        right_fixed_rank = int(round(n * self.fixed_ratio))

        inner_state = state[INNER_STATE]
        exp_avg = inner_state.get(EXP_AVG)

        momentum_temp: torch.Tensor | None = None

        if isinstance(exp_avg, torch.Tensor):
            momentum_temp = (
                old_left_rotation
                @ exp_avg.to(dtype=old_left_rotation.dtype)
                @ old_right_rotation.mT
            )

        new_left_rotation = self._compute_completed_rotation(
            left_stat,
            old_left_rotation,
            rank=left_fixed_rank,
        )

        new_right_rotation = self._compute_completed_rotation(
            right_stat,
            old_right_rotation,
            rank=right_fixed_rank,
        )

        old_left_rotation.copy_(new_left_rotation.to(dtype=old_left_rotation.dtype))

        old_right_rotation.copy_(new_right_rotation.to(dtype=old_right_rotation.dtype))

        if isinstance(exp_avg, torch.Tensor):
            assert momentum_temp is not None

            exp_avg.copy_(
                (old_left_rotation.mT @ momentum_temp @ old_right_rotation).to(dtype=exp_avg.dtype)
            )


class ARORotationProvider(SOAPRotationProvider):
    """Momentum-driven ARO basis with SOAP's rotation/transport convention.

    The basis signal uses sign(momentum) for both Adam and SignSGD inner steps.
    ``rotation_decomposition`` defaults to the stateless ``torch_qr`` solver;
    unlike SOAP, the basis update does not consume the Shampoo statistics.
    Only the first moment is transported, as in SOAP; Adam's elementwise second
    moment retains the existing inner-optimizer convention.
    """

    def __init__(self, *, config: Any) -> None:
        self._init_rotation(config)

        self.rotation_decomposition_fn = _provider_solver(
            config, "rotation_decomposition", "torch_qr"
        )

    def rotation_update(
        self,
        state: OptimizerState,
        grad: torch.Tensor | None = None,
        *,
        step: int,
    ) -> None:
        inner_state = state[INNER_STATE]
        exp_avg = inner_state.get(EXP_AVG)

        if not isinstance(exp_avg, torch.Tensor):
            return

        # Old rotations
        left_rotation_old = state[LEFT_ROTATION]
        right_rotation_old = state[RIGHT_ROTATION]

        # exp_avg is the momentum represented in the old rotated basis:
        #
        #   Z = Q_L_old^T M Q_R_old
        #
        momentum_rotated = exp_avg.to(dtype=left_rotation_old.dtype)

        # Recover momentum in the original parameter coordinates:
        #
        #   M = Q_L_old Z Q_R_old^T
        #
        momentum_orig = left_rotation_old @ momentum_rotated @ right_rotation_old.mT

        # f_t(Z). For the current ARO definition, f_t = sign.
        direction_old = torch.sign(momentum_rotated)

        left_rotation_new = self.rotation_decomposition_fn(
            (momentum_orig @ direction_old.mT),
            None,
        )

        right_rotation_new = self.rotation_decomposition_fn(
            (momentum_orig.mT @ direction_old),
            None,
        )

        # Update rotations
        state[LEFT_ROTATION] = left_rotation_new
        state[RIGHT_ROTATION] = right_rotation_new

        # Transport momentum into the new rotated coordinates:
        #
        #   Z_new = Q_L_new^T M Q_R_new
        #
        exp_avg.copy_(
            (left_rotation_new.mT @ momentum_orig @ right_rotation_new).to(dtype=exp_avg.dtype)
        )


class SOAPBARMRotationProvider(SOAPRotationProvider):
    def __init__(self, *, config: Any) -> None:
        self._init_rotation(config)
        self.fixed_ratio = config.fixed_ratio
        self.residual_decomposition_fn = _get_matrix_decomposition_fn(
            getattr(config, "residual_decomposition", "torch_qr")
        )
        assert 0 < self.fixed_ratio < 1, f"fixed ratio must be in (0, 1], got {self.fixed_ratio}"
        self.matrix_decomposition_fn = _get_matrix_decomposition_fn(
            getattr(config, "matrix_decomposition", "torch_eigh")
        )

    def rotation_update(
        self,
        state: OptimizerState,
        grad: torch.Tensor | None = None,
        *,
        step: int,
    ) -> None:
        left_stat, right_stat = state[LEFT_STAT], state[RIGHT_STAT]
        inner_state = state[INNER_STATE]
        exp_avg = inner_state.get(EXP_AVG)
        m, n = exp_avg.shape
        left_fixed_rank, right_fixed_rank = (
            int(round(m * self.fixed_ratio)),
            int(round(n * self.fixed_ratio)),
        )
        left_eigenbasis = self.matrix_decomposition_fn(
            left_stat,
            state[LEFT_ROTATION],
        )
        right_eigenbasis = self.matrix_decomposition_fn(
            right_stat,
            state[RIGHT_ROTATION],
        )
        if isinstance(exp_avg, torch.Tensor):
            momentum_orig = (
                state[LEFT_ROTATION]
                @ exp_avg.to(dtype=state[LEFT_ROTATION].dtype)
                @ state[RIGHT_ROTATION].mT
            )
        left_eigembasis_residual = left_eigenbasis[:, left_fixed_rank:]
        right_eigembasis_residual = right_eigenbasis[:, right_fixed_rank:]
        grad_rotated = left_eigembasis_residual.mT @ momentum_orig @ right_eigembasis_residual
        R_L = self.residual_decomposition_fn(grad_rotated @ torch.sign(grad_rotated).mT, None)
        R_R = self.residual_decomposition_fn(grad_rotated.mT @ torch.sign(grad_rotated), None)
        state[LEFT_ROTATION] = torch.cat(
            (left_eigenbasis[:, :left_fixed_rank], left_eigembasis_residual @ R_L), dim=-1
        )
        state[RIGHT_ROTATION] = torch.cat(
            (right_eigenbasis[:, :right_fixed_rank], right_eigembasis_residual @ R_R), dim=-1
        )
        if isinstance(exp_avg, torch.Tensor):
            exp_avg.copy_(
                (state[LEFT_ROTATION].mT @ momentum_orig @ state[RIGHT_ROTATION]).to(
                    dtype=exp_avg.dtype
                )
            )


class SOAPBARGRotationProvider(SOAPRotationProvider):
    def __init__(self, *, config: Any) -> None:
        self._init_rotation(config)
        self.fixed_ratio = config.fixed_ratio
        self.residual_decomposition_fn = _get_matrix_decomposition_fn(
            getattr(config, "residual_decomposition", "torch_qr")
        )
        assert 0 < self.fixed_ratio < 1, f"fixed ratio must be in (0, 1], got {self.fixed_ratio}"
        self.matrix_decomposition_fn = _get_matrix_decomposition_fn(
            getattr(config, "matrix_decomposition", "torch_eigh")
        )

    def rotation_update(
        self,
        state: OptimizerState,
        grad: torch.Tensor | None = None,
        *,
        step: int,
    ) -> None:
        if grad is None:
            raise ValueError("SOAPBARUpdateAvgRotationProvider requires the current gradient.")
        left_stat, right_stat = state[LEFT_STAT], state[RIGHT_STAT]
        inner_state = state[INNER_STATE]
        exp_avg = inner_state.get(EXP_AVG)
        m, n = exp_avg.shape
        left_fixed_rank, right_fixed_rank = (
            int(round(m * self.fixed_ratio)),
            int(round(n * self.fixed_ratio)),
        )
        left_eigenbasis = self.matrix_decomposition_fn(
            left_stat,
            state[LEFT_ROTATION],
        )
        right_eigenbasis = self.matrix_decomposition_fn(
            right_stat,
            state[RIGHT_ROTATION],
        )
        if isinstance(exp_avg, torch.Tensor):
            momentum_orig = (
                state[LEFT_ROTATION]
                @ exp_avg.to(dtype=state[LEFT_ROTATION].dtype)
                @ state[RIGHT_ROTATION].mT
            )
        left_eigembasis_residual = left_eigenbasis[:, left_fixed_rank:]
        right_eigembasis_residual = right_eigenbasis[:, right_fixed_rank:]
        grad_rotated = (
            left_eigembasis_residual.mT
            @ grad.to(dtype=left_eigembasis_residual.dtype)
            @ right_eigembasis_residual
        )
        R_L = self.residual_decomposition_fn(grad_rotated @ torch.sign(grad_rotated).mT, None)
        R_R = self.residual_decomposition_fn(grad_rotated.mT @ torch.sign(grad_rotated), None)
        state[LEFT_ROTATION] = torch.cat(
            (left_eigenbasis[:, :left_fixed_rank], left_eigembasis_residual @ R_L), dim=-1
        )
        state[RIGHT_ROTATION] = torch.cat(
            (right_eigenbasis[:, :right_fixed_rank], right_eigembasis_residual @ R_R), dim=-1
        )
        if isinstance(exp_avg, torch.Tensor):
            exp_avg.copy_(
                (state[LEFT_ROTATION].mT @ momentum_orig @ state[RIGHT_ROTATION]).to(
                    dtype=exp_avg.dtype
                )
            )


class SOAPBARUpdateAvgRotationProvider(SOAPRotationProvider):
    def __init__(self, *, config: Any) -> None:
        self._init_rotation(config)
        self.fixed_ratio = config.fixed_ratio
        self.residual_decomposition_fn = _get_matrix_decomposition_fn(
            getattr(config, "residual_decomposition", "torch_qr")
        )
        assert 0 < self.fixed_ratio < 1, f"fixed ratio must be in (0, 1], got {self.fixed_ratio}"
        self.matrix_decomposition_fn = _get_matrix_decomposition_fn(
            getattr(config, "matrix_decomposition", "torch_eigh")
        )

    def rotation_update(
        self,
        state: OptimizerState,
        grad: torch.Tensor | None = None,
        *,
        step: int,
    ) -> None:
        if grad is None:
            raise ValueError("SOAPBARGRotationProvider requires the current gradient.")
        left_stat, right_stat = state[LEFT_STAT], state[RIGHT_STAT]
        m, n = grad.shape
        left_fixed_rank, right_fixed_rank = (
            int(round(m * self.fixed_ratio)),
            int(round(n * self.fixed_ratio)),
        )
        left_eigenbasis = self.matrix_decomposition_fn(
            left_stat,
            state[LEFT_ROTATION],
        )
        right_eigenbasis = self.matrix_decomposition_fn(
            right_stat,
            state[RIGHT_ROTATION],
        )
        left_eigembasis_residual = left_eigenbasis[:, left_fixed_rank:]
        right_eigembasis_residual = right_eigenbasis[:, right_fixed_rank:]
        grad_rotated = (
            left_eigembasis_residual.mT
            @ grad.to(dtype=left_eigembasis_residual.dtype)
            @ right_eigembasis_residual
        )
        R_L = self.residual_decomposition_fn(grad_rotated @ torch.sign(grad_rotated).mT, None)
        R_R = self.residual_decomposition_fn(grad_rotated.mT @ torch.sign(grad_rotated), None)
        state[LEFT_ROTATION] = torch.cat(
            (left_eigenbasis[:, :left_fixed_rank], left_eigembasis_residual @ R_L), dim=-1
        )
        state[RIGHT_ROTATION] = torch.cat(
            (right_eigenbasis[:, :right_fixed_rank], right_eigembasis_residual @ R_R), dim=-1
        )

    def rotate_update_back(
        self,
        update: torch.Tensor,
        state: OptimizerState,
    ) -> torch.Tensor:
        return update


class SOAPBATHRotationProvider(SOAPRotationProvider):
    def __init__(self, *, config: Any) -> None:
        self._init_rotation(config)
        self.residual_decomposition_fn = _provider_solver(
            config, "residual_decomposition", "polar_express"
        )

    def _candidate(self, residual: torch.Tensor, old: torch.Tensor) -> torch.Tensor:
        basis = self.residual_decomposition_fn(residual, old).to(dtype=old.dtype)
        if self.residual_decomposition_fn is polar_express and not is_orthogonal(basis):
            # The bfloat16 polar iteration is approximate. Complete its columns
            # in float32, choosing signs to preserve their original orientation.
            if torch.isfinite(basis).all() and basis.count_nonzero():
                q, r = torch.linalg.qr(basis)
                basis = q * torch.where(r.diagonal() < 0, -1.0, 1.0)
        # Match the live buffer's strides before multiplying. Using the QR
        # result's column-major layout can change float32 transport rounding.
        if basis.shape == old.shape and basis.stride() != old.stride():
            basis = torch.empty_like(old).copy_(basis)
        return basis

    def rotation_update(
        self,
        state: OptimizerState,
        grad: torch.Tensor | None = None,
        *,
        step: int,
    ) -> None:
        left_stat = state[LEFT_STAT]
        right_stat = state[RIGHT_STAT]
        inner_state = state[INNER_STATE]
        exp_avg = inner_state.get(EXP_AVG)
        momentum_old_rotated = (
            state[LEFT_ROTATION]
            @ exp_avg.to(dtype=state[LEFT_ROTATION].dtype)
            @ state[RIGHT_ROTATION].mT
        )
        momentum_temp = exp_avg.to(dtype=self.rotation_dtype)
        left_signal_temp = state[LEFT_ROTATION].mT @ left_stat @ state[LEFT_ROTATION]
        right_signal_temp = state[RIGHT_ROTATION].mT @ right_stat @ state[RIGHT_ROTATION]
        momentum_abs_sum = momentum_temp.abs().sum()
        left_abs_sum = left_signal_temp.abs().sum()
        right_abs_sum = right_signal_temp.abs().sum()
        # The two bases share one momentum transport. Keep all three tensors
        # untouched if either residual is undefined, including after a zero first step.
        norms = torch.stack((momentum_abs_sum, left_abs_sum, right_abs_sum))
        if not (torch.isfinite(norms) & (norms > 0)).all():
            return
        left_rotation = (2 / momentum_abs_sum) * momentum_old_rotated @ state[
            RIGHT_ROTATION
        ] @ torch.sign(momentum_temp).mT - (2 / left_abs_sum) * left_stat @ state[
            LEFT_ROTATION
        ] @ torch.sign(left_signal_temp)
        right_rotation = (2 / momentum_abs_sum) * momentum_old_rotated.mT @ state[
            LEFT_ROTATION
        ] @ torch.sign(momentum_temp) - (2 / right_abs_sum) * right_stat @ state[
            RIGHT_ROTATION
        ] @ torch.sign(right_signal_temp)
        # Each difference combines two normalized signals. Cancellation can
        # leave just float32 rounding noise even when all three sums are positive.
        peaks = torch.stack((left_rotation.abs().amax(), right_rotation.abs().amax()))
        if not (torch.isfinite(peaks) & (peaks > 8 * torch.finfo(self.rotation_dtype).eps)).all():
            return
        new_left = self._candidate(left_rotation, state[LEFT_ROTATION])
        new_right = self._candidate(right_rotation, state[RIGHT_ROTATION])
        if not (is_orthogonal(new_left) and is_orthogonal(new_right)):
            return
        new_momentum = (new_left.mT @ momentum_old_rotated @ new_right).to(dtype=exp_avg.dtype)
        if not torch.isfinite(new_momentum).all():
            return
        state[LEFT_ROTATION].copy_(new_left)
        state[RIGHT_ROTATION].copy_(new_right)
        exp_avg.copy_(new_momentum)
