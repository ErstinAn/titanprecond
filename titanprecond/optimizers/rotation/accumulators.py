from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import MutableMapping
from typing import Any

import torch

from titanprecond.optimizers.rotation.matrix_alg import torch_qr_decomposition

OptimizerState = MutableMapping[str, Any]

LEFT_STAT = "left_stat"
RIGHT_STAT = "right_stat"
LEFT_KL_BASIS = "left_kl_basis"
RIGHT_KL_BASIS = "right_kl_basis"

LEFT_EIGENVALUES = "left_eigenvalues"
RIGHT_EIGENVALUES = "right_eigenvalues"


def validate_matrix(tensor: torch.Tensor, context: str) -> None:
    if tensor.ndim != 2 or min(tensor.shape) <= 0:
        raise ValueError(
            f"{context} expects a 2D matrix with positive dimensions, got {tuple(tensor.shape)}"
        )


class SecondOrderAccumulator(ABC):
    @abstractmethod
    def initialize(self, param: torch.Tensor, state: OptimizerState) -> None:
        raise NotImplementedError

    @abstractmethod
    def update(
        self,
        grad: torch.Tensor,
        state: OptimizerState,
        *,
        step: int,
    ) -> None:
        raise NotImplementedError


class ShampooEmaAccumulator(SecondOrderAccumulator):
    def __init__(self, *, beta2: float, stat_dtype: torch.dtype = torch.float32) -> None:
        if not 0.0 <= beta2 < 1.0:
            raise ValueError(f"beta2 must be in [0, 1), got {beta2}.")
        if stat_dtype != torch.float32:
            raise ValueError("ShampooEmaAccumulator requires torch.float32 statistics.")
        self.beta2 = beta2
        self.stat_dtype = stat_dtype

    def initialize(self, param: torch.Tensor, state: OptimizerState) -> None:
        validate_matrix(param, "ShampooEmaAccumulator parameter")
        out_dim, in_dim = param.shape
        state[LEFT_STAT] = torch.zeros(
            (out_dim, out_dim), dtype=self.stat_dtype, device=param.device
        )
        state[RIGHT_STAT] = torch.zeros(
            (in_dim, in_dim), dtype=self.stat_dtype, device=param.device
        )

    def update(
        self,
        grad: torch.Tensor,
        state: OptimizerState,
        *,
        step: int,
    ) -> None:
        validate_matrix(grad, "ShampooEmaAccumulator gradient")

        left_stat = state.get(LEFT_STAT)
        right_stat = state.get(RIGHT_STAT)
        if not isinstance(left_stat, torch.Tensor) or not isinstance(right_stat, torch.Tensor):
            raise ValueError("ShampooEmaAccumulator state is not initialized.")

        grad_stat = grad.to(dtype=self.stat_dtype)
        alpha = 1.0 - self.beta2

        left_stat.mul_(self.beta2)
        left_stat.addmm_(grad_stat, grad_stat.mT, alpha=alpha)

        right_stat.mul_(self.beta2)
        right_stat.addmm_(grad_stat.mT, grad_stat, alpha=alpha)


class KLShampooEmaAccumulator(SecondOrderAccumulator):
    def __init__(
        self,
        *,
        beta2: float,
        qr_frequency: int = 10,
        stat_dtype: torch.dtype = torch.float32,
        eigenvalue_init: float = 0.1,
        epsilon: float = 1e-8,
    ) -> None:
        if not math.isfinite(beta2) or beta2 < 0.0 or beta2 >= 1.0:
            raise ValueError(f"beta2 must be in [0, 1), got {beta2}.")
        if type(qr_frequency) is not int or qr_frequency <= 0:
            raise ValueError(f"qr_frequency must be positive, got {qr_frequency}.")
        if not math.isfinite(eigenvalue_init) or eigenvalue_init <= 0.0:
            raise ValueError(f"eigenvalue_init must be positive, got {eigenvalue_init}.")
        if not math.isfinite(epsilon) or epsilon <= 0.0:
            raise ValueError(f"epsilon must be positive, got {epsilon}.")

        if stat_dtype != torch.float32:
            raise ValueError("KLShampooEmaAccumulator requires torch.float32 statistics.")

        self.beta2 = beta2
        self.qr_frequency = qr_frequency
        self.stat_dtype = stat_dtype
        self.eigenvalue_init = eigenvalue_init
        self.epsilon = epsilon

        self.qr_decomposition_fn = torch_qr_decomposition

    def initialize(
        self,
        param: torch.Tensor,
        state: OptimizerState,
    ) -> None:
        validate_matrix(param, "KLShampooEmaAccumulator parameter")

        out_dim, in_dim = param.shape

        # ------------------------------------------------------------
        # KL-Shampoo covariance factors:
        #
        #   S_L in R^{m x m}
        #   S_R in R^{n x n}
        # ------------------------------------------------------------
        state[LEFT_STAT] = torch.zeros(
            (out_dim, out_dim),
            dtype=self.stat_dtype,
            device=param.device,
        )

        state[RIGHT_STAT] = torch.zeros(
            (in_dim, in_dim),
            dtype=self.stat_dtype,
            device=param.device,
        )

        # ------------------------------------------------------------
        # KL-Shampoo internal eigenvalue estimates:
        #
        #   lambda_L in R^m
        #   lambda_R in R^n
        #
        # Nonzero initialization is required because the KL covariance
        # update uses (lambda + epsilon)^(-1/2).
        # ------------------------------------------------------------
        state[LEFT_EIGENVALUES] = torch.full(
            (out_dim,),
            self.eigenvalue_init,
            dtype=self.stat_dtype,
            device=param.device,
        )

        state[RIGHT_EIGENVALUES] = torch.full(
            (in_dim,),
            self.eigenvalue_init,
            dtype=self.stat_dtype,
            device=param.device,
        )

        # ------------------------------------------------------------
        # KL-Shampoo internal spectral bases.
        #
        # IMPORTANT:
        # These are NOT the optimizer rotation matrices
        # LEFT_ROTATION / RIGHT_ROTATION.
        #
        # They only serve the internal KL-Shampoo approximation
        #
        #   S_k^{-1}
        #     ~= Q_k Diag(lambda_k^{-1}) Q_k^T.
        # ------------------------------------------------------------
        state[LEFT_KL_BASIS] = torch.eye(
            out_dim,
            dtype=self.stat_dtype,
            device=param.device,
        )

        state[RIGHT_KL_BASIS] = torch.eye(
            in_dim,
            dtype=self.stat_dtype,
            device=param.device,
        )

    def update(
        self,
        grad: torch.Tensor,
        state: OptimizerState,
        *,
        step: int,
    ) -> None:
        validate_matrix(grad, "KLShampooEmaAccumulator gradient")

        left_stat = state.get(LEFT_STAT)
        right_stat = state.get(RIGHT_STAT)

        left_eigenvalues = state.get(LEFT_EIGENVALUES)
        right_eigenvalues = state.get(RIGHT_EIGENVALUES)

        left_kl_basis = state.get(LEFT_KL_BASIS)
        right_kl_basis = state.get(RIGHT_KL_BASIS)

        if not isinstance(left_stat, torch.Tensor) or not isinstance(right_stat, torch.Tensor):
            raise ValueError("KLShampooEmaAccumulator statistics are not initialized.")

        if not isinstance(left_eigenvalues, torch.Tensor) or not isinstance(
            right_eigenvalues, torch.Tensor
        ):
            raise ValueError("KLShampooEmaAccumulator eigenvalues are not initialized.")

        if not isinstance(left_kl_basis, torch.Tensor) or not isinstance(
            right_kl_basis, torch.Tensor
        ):
            raise ValueError("KLShampooEmaAccumulator KL bases are not initialized.")

        grad_stat = grad.to(dtype=self.stat_dtype)

        Q_L = left_kl_basis
        Q_R = right_kl_basis

        lambda_L = left_eigenvalues
        lambda_R = right_eigenvalues

        out_dim, in_dim = grad_stat.shape

        # Existing codebase convention:
        #
        #   x <- beta2 * x + (1 - beta2) * x_sample
        #
        alpha = 1.0 - self.beta2

        # ------------------------------------------------------------
        # Damped inverse square-root eigenvalues:
        #
        #   d_L = (lambda_L + epsilon)^(-1/2)
        #   d_R = (lambda_R + epsilon)^(-1/2)
        #
        # ------------------------------------------------------------
        inv_sqrt_lambda_L = torch.rsqrt(lambda_L + self.epsilon)

        inv_sqrt_lambda_R = torch.rsqrt(lambda_R + self.epsilon)

        # ------------------------------------------------------------
        # Compute the two projections required by KL-Shampoo:
        #
        #   G_R = G Q_R
        #
        #   G_L = G^T Q_L
        #
        # Both Q_L and Q_R here are KL-Shampoo's INTERNAL bases.
        # ------------------------------------------------------------
        grad_right_projected = grad_stat @ Q_R
        grad_left_projected = grad_stat.mT @ Q_L

        # ------------------------------------------------------------
        # Step 2: KL covariance estimation.
        #
        # Left:
        #
        #   Delta_L
        #     = 1/n
        #       [G Q_R Diag((lambda_R + eps)^(-1/2))]
        #       [G Q_R Diag((lambda_R + eps)^(-1/2))]^T
        #
        # Right:
        #
        #   Delta_R
        #     = 1/m
        #       [G^T Q_L Diag((lambda_L + eps)^(-1/2))]
        #       [G^T Q_L Diag((lambda_L + eps)^(-1/2))]^T
        #
        # We do not explicitly materialize Delta_L / Delta_R.
        # ------------------------------------------------------------
        grad_right_whitened = grad_right_projected * inv_sqrt_lambda_R.unsqueeze(0)

        grad_left_whitened = grad_left_projected * inv_sqrt_lambda_L.unsqueeze(0)

        # ------------------------------------------------------------
        # S_L <- beta2 * S_L + (1-beta2) * Delta_L
        # ------------------------------------------------------------
        left_stat.mul_(self.beta2)
        left_stat.addmm_(
            grad_right_whitened,
            grad_right_whitened.mT,
            beta=1.0,
            alpha=alpha / in_dim,
        )

        # ------------------------------------------------------------
        # S_R <- beta2 * S_R + (1-beta2) * Delta_R
        # ------------------------------------------------------------
        right_stat.mul_(self.beta2)
        right_stat.addmm_(
            grad_left_whitened,
            grad_left_whitened.mT,
            beta=1.0,
            alpha=alpha / out_dim,
        )

        # ------------------------------------------------------------
        # Step 3a: KL eigenvalue estimation.
        #
        # First form
        #
        #   G_hat = Q_L^T G Q_R.
        #
        # We reuse G Q_R computed above.
        # ------------------------------------------------------------
        grad_rotated = Q_L.mT @ grad_right_projected

        # ------------------------------------------------------------
        # Equivalent efficient formulas:
        #
        #   lambda_L_sample
        #     = diag(Q_L^T Delta_L Q_L)
        #
        #     = mean(
        #         [G_hat Diag((lambda_R + eps)^(-1/2))]^2,
        #         dim=1
        #       )
        #
        #   lambda_R_sample
        #     = diag(Q_R^T Delta_R Q_R)
        #
        #     = mean(
        #         [Diag((lambda_L + eps)^(-1/2)) G_hat]^2,
        #         dim=0
        #       )
        # ------------------------------------------------------------
        left_eigenvalue_sample = (
            (grad_rotated * inv_sqrt_lambda_R.unsqueeze(0)).square().mean(dim=1)
        )

        right_eigenvalue_sample = (
            (grad_rotated * inv_sqrt_lambda_L.unsqueeze(1)).square().mean(dim=0)
        )

        # ------------------------------------------------------------
        # EMA eigenvalue estimates.
        #
        # lambda <- beta2 * lambda
        #           + (1-beta2) * lambda_sample
        # ------------------------------------------------------------
        left_eigenvalues.mul_(self.beta2)
        left_eigenvalues.add_(
            left_eigenvalue_sample,
            alpha=alpha,
        )

        right_eigenvalues.mul_(self.beta2)
        right_eigenvalues.add_(
            right_eigenvalue_sample,
            alpha=alpha,
        )

        # ------------------------------------------------------------
        # Step 3b: streaming QR update every T iterations.
        #
        #   Q_L <- qr(S_L Q_L)
        #   Q_R <- qr(S_R Q_R)
        #
        # This QR update is INTERNAL to KL-Shampoo's accumulator.
        # It has nothing to do with the optimizer's rotation choice.
        # ------------------------------------------------------------
        if step % self.qr_frequency == 0:
            # torch.linalg.qr / eigh are not generally supported in
            # low precision, so perform QR in FP32 when needed.
            qr_dtype = (
                torch.float32
                if self.stat_dtype in (torch.float16, torch.bfloat16)
                else self.stat_dtype
            )

            left_qr_input = left_stat.to(dtype=qr_dtype) @ Q_L.to(dtype=qr_dtype)

            right_qr_input = right_stat.to(dtype=qr_dtype) @ Q_R.to(dtype=qr_dtype)

            left_qr_basis = self.qr_decomposition_fn(
                left_qr_input,
                None,
            )

            right_qr_basis = self.qr_decomposition_fn(
                right_qr_input,
                None,
            )

            Q_L.copy_(left_qr_basis.to(dtype=Q_L.dtype))

            Q_R.copy_(right_qr_basis.to(dtype=Q_R.dtype))
