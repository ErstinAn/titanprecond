from __future__ import annotations

from collections.abc import Callable

import torch

from titanprecond.common.msign import polar_express as _polar_express

MatrixDecompositionFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def is_orthogonal(basis: torch.Tensor) -> bool:
    """Check the Gram error in float32, including a bound against rank loss."""
    if basis.ndim != 2 or not basis.numel() or basis.size(0) != basis.size(1):
        return False
    error = basis.mT @ basis
    error.diagonal().sub_(1)
    # A singular basis has Gram error of at least one in Frobenius norm.
    # NaN and infinity fail the bounds as well.
    return bool((error.abs().amax() <= 2e-5) & (error.norm() < 0.5))


@torch.no_grad()
def torch_eigh_decomposition(
    preconditioner: torch.Tensor,
    rotation: torch.Tensor,
    *,
    rank: int = -1,
) -> torch.Tensor:
    if preconditioner.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape {tuple(preconditioner.shape)}")

    if preconditioner.shape[0] != preconditioner.shape[1]:
        raise ValueError(f"Expected a square matrix, got shape {tuple(preconditioner.shape)}")

    if preconditioner.dtype != torch.float32:
        raise ValueError(f"Expected fp32 type state, got type {preconditioner.dtype}")

    dim = preconditioner.shape[0]

    if rank == -1:
        rank = dim

    if not 0 <= rank <= dim:
        raise ValueError(f"rank must be in [0, {dim}] or -1, got {rank}")

    A = 0.5 * (preconditioner + preconditioner.mT)

    _, eigenvectors = torch.linalg.eigh(A)

    # torch.linalg.eigh returns eigenvalues/eigenvectors in ascending order.
    eigenvectors = torch.flip(eigenvectors, dims=(-1,))

    return eigenvectors[:, :rank]


@torch.no_grad()
def qr_streaming_eigh_decomposition(
    preconditioner: torch.Tensor,
    rotation: torch.Tensor,
    *,
    rank: int = -1,
) -> torch.Tensor:
    if preconditioner.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape {tuple(preconditioner.shape)}")

    if preconditioner.shape[0] != preconditioner.shape[1]:
        raise ValueError(f"Expected a square matrix, got shape {tuple(preconditioner.shape)}")

    if preconditioner.dtype != torch.float32:
        raise ValueError(f"Expected fp32 type state, got type {preconditioner.dtype}")

    dim = preconditioner.shape[0]

    if rank == -1:
        rank = dim

    if not 0 <= rank <= dim:
        raise ValueError(f"rank must be in [0, {dim}] or -1, got {rank}")

    if rotation.ndim != 2:
        raise ValueError(f"Expected a 2D rotation, got shape {tuple(rotation.shape)}")

    if rotation.shape[0] != dim or rotation.shape[1] < rank:
        raise ValueError(
            "Incompatible rotation shape: "
            f"preconditioner={tuple(preconditioner.shape)}, "
            f"rotation={tuple(rotation.shape)}, rank={rank}"
        )

    rotation_topk = rotation[:, :rank].to(dtype=preconditioner.dtype)

    if rank == 0:
        return rotation_topk

    X = preconditioner @ rotation_topk

    return torch.linalg.qr(X, mode="reduced").Q


@torch.no_grad()
def cholesky_qr_streaming_eigh_decomposition(
    preconditioner: torch.Tensor,
    rotation: torch.Tensor,
) -> torch.Tensor:
    if preconditioner.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape {tuple(preconditioner.shape)}")
    if preconditioner.dtype != torch.float32:
        raise ValueError(f"Expected fp32 type state, got type {preconditioner.dtype}")
    A = preconditioner
    Y = A @ rotation
    gram = Y.mT @ Y
    R, info = torch.linalg.cholesky_ex(gram, upper=True)
    if info.item() == 0 and torch.isfinite(R).all():
        Q = torch.linalg.solve_triangular(R, Y, upper=True, left=False)
        if is_orthogonal(Q):
            return Q
    # Forming the Gram matrix squares the condition number. Householder QR
    # can complete a basis even when Y has dependent or zero columns.
    if torch.isfinite(Y).all():
        Q = torch.linalg.qr(Y, mode="reduced").Q
        if is_orthogonal(Q):
            return Q
    return rotation


@torch.no_grad()
def polar_express(
    G: torch.Tensor,
    rotation: torch.Tensor,
    steps: int = 10,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Adapt the shared PolarExpress routine to the rotation provider interface."""
    return _polar_express(G, steps, compute_dtype)


@torch.no_grad()
def torch_eigen_polar_decomposition(
    preconditioner: torch.Tensor,
    rotation: torch.Tensor,
) -> torch.Tensor:
    if preconditioner.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape {tuple(preconditioner.shape)}")
    if preconditioner.dtype != torch.float32:
        raise ValueError(f"Expected fp32 type state, got type {preconditioner.dtype}")
    # full_matrices=False is load-bearing for non-square input: with the default True,
    # U is (m, m) and Vh is (n, n), so U @ Vh raises on any m != n. Reduced gives
    # U (m, k) and Vh (k, n) with k = min(m, n), whose product is the (m, n) polar
    # factor -- the same shape convention polar_express and torch_qr already follow.
    # For square input, which is all SOAPBATH ever passes, the two are identical.
    U, _, Vh = torch.linalg.svd(preconditioner, full_matrices=False)
    return U @ Vh


@torch.no_grad()
def torch_qr_decomposition(
    preconditioner: torch.Tensor,
    rotation: torch.Tensor,
) -> torch.Tensor:
    if preconditioner.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape {tuple(preconditioner.shape)}")
    if preconditioner.dtype != torch.float32:
        raise ValueError(f"Expected fp32 type state, got type {preconditioner.dtype}")
    return torch.linalg.qr(preconditioner, mode="reduced").Q


MATRIX_DECOMPOSITION_FUNCTIONS: dict[str, MatrixDecompositionFn] = {
    "cholesky_qr_streaming_eigh": cholesky_qr_streaming_eigh_decomposition,
    "qr_streaming_eigh": qr_streaming_eigh_decomposition,
    "torch_eigh": torch_eigh_decomposition,
    "polar_express": polar_express,
    "torch_qr": torch_qr_decomposition,
    "torch_eigen_polar": torch_eigen_polar_decomposition,
}
