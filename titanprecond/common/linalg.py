"""Linear-algebra helpers for the matrix-manifold optimizer."""

import torch


def power_iteration(
    W: torch.Tensor,
    steps: int,
    u_init: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Estimate the top singular triple ``(u, v, sigma)`` of W by power iteration.

    Cold start with a random left vector when ``u_init is None``, warm start from
    ``u_init`` otherwise.

    Always pass ``generator``. Drawing the cold-start probe from the global RNG
    makes sigma depend on the global stream, and since every rank steps its own
    full replica, ranks whose streams have diverged would estimate different sigma
    and drift apart.

    Supports 2D ``(m, n)`` and batched 3D ``(b, m, n)``. ``sigma`` is a scalar for
    2D and ``(b, 1, 1)`` for 3D so it broadcasts against a ``(b, m, n)`` weight.

    Returns:
        u: left singular vector, ``(m, 1)`` or ``(b, m, 1)``.
        v: right singular vector, ``(n, 1)`` or ``(b, n, 1)``.
        sigma: top singular value, scalar or ``(b, 1, 1)``.
    """
    is_3d = W.ndim == 3
    if not is_3d:
        W = W.unsqueeze(0)
    b, m, _ = W.shape

    if u_init is None:
        u = torch.randn(
            b, m, 1, device=W.device, dtype=W.dtype, generator=generator
        )
        u = u / (u.norm(dim=1, keepdim=True) + 1e-8)
    else:
        u = u_init if u_init.ndim == 3 else u_init.unsqueeze(0)

    v = None
    for _ in range(steps):
        v = torch.bmm(W.transpose(1, 2), u)
        v = v / (v.norm(dim=1, keepdim=True) + 1e-8)
        u = torch.bmm(W, v)
        u = u / (u.norm(dim=1, keepdim=True) + 1e-8)

    sigma = torch.bmm(torch.bmm(u.transpose(1, 2), W), v)  # (b, 1, 1)

    if not is_3d:
        u, v = u.squeeze(0), v.squeeze(0)
        sigma = sigma.squeeze(0).squeeze(-1).squeeze(-1)  # scalar
    return u, v, sigma
