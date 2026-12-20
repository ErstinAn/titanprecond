"""Matrix-sign (orthogonalization) backends.

Both routines map a matrix G to approximately ``U V^T`` where ``U S V^T = G`` is
the SVD, i.e. an orthogonal factor with unit singular values.

All three manifold methods use bfloat16 iterations. Standalone callers can
select the iteration precision with ``compute_dtype``.
"""

from itertools import repeat

import torch


# Newton-Schulz quintic coefficients (slope-at-zero maximizing; from Muon).
_NS_COEFFS = (3.4445, -4.7750, 2.0315)

# PolarExpress per-iteration coefficients. The last tuple is the numerical
# fixed point; earlier tuples are the finite-step schedule.
_POLAR_RAW_COEFFS = [
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
    (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
    (1.875, -1.25, 0.375),
]


def newton_schulz(
    G: torch.Tensor, steps: int, compute_dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """Muon Newton-Schulz orthogonalization (quintic iteration).

    Supports 2D ``(m, n)`` and batched 3D ``(b, m, n)`` inputs. Returns a tensor in
    ``compute_dtype``; callers convert back to the weight dtype.
    """
    assert G.ndim >= 2
    a, b, c = _NS_COEFFS
    X = G.to(compute_dtype)
    transpose = G.size(-2) > G.size(-1)
    if transpose:
        # Iterate on the smaller Gram matrix to reduce FLOPs.
        X = X.mT
    # Ensure the spectral norm is at most 1 before iterating.
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transpose:
        X = X.mT
    return X


def polar_express(
    G: torch.Tensor, steps: int, compute_dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """PolarExpress orthogonalization (per-iteration coefficient schedule).

    Supports 2D ``(m, n)`` and batched 3D ``(b, m, n)`` inputs.
    """
    assert G.ndim >= 2
    # Safety factor for numerical stability, applied to every schedule step
    # except the fixed-point tuple.
    coeffs = [
        (a / 1.01, b / 1.01**3, c / 1.01**5) for (a, b, c) in _POLAR_RAW_COEFFS[:-1]
    ] + [_POLAR_RAW_COEFFS[-1]]
    X = G.to(compute_dtype)
    transpose = G.size(-2) > G.size(-1)
    if transpose:
        X = X.mT
    # A zero matrix has zero direction. Leave every nonzero divisor unchanged,
    # including when only one head in a batch has a zero gradient.
    scale = X.norm(dim=(-2, -1), keepdim=True) * 1.01
    X = X / scale.masked_fill(scale == 0, 1)
    # Use the finite schedule, then hold the fixed-point tuple for extra steps.
    hs = coeffs[:steps] + list(repeat(coeffs[-1], steps - len(coeffs)))
    for a, b, c in hs:
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transpose:
        X = X.mT
    return X


_MSIGN_BACKENDS = {
    "newtonschulz": newton_schulz,
    "polarexpress": polar_express,
}


def get_msign(name: str):
    """Return the orthogonalization backend for ``name``.

    Raises ValueError for unknown backends (user-facing config error).
    """
    if name not in _MSIGN_BACKENDS:
        raise ValueError(
            f"Unknown msign backend {name!r}. "
            f"Available: {sorted(_MSIGN_BACKENDS)}."
        )
    return _MSIGN_BACKENDS[name]
