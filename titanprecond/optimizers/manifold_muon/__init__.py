"""Manifold/Muon-family optimizer: constraint (manifold) x method (projection) x
orthogonalization (msign). See ``ManifoldOptimizer``."""

from titanprecond.optimizers.manifold_muon.manifold import (
    FrobeniusManifold,
    Manifold,
    SpectralManifold,
)
from titanprecond.optimizers.manifold_muon.optimizer import ManifoldOptimizer
from titanprecond.optimizers.manifold_muon.tangent_projection import (
    BisectionProjection,
    LinearProjection,
    NoProjection,
    TangentProjection,
)

__all__ = [
    "ManifoldOptimizer",
    "Manifold",
    "SpectralManifold",
    "FrobeniusManifold",
    "TangentProjection",
    "NoProjection",
    "LinearProjection",
    "BisectionProjection",
]
