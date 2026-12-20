"""TitanPrecond: matrix / preconditioned optimizers for research on torchtitan.

The core library (this package) depends only on torch and einops. The torchtitan
integration lives under ``titanprecond.torchtitan_integration`` and is an optional
extra (``pip install "titanprecond[titan]"``); importing this top-level package
does not pull in torchtitan.
"""

from titanprecond.optimizers import (
    ManifoldOptimizer,
    NormalizedSGD,
    RotationOptimizer,
    SignSGDWithMomentum,
)

__version__ = "0.2.0"
__all__ = ["ManifoldOptimizer", "NormalizedSGD", "RotationOptimizer", "SignSGDWithMomentum"]
