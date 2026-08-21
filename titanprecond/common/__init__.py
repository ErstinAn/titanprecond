"""Shared matrix primitives usable by any optimizer family (deps: torch)."""

from titanprecond.common.linalg import power_iteration
from titanprecond.common.msign import get_msign, newton_schulz, polar_express

__all__ = ["power_iteration", "get_msign", "newton_schulz", "polar_express"]
