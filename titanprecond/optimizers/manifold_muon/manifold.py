import math
from abc import ABC, abstractmethod

import torch

from titanprecond.common.linalg import power_iteration


class Manifold(ABC):
    """Geometry that depends on the constraint (spectral vs Frobenius) and not on
    the optimizer method: target radius, unit normal, update normalization and
    retraction. The direction rules therefore never branch on constraint type.
    """

    # Read by the bisection projection to decide whether the spectral case should
    # skip update normalization.
    is_frobenius: bool

    def __init__(self, *, generator: torch.Generator | None = None) -> None:
        """``generator`` supplies the RNG for cold-start power iteration.

        Only the spectral manifold draws at all; Frobenius geometry is
        deterministic. See ``power_iteration`` for why the draw must stay off
        the global RNG.
        """
        self._generator = generator

    @abstractmethod
    def radius(self, d_out: int, d_in: int, c: float) -> float:
        """Target radius R for a (d_out, d_in) matrix. spec: c*sqrt(d_out/d_in); frob: c*sqrt(d_out)."""

    @abstractmethod
    def init_state(self, weight: torch.Tensor, state: dict) -> None:
        """Initialize manifold-owned warm-start state. spec: cold-start state['u']; frob: no-op."""

    @abstractmethod
    def normal_vector(
        self, weight: torch.Tensor, state: dict, warm_start: bool
    ) -> torch.Tensor:
        """Unit normal N (||N||_F = 1). spec: u v^T; frob: W / ||W||_F.

        warm_start selects, for the spectral case, whether to reuse the cached
        state['u'] (MACRO) or recompute it cold (SSO); ignored for Frobenius.
        Not called by NoProjection.
        """

    @abstractmethod
    def normalize(self, update: torch.Tensor) -> torch.Tensor:
        """Rescale the update in place and return it. spec: divide by sigma; frob: divide by ||.||_F."""

    @abstractmethod
    def retraction_scale(self, weight: torch.Tensor, R: float, state: dict) -> torch.Tensor:
        """Factor s such that s * weight sits on the manifold. Refreshes state.

        Computed in float32 and returned as a float32 tensor: callers that carry it
        as an increment need the exact value, and for spec this is also where
        state['u'] is refreshed.
        """

    @abstractmethod
    def retract(self, weight: torch.Tensor, R: float, state: dict) -> None:
        """Project weight back onto the manifold in place and refresh state.

        spec: warm-start power iteration for sigma, W *= R / sigma, update state['u'].
        frob: W *= R / ||W||_F.

        In bfloat16 this is close to a no-op by construction: after a tangent step
        s is 1 + O(lr^2), which is below half an ulp of every element, so
        round-to-nearest returns the weight unchanged and the constraint only holds
        to within a deadband one half-ulp wide. Computing s in float32 does not fix
        that -- the rounding happens on the element-wise store, not in the scalar
        (measured: every float32-scalar variant still moves 0.00% of elements). Use
        retraction_scale and accumulate it instead; see the Kahan path in
        ManifoldOptimizer.step.
        """


class FrobeniusManifold(Manifold):
    """Frobenius geometry."""

    is_frobenius = True

    def radius(self, d_out: int, d_in: int, c: float) -> float:
        return c * math.sqrt(d_out)

    def init_state(self, weight: torch.Tensor, state: dict) -> None:
        pass

    def normal_vector(
        self, weight: torch.Tensor, state: dict, warm_start: bool
    ) -> torch.Tensor:
        weight_norm = weight.norm(p="fro", dim=(-2, -1), keepdim=True)
        return weight / (weight_norm + 1e-8)

    def normalize(self, update) -> torch.Tensor:
        norm = update.norm(p="fro", dim=(-2, -1), keepdim=True)
        return update.div_(norm + 1e-8)

    def retract(self, weight, R, state) -> None:
        norm = weight.norm(p="fro", dim=(-2, -1), keepdim=True)
        weight.mul_(R / (norm + 1e-8))

    def retraction_scale(self, weight, R, state) -> torch.Tensor:
        norm = weight.float().norm(p="fro", dim=(-2, -1), keepdim=True)
        return R / (norm + 1e-8)


class SpectralManifold(Manifold):
    """Spectral geometry (constrains the top singular value / spectral norm)."""

    is_frobenius = False

    def radius(self, d_out: int, d_in: int, c: float) -> float:
        return c * math.sqrt(d_out / d_in)

    def _estimate(
        self, weight: torch.Tensor, *, steps: int = 5, u_init: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Restart only failed probes, including individual heads in a batch."""
        u, v, sigma = power_iteration(
            weight, steps=steps, u_init=u_init, generator=self._generator
        )
        # A zero u or v necessarily gives a zero bilinear form. In particular,
        # the cache from a zero weight cannot start the first nonzero update.
        failed = (sigma <= 0) | ~torch.isfinite(sigma)
        if not failed.any():
            return u, v, sigma

        matrices = weight.reshape(-1, *weight.shape[-2:])
        left_heads = u.reshape(-1, weight.size(-2), 1)
        right_heads = v.reshape(-1, weight.size(-1), 1)
        for i in failed.reshape(-1).nonzero().flatten().tolist():
            matrix = matrices[i]
            peak = matrix.abs().amax()
            if peak == 0:
                # No distinguished singular direction until a nonzero update.
                left_heads[i].zero_()
                right_heads[i].zero_()
                sigma.reshape(-1)[i] = 0
                continue
            # Scale the retry to avoid losing small matvecs to the division
            # floor. A second null-space hit needs a deterministic fallback.
            scaled = matrix.to(
                torch.float64 if matrix.dtype == torch.float64 else torch.float32
            )
            scaled = scaled / peak
            left, right, value = power_iteration(scaled, steps=20, generator=self._generator)
            if value <= 0:
                U, S, Vh = torch.linalg.svd(scaled, full_matrices=False)
                left, right, value = U[:, :1], Vh[:1].T, S[0]
            left_heads[i].copy_(left)
            right_heads[i].copy_(right)
            sigma.reshape(-1)[i] = value * peak
        return u, v, sigma

    def init_state(self, weight: torch.Tensor, state: dict) -> None:
        # Cold-start the cached left singular vector with a few power iterations
        # (matches MuonH / MACRO init). Only u is cached; v and sigma are
        # recomputed on demand.
        u, _, _ = self._estimate(weight)
        state["u"] = u

    def normal_vector(
        self, weight: torch.Tensor, state: dict, warm_start: bool
    ) -> torch.Tensor:
        if warm_start:
            # MACRO: reuse the cached u (from the previous retraction) and derive
            # v from the current weight with a single matvec -- no iteration.
            u = state["u"]
            v = torch.matmul(weight.transpose(-2, -1), u)
            norm = v.norm(dim=-2, keepdim=True)
            v = v / (norm + 1e-8).masked_fill(norm == 0, 1)
            if (norm == 0).any():
                # An external weight replacement can invalidate a cached probe
                # even before retraction. Retain the healthy heads unchanged.
                left, right, _ = self._estimate(weight, u_init=u)
                u = state["u"] = torch.where(norm == 0, left, u)
                v = torch.where(norm == 0, right, v)
        else:
            # SSO: recompute the top singular pair cold every step.
            u, v, _ = self._estimate(weight)
        # The normal is zero at the origin and otherwise uses a unit singular pair.
        # TODO(perf): the spectral normal is rank-1, so materializing the full
        # (m, n) matrix here costs one extra transient tensor. If memory profiling
        # flags it after M1, return (u, v) on a fast path and let the projections
        # use fused rank-1 ops (torch.addr) instead. Kept materialized for now so
        # the direction rules stay constraint-agnostic (Frobenius normal is full
        # rank and cannot be factored).
        return torch.matmul(u, v.transpose(-2, -1))

    def normalize(self, update: torch.Tensor) -> torch.Tensor:
        # Divide by the update's own spectral norm (top singular value).
        _, _, sigma = self._estimate(update, steps=10)
        return update.div_((sigma + 1e-8).masked_fill(sigma == 0, 1))

    @staticmethod
    def _scale(sigma: torch.Tensor, R: float) -> torch.Tensor:
        # The origin has no radial projection. Both the in-place update and
        # the Kahan correction must leave it unchanged.
        zero = sigma == 0
        return (R / (sigma + 1e-8).masked_fill(zero, 1)).masked_fill(zero, 1)

    def retract(self, weight: torch.Tensor, R: float, state: dict) -> None:
        # Warm-start power iteration from the cached u, then scale the weight so
        # its spectral norm equals R. Refresh the cache for next step.
        u, _, sigma = self._estimate(weight, u_init=state["u"])
        weight.mul_(self._scale(sigma, R))
        state["u"] = u

    def retraction_scale(self, weight: torch.Tensor, R: float, state: dict) -> torch.Tensor:
        u, _, sigma = self._estimate(weight, u_init=state["u"])
        state["u"] = u
        return self._scale(sigma.float(), R)
