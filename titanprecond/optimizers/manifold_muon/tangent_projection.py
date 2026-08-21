import functools
from abc import ABC, abstractmethod

import torch

class TangentProjection(ABC):
      @abstractmethod
      def direction(self, buf, weight, manifold, state, msign_fn, normalize=True) -> torch.Tensor:
          """momentum buffer -> update direction: tangent-space projection + msign,
          then optional manifold normalization.

          normalize=True (default) rescales the direction with manifold.normalize
          (frob: ||d||_F = 1; spec: sigma_max = 1). Pass normalize=False to return
          the raw msign output d ~= U V^T so the caller can apply its own absolute
          scaling (update_alignment); that makes the normalize step redundant and,
          for the spectral manifold, skips its power iteration."""

class NoProjection(TangentProjection):
      def direction(self, buf, weight, manifold, state, msign_fn, normalize=True):
          d = msign_fn(buf, steps=5)
          return manifold.normalize(d) if normalize else d

class LinearProjection(TangentProjection):
      def direction(self, buf, weight, manifold, state, msign_fn, normalize=True):
          N = manifold.normal_vector(weight, state, warm_start = True)
          inner = (N * buf).sum(dim=(-2,-1), keepdim = True)
          tangent_proj = buf - inner * N
          d = msign_fn(tangent_proj, steps = 10).to(weight.dtype)
          return manifold.normalize(d) if normalize else d


# ---------------------------------------------------------------------------
# SSO bisection solver. Finds the Lagrange multiplier lambda* for which the update
# msign(M + lambda* * Theta) is tangent to the manifold, i.e.
#     <Theta, msign(M + lambda* * Theta)> = 0.
# The bracketing and bisection routines treat `func` as a black box.
# ---------------------------------------------------------------------------
def _h_func(M, Theta, lmbda, buffer, msign_fn):
    """h(lambda) = <Theta, msign(M + lambda * Theta)>; buffer is scratch for M + lambda*Theta.
    lmbda is a device tensor: 0-dim in the non-batched (2D) case, (b,) per-head when batched (3D)."""
    assert isinstance(lmbda, torch.Tensor)
    buffer.copy_(M)
    # Tensor lambda stays on device (no host sync). 0-dim broadcasts over the 2D matrix;
    # (b,) per-head lambda broadcasts as (b, 1, 1) over the 3D batched tensor.
    buffer.add_(Theta * (lmbda.view(-1, 1, 1) if lmbda.ndim > 0 else lmbda))
    sign_matrix = msign_fn(buffer, steps=5)
    return (Theta * sign_matrix).sum(dim=(-2, -1))


def _find_bisection_bounds(func, M, Theta, buffer, start=0.0, init_step=1e-3, max_iters=4):
      # Sync-free, shape-agnostic: 0-dim scalars for non-batched (2D Theta), (b,) for batched (3D).
      device = Theta.device
      if Theta.ndim == 3:
          b = Theta.shape[0]
          start_t = torch.full((b,), start, device=device, dtype=torch.float32)
          step = torch.full((b,), init_step, device=device, dtype=torch.float32)
      else:
          start_t = torch.as_tensor(start, device=device, dtype=torch.float32)
          step = torch.as_tensor(init_step, device=device, dtype=torch.float32)
      h_start = func(M, Theta, start_t, buffer)
      direction = torch.where(h_start > 0, -1.0, 1.0)
      lambda_prev = start_t.clone()
      h_prev = h_start.clone()
      found = h_start == 0.0
      lower = start_t.clone()
      upper = start_t.clone()
      for _ in range(max_iters):
          lambda_curr = start_t + direction * step
          h_curr = func(M, Theta, lambda_curr, buffer)
          exact_zero = (h_curr == 0.0) & ~found
          lower = torch.where(exact_zero, lambda_curr, lower)
          upper = torch.where(exact_zero, lambda_curr, upper)
          found = found | exact_zero
          sign_changed = (
              ((h_prev < 0) & (h_curr > 0)) | ((h_prev > 0) & (h_curr < 0))
          ) & ~found
          lower = torch.where(sign_changed, torch.minimum(lambda_prev, lambda_curr), lower)
          upper = torch.where(sign_changed, torch.maximum(lambda_prev, lambda_curr), upper)
          found = found | sign_changed
          step = step * 2.0
          lambda_prev = torch.where(found, lambda_prev, lambda_curr)
          h_prev = torch.where(found, h_prev, h_curr)
      return lower, upper


def _solve_bisection(func, M, Theta, lower, upper, buffer, tol=2e-4, max_iters=8):
      # Sync-free, shape-agnostic (0-dim non-batched or (b,) batched): fixed iters,
      # bounds updated with torch.where, h_mid never read to host.
      h_mid = None
      for _ in range(max_iters):
          mid = (lower + upper) / 2.0
          h_mid = func(M, Theta, mid, buffer)
          upper = torch.where(h_mid > 0, mid, upper)
          lower = torch.where(h_mid <= 0, mid, lower)
      return (lower + upper) / 2.0, h_mid


class BisectionProjection(TangentProjection):   # SSO
      def __init__(self, solver_tol=2e-4, solver_max_iter=10):
          # SSO exposes these as config (solver_tol / solver_iter); other rules need no config.
          self.solver_tol = solver_tol
          self.solver_max_iter = solver_max_iter

      def direction(self, buf, weight, manifold, state, msign_fn, normalize=True):
          N = manifold.normal_vector(weight, state, warm_start=False)   # SSO: cold normal every step
          bound_h = functools.partial(_h_func, msign_fn=msign_fn)       # 4-arg func for the solver
          buffer = torch.empty_like(buf)                               # solver scratch

          lower, upper = _find_bisection_bounds(
              bound_h, buf, N, buffer, start=0.0, init_step=1e-1, max_iters=8
          )
          lam, _ = _solve_bisection(
              bound_h, buf, N, lower, upper, buffer,
              tol=self.solver_tol, max_iters=self.solver_max_iter,
          )

          # Final tangent update: msign(M + lambda* * Theta), 10 steps.
          if isinstance(lam, torch.Tensor) and lam.ndim > 0:
              d = msign_fn(buf + lam.view(-1, 1, 1) * N, steps=10)      # batched (per-head)
          else:
              d = msign_fn(buf + lam * N, steps=10)

          # SSO normalizes only in the Frobenius case; spec skips it. update_alignment
          # (normalize=False) skips it in both cases and rescales d absolutely instead.
          if normalize and manifold.is_frobenius:
              d = manifold.normalize(d)
          return d
