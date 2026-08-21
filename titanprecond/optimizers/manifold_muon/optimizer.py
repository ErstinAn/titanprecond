import functools
import math
import warnings

import torch
from einops import rearrange
from torch.distributed.tensor import DTensor

from titanprecond.optimizers.manifold_muon.manifold import FrobeniusManifold, SpectralManifold
from titanprecond.optimizers.manifold_muon.tangent_projection import (
    BisectionProjection,
    LinearProjection,
    NoProjection,
)
from titanprecond.common.msign import get_msign

# Fixed (not derived from the job seed) so every rank seeds the spectral probe
# identically: ranks step full replicas independently, and a per-rank probe would
# give per-rank sigma and drift them apart.
_PROBE_SEED = 0


def _local_view(t: torch.Tensor) -> torch.Tensor:
    """Full local matrix of a param/grad. At data_parallel_shard_degree=1 the
    DTensor is Replicate, so to_local() returns the whole matrix -- muon needs
    the full matrix on each rank. step() runs under no_grad, so grad placements
    are irrelevant here."""
    return t.to_local() if isinstance(t, DTensor) else t


def _split_heads(t, heads):  # (h*d, n) -> (h, d, n)
    return t if heads == 1 else rearrange(t, "(h d) n -> h d n", h=heads)


def _merge_heads(t, heads):  # (h, d, n) -> (h*d, n)
    return t if heads == 1 else rearrange(t, "h d n -> (h d) n", h=heads)


class ManifoldOptimizer(torch.optim.Optimizer):
    def __init__(self, params, names, cfg) -> None:
        params = list(params)
        opt_config = cfg.optimizer
        lr = opt_config.learning_rate
        weight_decay = opt_config.weight_decay
        momentum = opt_config.beta1
        c = opt_config.radius_scale
        method = opt_config.method  # "muonh" | "macro" | "sso"
        constraint = opt_config.constraint_type  # "spec" | "frob"
        nesterov = getattr(opt_config, "nesterov", False)
        align = getattr(opt_config, "update_alignment", None)
        if align in (None, "null", "none"):
            align = None
        elif align not in ("adam_rms", "ngd_rms"):
            raise ValueError(
                f"update_alignment={align!r} not supported (null | adam_rms | ngd_rms)"
            )
        self.update_alignment = align
        solver_tol = getattr(opt_config, "solver_tol", 2e-4)
        solver_iter = getattr(opt_config, "solver_iter", 10)
        # Carry the sub-ulp part of each update into the next step instead of
        # discarding it. Round-to-nearest drops increments below half an ulp (2^-9
        # to 2^-8 of the element in bf16), so once lr decays past that the weights
        # stop moving. No effect in fp32.
        self.kahan = bool(getattr(opt_config, "kahan", False))

        manifolds = {"spec": SpectralManifold, "frob": FrobeniusManifold}
        if constraint not in manifolds:
            raise NotImplementedError(
                f"constraint_type={constraint!r} not implemented (only spec/frob)"
            )
        probe_rng = torch.Generator(device=params[0].device)
        probe_rng.manual_seed(_PROBE_SEED)
        self.manifold = manifolds[constraint](generator=probe_rng)

        # method -> (projection_cls, momentum_kind, msign_dtype)
        bindings = {
            "muonh": (NoProjection, "heavy_ball", torch.bfloat16),
            "macro": (LinearProjection, "ema", torch.bfloat16),
            "sso": (BisectionProjection, "ema", torch.bfloat16),
        }
        if method not in bindings:
            raise NotImplementedError(
                f"method={method!r} not implemented (muonh/macro/sso)"
            )
        projection_cls, self.momentum_kind, msign_dtype = bindings[method]

        if method == "sso":
            self.projection = projection_cls(
                solver_tol=solver_tol, solver_max_iter=solver_iter
            )
        else:
            self.projection = projection_cls()

        # All three methods orthogonalize with PolarExpress; only the dtype differs.
        self.msign_fn = functools.partial(
            get_msign("polarexpress"), compute_dtype=msign_dtype
        )

        self.nesterov = nesterov
        if nesterov and self.momentum_kind != "heavy_ball":
            warnings.warn(
                f"nesterov=True has no effect with method={method!r} (EMA momentum); ignoring."
            )

        qkv_split = getattr(opt_config, "qkv_split", False)
        self._q_names = {"c_q"} if qkv_split else set()
        self._kv_names = {"c_k", "c_v"} if qkv_split else set()
        self._n_head = cfg.model.n_head
        self._n_kv_head = cfg.model.n_kv_head

        optim_groups = []
        for name, p in zip(names, params):
            heads = self._heads_for(name, p)
            d_out = p.shape[-2] // heads  # h==1: shape[-2]; h>1: head_dim
            d_in = p.shape[-1]
            radius = self.manifold.radius(d_out, d_in, c)
            optim_groups.append(
                {"params": [p], "name": name, "heads": heads, "radius": radius}
            )
        defaults = dict(lr=lr, weight_decay=weight_decay, momentum=momentum)
        super().__init__(optim_groups, defaults)

    def _heads_for(self, name, p):
        if p.ndim < 2:
            return 1
        if any(q in name for q in self._q_names):
            return self._n_head
        if any(kv in name for kv in self._kv_names):
            return self._n_kv_head
        return 1

    def _alignment_coeff(self, W) -> float:
        """Absolute update scale for update_alignment, applied to the raw (un-
        normalized) msign direction O ~= U V^T. That raw direction has
        ||O||_F ~= sqrt(min(d_out, d_in)) and RMS ~= 1/sqrt(max(d_out, d_in))
        regardless of the manifold, so per unit lr this pins:
          adam_rms -> RMS(update) ~= 0.2 (matches AdamW's update RMS)
          ngd_rms  -> ||update||_F ~= 1.0 (normalized gradient descent scale)
        W is head-split (heads share a shape), so a single scalar suffices."""
        d_out, d_in = W.shape[-2], W.shape[-1]
        if self.update_alignment == "adam_rms":
            return 0.2 * math.sqrt(max(d_out, d_in))
        return 1.0 / math.sqrt(min(d_out, d_in))  # ngd_rms

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            momentum = group["momentum"]
            heads = group["heads"]
            R = group["radius"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                # Localize before any matrix math: power iteration and bmm are
                # plain-tensor ops. The view aliases p.data's storage, so in-place
                # ops here write straight back to the parameter.
                p_local = _local_view(p.data)
                W = _split_heads(p_local, heads)
                g = _split_heads(_local_view(p.grad), heads)
                if len(state) == 0:
                    state["momentum_buffer"] = torch.zeros_like(g)
                    state["step"] = 0
                    self.manifold.init_state(W, state)
                # Checked separately from the block above so a checkpoint written
                # before this option existed still resumes.
                if self.kahan and "kahan_residue" not in state:
                    state["kahan_residue"] = torch.zeros_like(W)
                buf = state["momentum_buffer"]
                if self.momentum_kind == "heavy_ball":  # muonh
                    buf.mul_(momentum).add_(g)  # buf = momentum*buf + g
                    m = g.add(buf, alpha=momentum) if self.nesterov else buf
                else:  # ema (macro/sso)
                    buf.lerp_(g, 1 - momentum)  # buf = momentum*buf + (1-momentum)*g
                    m = buf
                # null: manifold-normalized direction, radius-scaled step (R). align:
                # raw msign direction (skip normalize), rescaled to an absolute target.
                O = self.projection.direction(
                    m, W, self.manifold, state, self.msign_fn,
                    normalize=self.update_alignment is None,
                )
                if weight_decay > 0:
                    W.mul_(1 - lr * weight_decay)
                coeff = R if self.update_alignment is None else self._alignment_coeff(W)
                if self.kahan:
                    residue = state["kahan_residue"]
                    # residue becomes the full requested increment: what the last
                    # steps failed to land, plus this step's own.
                    residue.add_(O, alpha=-lr * coeff)
                    landed = W.clone()
                    W.add_(residue)
                    # W - W_old is exact here (Sterbenz: the two are within a factor
                    # of two), so this recovers precisely the discarded remainder.
                    landed.neg_().add_(W)
                    residue.sub_(landed)
                    # The retraction is a multiply by 1 + O(lr^2), which below fp32
                    # is under half an ulp and applies as an exact no-op. Carry it as
                    # an increment so it lands once representable.
                    scale = self.manifold.retraction_scale(W, R, state)
                    residue.add_(((scale - 1.0) * W.float()).to(residue.dtype))
                else:
                    W.add_(O, alpha=-lr * coeff)
                    self.manifold.retract(W, R, state)
                if heads > 1:
                    p_local.copy_(_merge_heads(W, heads))
                state["step"] += 1
