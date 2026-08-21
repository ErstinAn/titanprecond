"""OptimizersContainer that runs the MACRO Muon optimizer on 2-D matrix weights
and a vector optimizer (AdamW or NSGD) on all vector params (embeddings,
lm_head, norms, 1-D)."""

import functools
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from omegaconf import OmegaConf
from titanprecond.optimizers.manifold_muon.optimizer import _local_view, ManifoldOptimizer
from titanprecond.optimizers.normalized_sgd import NormalizedSGD
from torchtitan.components.checkpoint_utils import canonical_fqn
from torchtitan.components.optimizer import OptimizersContainer
from torchtitan.tools.logging import logger

# Fixed seed for the probe RNG, kept off the global stream so group membership
# does not shift it and every rank draws the same probe.
_PROBE_SEED = 0


def _retract_to_manifold(
    param: nn.Parameter, constraint_type: str, radius_scale: float
    ) -> None:
    """Project a 2-D weight onto the manifold so training starts on it.

    The radii match ManifoldOptimizer's: spec c*sqrt(d_out/d_in),
    frob c*sqrt(d_out).
    """
    if constraint_type not in ("spec", "frob"):
        raise ValueError(
            f"constraint_type must be 'spec' or 'frob', got {constraint_type!r}."
        )
    with torch.no_grad():
        w = _local_view(param)
        d_out, d_in = w.shape[-2], w.shape[-1]
        if constraint_type == "spec":
            R = radius_scale * math.sqrt(d_out / d_in)
            # Top singular value by power iteration on the full local matrix.
            probe_rng = torch.Generator(device=w.device)
            probe_rng.manual_seed(_PROBE_SEED)
            v = torch.randn(
                d_in, 1, device=w.device, dtype=w.dtype, generator=probe_rng
            )
            v = v / (v.norm() + 1e-8)
            for _ in range(20):
                u = w @ v
                u = u / (u.norm() + 1e-8)
                v = w.transpose(-2, -1) @ u
                v = v / (v.norm() + 1e-8)
            denom = (u.transpose(-2, -1) @ w @ v).squeeze() + 1e-8
        else:  # frob
            R = radius_scale * math.sqrt(d_out)
            denom = w.norm(p="fro") + 1e-8
        param.mul_(R / denom)


def classify_params(model: nn.Module) -> list[tuple[str, nn.Parameter, str]]:
    """Split trainable params into "matrix" and "vector" kinds.

    Vector: tok_embeddings, lm_head, norm, and any 1-D param inside the layers.
    Matrix: everything else, i.e. the 2-D layer weights.

    Returns (fqn, param, kind) in ``named_parameters`` order.
    """
    vector_ids: set[int] = set()
    for attr in ("tok_embeddings", "lm_head", "norm"):
        module = getattr(model, attr, None)
        if module is not None:
            for p in module.parameters():
                vector_ids.add(id(p))
    if hasattr(model, "layers"):
        for p in model.layers.parameters():
            if p.dim() < 2:
                vector_ids.add(id(p))

    result: list[tuple[str, nn.Parameter, str]] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        result.append((name, p, "vector" if id(p) in vector_ids else "matrix"))
    return result


@dataclass
class ParamGroups:
    """Trainable params split by target optimizer. ``matrix_names`` is aligned
    with ``matrix``, which ManifoldOptimizer's constructor needs."""

    matrix: list[nn.Parameter]
    matrix_names: list[str]
    vector: list[nn.Parameter]


def _split_params(model: nn.Module) -> ParamGroups:
    """Group the params by kind.

    The two groups must partition the trainable params:
    ``OptimizersContainer._validate_params`` compares id *sets*, so a param
    assigned twice would collapse there and pass unnoticed.
    """
    groups = ParamGroups([], [], [])
    for name, p, kind in classify_params(model):
        if kind == "vector":
            groups.vector.append(p)
        else:
            groups.matrix.append(p)
            groups.matrix_names.append(name)
    return groups


def _build_vector_optimizer(
    params: list[nn.Parameter], cfg, *, update_scale: float
    ) -> torch.optim.Optimizer:
    """Build the vector-group optimizer selected by ``cfg.vector.method``.

    ``update_scale`` is the matrix optimizer's radius_scale, passed through so
    NSGD lands on the same update-RMS law (lr * radius_scale / sqrt(fan_in)) as
    the matrix group. AdamW ignores it.
    """
    method = cfg.vector.get("method", "adamw")
    if method == "adamw":
        return torch.optim.AdamW(
            params,
            lr=cfg.vector.learning_rate,
            betas=tuple(cfg.vector.betas),
            eps=cfg.vector.eps,
            weight_decay=cfg.vector.weight_decay,
        )
    if method == "nsgd":
        # betas[0] is the EMA coefficient on the gradient, which is what NSGD's
        # momentum means, so it is reused rather than duplicated. betas[1] is unused.
        return NormalizedSGD(
            params,
            lr=cfg.vector.learning_rate,
            momentum=cfg.vector.betas[0],
            update_scale=update_scale,
            weight_decay=cfg.vector.weight_decay,
            eps=cfg.vector.eps,
        )
    raise ValueError(f"vector.method must be 'adamw' or 'nsgd', got {method!r}.")


def _log_optimizer_config_to_wandb(cfg) -> None:
    """Push the resolved optimizer + vector config to the active wandb run.

    torchtitan serializes the job config for wandb before the optimizer is built,
    so wandb would otherwise record only ``config_path``, not the YAML's contents.
    Best-effort: a no-op when wandb is absent or disabled.
    """
    try:
        import wandb

        if wandb.run is not None:
            wandb.run.config.update(
                {
                    "optimizer_config": OmegaConf.to_container(
                        cfg.optimizer, resolve=True
                    ),
                    "vector_config": OmegaConf.to_container(cfg.vector, resolve=True),
                },
                allow_val_change=True,
            )
    except Exception as e:  # logging must never break training
        logger.warning(f"Failed to log optimizer config to wandb: {e}")


_muon_alias_patched = False


def _patch_muon_bf16_aliasing() -> None:
    """Stop torch.optim.Muon from destroying its own momentum buffer in bfloat16.

    Upstream ``_zeropower_via_newtonschulz`` does ``grad.bfloat16()``, which returns
    *self* for an already-bf16 tensor, then normalizes it with an in-place ``div_``.
    On the ``nesterov=False`` path the caller passes the momentum buffer itself, so
    the buffer is rescaled to unit norm every step: the EMA never accumulates and the
    update stops tracking new gradients. fp32 is safe -- there ``.bfloat16()`` copies.

    The helper is resolved as a module global at call time, so replacing the module
    attribute covers every dispatch.
    """
    global _muon_alias_patched
    if _muon_alias_patched:
        return
    from torch.optim import _muon as muon_module

    original = muon_module._zeropower_via_newtonschulz

    @functools.wraps(original)
    def non_aliasing(grad, *args, **kwargs):
        return original(
            grad.clone() if grad.dtype is torch.bfloat16 else grad, *args, **kwargs
        )

    muon_module._zeropower_via_newtonschulz = non_aliasing
    _muon_alias_patched = True
    logger.warning(
        "Patched torch.optim.Muon's Newton-Schulz helper: it aliases and overwrites "
        "the momentum buffer when params are bfloat16 and nesterov=False. Any bf16 "
        "Muon result produced before this patch is invalid."
    )


class MacroOptimizersContainer(OptimizersContainer):
    """Runs muon on 2-D matrix weights and AdamW or NSGD on vector params.

    Independent optimizers share one container: the inherited step() / zero_grad()
    drive all of them. Hyperparameters come from the YAML at ``config_path``.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(OptimizersContainer.Config):
        """Every field except ``config_path`` overrides the corresponding YAML value
        and is tyro-overridable as ``--optimizer.<name>``; ``None`` keeps the YAML
        value. Fields marked "manifold only" have no effect for ``method=muon``."""

        config_path: str
        """Absolute path to the optimizer YAML (optimizer + vector sections)."""

        learning_rate: float | None = None
        """Matrix-optimizer learning rate. The vector LR is always tied to it, so
        this one knob sets both."""

        momentum: float | None = None
        """Matrix-optimizer momentum (muon) / beta1 (manifold methods)."""

        radius_scale: float | None = None
        """Manifold radius multiplier. Manifold only."""

        constraint_type: str | None = None
        """Which manifold to constrain to: ``spec`` (sigma_max = radius_scale *
        sqrt(d_out/d_in)) or ``frob`` (||W||_F = radius_scale * sqrt(d_out)).
        Manifold only."""

        weight_decay: float | None = None
        """Matrix-optimizer weight decay. The vector group keeps its YAML value."""

        update_alignment: str | None = None
        """Update-scale mode: ``null`` | ``adam_rms`` | ``ngd_rms``. Independent of
        radius_scale (the retraction is unchanged). Note that the learning rate does
        not transfer between modes. Manifold only."""

        kahan: bool | None = None
        """Kahan compensated summation: carry the sub-ulp remainder of each write
        into the next step. Only matters under bf16 master weights, where
        round-to-nearest otherwise discards updates below half an ulp. Manifold only."""

        solver_iter: int | None = None
        """Max iterations for SSO's bisection solver. The spec recipe needs 25 where
        frob needs 8, so a spec run must pass it. SSO only."""

        vector_method: str | None = None
        """Vector-group optimizer: ``adamw`` | ``nsgd``. NSGD derives its momentum and
        update scale from existing fields, so flipping this needs no other change."""

        vector_weight_decay: float | None = None
        """Vector-group weight decay. Retune it when changing vector_method: decay
        moves a param by lr*wd*||p|| either way, but AdamW's step grows with
        sqrt(numel) while NSGD's has fixed length, so the same wd is sqrt(numel) times
        stronger relative to an NSGD step."""

        # nesterov has intentionally no override knob: it flows straight from the
        # YAML, like adjust_lr_fn and ns_steps. A Config field with a default would
        # silently clobber the YAML on any run that did not set it explicitly.

    def __init__(self, config: Config, *, model_parts: list[nn.Module]) -> None:
        if not config.config_path:
            raise ValueError(
                "MacroOptimizersContainer requires config.config_path "
                "(path to the optimizer YAML)."
            )

        cfg = OmegaConf.load(config.config_path)
        # ManifoldOptimizer reads cfg.model.n_head/n_kv_head (only when qkv_split is
        # on); inject placeholders so the YAML need not carry a model section.
        cfg.model = {"n_head": None, "n_kv_head": None}

        # Write the CLI overrides back onto cfg so the values we build with, and log,
        # are the resolved ones.
        if config.learning_rate is not None:
            cfg.optimizer.learning_rate = float(config.learning_rate)
        if config.momentum is not None:
            if cfg.optimizer.method == "muon":
                cfg.optimizer.momentum = float(config.momentum)
            else:
                cfg.optimizer.beta1 = float(config.momentum)
        if config.radius_scale is not None:
            if cfg.optimizer.method == "muon":
                logger.warning(
                    "optimizer.radius_scale has no effect for method=muon; ignoring."
                )
            else:
                cfg.optimizer.radius_scale = float(config.radius_scale)
        # Applied before the retraction and ManifoldOptimizer are built below; both
        # read this same cfg.
        if config.constraint_type is not None:
            if cfg.optimizer.method == "muon":
                logger.warning(
                    "optimizer.constraint_type has no effect for method=muon; ignoring."
                )
            elif config.constraint_type not in ("spec", "frob"):
                raise ValueError(
                    "optimizer.constraint_type must be 'spec' or 'frob', got "
                    f"{config.constraint_type!r}."
                )
            else:
                cfg.optimizer.constraint_type = config.constraint_type
        if config.weight_decay is not None:
            cfg.optimizer.weight_decay = float(config.weight_decay)
        if config.update_alignment is not None:
            if cfg.optimizer.method == "muon":
                logger.warning(
                    "optimizer.update_alignment has no effect for method=muon; ignoring."
                )
            else:
                cfg.optimizer.update_alignment = config.update_alignment
        if config.kahan is not None:
            if cfg.optimizer.method == "muon":
                logger.warning(
                    "optimizer.kahan has no effect for method=muon; ignoring."
                )
            else:
                cfg.optimizer.kahan = bool(config.kahan)
        if config.solver_iter is not None:
            cfg.optimizer.solver_iter = int(config.solver_iter)
        if config.vector_method is not None:
            cfg.vector.method = config.vector_method
        if config.vector_weight_decay is not None:
            cfg.vector.weight_decay = float(config.vector_weight_decay)
        # The vector LR always tracks the matrix LR. Under NSGD this tie is what puts
        # both groups on one update-RMS law, so do not decouple it without redoing
        # that alignment.
        cfg.vector.learning_rate = cfg.optimizer.learning_rate

        # wandb.init already ran and captured only this Config's fields, so push the
        # resolved optimizer/vector config too.
        _log_optimizer_config_to_wandb(cfg)

        self.optimizers = []
        self.model_parts = model_parts
        all_params: list[nn.Parameter] = []
        num_matrix = 0
        num_vector = 0
        method = cfg.optimizer.method
        constraint_type = getattr(cfg.optimizer, "constraint_type", None)
        radius_scale = getattr(cfg.optimizer, "radius_scale", 1.0)
        vector_method = cfg.vector.get("method", "adamw")
        if method == "muon":
            _patch_muon_bf16_aliasing()
        muon_kwargs = (
            dict(
                lr=cfg.optimizer.learning_rate,
                weight_decay=cfg.optimizer.weight_decay,
                momentum=cfg.optimizer.get("momentum", 0.95),
                nesterov=cfg.optimizer.get("nesterov", True),
                ns_steps=cfg.optimizer.get("ns_steps", 5),
                adjust_lr_fn=cfg.optimizer.get("adjust_lr_fn", None),
            )
            if method == "muon"
            else None
        )
        for model in model_parts:
            groups = _split_params(model)
            num_matrix += len(groups.matrix)
            num_vector += len(groups.vector)
            if groups.matrix:
                if method == "muon":
                    # Stock Muon: plain params, no retraction. Runs on Replicate
                    # DTensors natively.
                    self.optimizers.append(
                        torch.optim.Muon(groups.matrix, **muon_kwargs)
                    )
                else:
                    # Manifold variants start on-manifold before the first step.
                    if constraint_type is not None:
                        for p in groups.matrix:
                            _retract_to_manifold(p, constraint_type, radius_scale)
                    self.optimizers.append(
                        ManifoldOptimizer(groups.matrix, groups.matrix_names, cfg)
                    )
            if groups.vector:
                self.optimizers.append(
                    _build_vector_optimizer(
                        groups.vector, cfg, update_scale=radius_scale
                    )
                )
            all_params.extend(groups.matrix + groups.vector)
        # The manifold comes from a flag, not the YAML filename, so log it: a run that
        # forgets --optimizer.constraint_type silently gets the YAML default.
        manifold_desc = (
            ""
            if method == "muon"
            else f"[{constraint_type}, radius_scale={radius_scale}] "
        )
        # NSGD's momentum and update_scale are derived from other fields, so the
        # YAML's vector block alone does not say what a run actually used.
        vector_desc = (
            f"AdamW (lr={cfg.vector.learning_rate}, betas={tuple(cfg.vector.betas)})"
            if vector_method == "adamw"
            else (
                f"NSGD (lr={cfg.vector.learning_rate}, "
                f"momentum={cfg.vector.betas[0]}, update_scale={radius_scale})"
            )
        )
        logger.info(
            f"MacroOptimizersContainer: {num_matrix} matrix tensors -> "
            f"{cfg.optimizer.method} {manifold_desc}(lr={cfg.optimizer.learning_rate}, "
            f"momentum/beta1={cfg.optimizer.get('momentum', cfg.optimizer.get('beta1', None))}), "
            f"{num_vector} vector tensors -> {vector_desc}"
        )
        # DCP re-keys optimizer state by FQN and needs "param_names" on every group,
        # aligned with "params". Muon uses a singular "name" and AdamW has none, so
        # inject them uniformly.
        id_to_fqn: dict[int, str] = {}
        for model in model_parts:
            for name, p in model.named_parameters():
                if p.requires_grad:
                    id_to_fqn[id(p)] = canonical_fqn(name)
        for opt in self.optimizers:
            for group in opt.param_groups:
                group["param_names"] = [id_to_fqn[id(p)] for p in group["params"]]
        self._validate_params(all_params)
        self._post_init(all_params)
