"""TorchTitan adapter for complete matrix weights and a separate vector optimizer."""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Annotated, Any

import torch
import torch.distributed as dist
import torch.nn as nn
import tyro
from omegaconf import DictConfig, OmegaConf
from torch.distributed.tensor import DTensor
from torchtitan.components.checkpoint_utils import canonical_fqn
from torchtitan.components.optimizer import OptimizersContainer
from torchtitan.tools.logging import logger

from titanprecond.distributed import DistributorConfig, local_tensor_view
from titanprecond.optimizers import (
    ManifoldOptimizer,
    NormalizedSGD,
    RotationOptimizer,
    SignSGDWithMomentum,
)
from titanprecond.optimizers.manifold_muon.manifold import SpectralManifold
from titanprecond.optimizers.manifold_muon.optimizer import _local_view
from titanprecond.optimizers.rotation import (
    AdamInnerOptimizer,
    ARORotationProvider,
    KLShampooEmaAccumulator,
    LionInnerOptimizer,
    ShampooEmaAccumulator,
    SignSGDInnerOptimizer,
    SOAPBATHRotationProvider,
    SOAPRotationProvider,
)
from titanprecond.optimizers.rotation.accumulators import SecondOrderAccumulator
from titanprecond.optimizers.rotation.basis_updates import validate_basis_execution
from titanprecond.optimizers.rotation.param_utils import classify_params
from titanprecond.torchtitan_integration.checkpoint import (
    _checkpoint_snapshot,
    _materialize_vector_state,
    _metadata_key,
    _replicated_snapshot,
    _stage_replicated_optimizer,
)

_ROTATIONS = {
    "soap": SOAPRotationProvider,
    "soapbath": SOAPBATHRotationProvider,
    "aro": ARORotationProvider,
}
_INNER = {
    "adam": AdamInnerOptimizer,
    "lion": LionInnerOptimizer,
    "signsgd": SignSGDInnerOptimizer,
}
_MANIFOLD = {"macro", "muonh", "sso"}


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
        raise ValueError(f"constraint_type must be 'spec' or 'frob', got {constraint_type!r}.")
    with torch.no_grad():
        w = _local_view(param)
        d_out, d_in = w.shape[-2], w.shape[-1]
        if constraint_type == "spec":
            R = radius_scale * math.sqrt(d_out / d_in)
            if not w.any():
                return
            # Top singular value by power iteration on the full local matrix.
            probe_rng = torch.Generator(device=w.device)
            probe_rng.manual_seed(_PROBE_SEED)
            v = torch.randn(d_in, 1, device=w.device, dtype=w.dtype, generator=probe_rng)
            v = v / (v.norm() + 1e-8)
            for _ in range(20):
                u = w @ v
                u = u / (u.norm() + 1e-8)
                v = w.transpose(-2, -1) @ u
                v = v / (v.norm() + 1e-8)
            sigma = (u.transpose(-2, -1) @ w @ v).squeeze()
            if sigma <= 0:
                # The initial right probe can lie in the null space. Retry
                # with a fresh left probe from the same private generator.
                SpectralManifold(generator=probe_rng).retract(w, R, {"u": u})
                return
            denom = sigma + 1e-8
        else:  # frob
            R = radius_scale * math.sqrt(d_out)
            denom = w.norm(p="fro") + 1e-8
        param.mul_(R / denom)


@dataclass
class ParamGroups:
    """Trainable params split by target optimizer. ``matrix_names`` is aligned
    with ``matrix``, which ManifoldOptimizer's constructor needs."""

    matrix: list[nn.Parameter]
    matrix_names: list[str]
    vector: list[nn.Parameter]


def _split_params(model: nn.Module, seen: dict[nn.Parameter, str] | None = None) -> ParamGroups:
    """Group the params by kind.

    The two groups must partition the trainable params:
    ``OptimizersContainer._validate_params`` compares id *sets*, so a param
    assigned twice would collapse there and pass unnoticed.
    """
    if seen is None:
        seen = {}
    groups = ParamGroups([], [], [])
    for name, p, kind in classify_params(model):
        if p in seen:
            if seen[p] != kind:
                raise ValueError(f"Conflicting matrix/vector routing for shared {name}")
            continue
        seen[p] = kind
        if kind == "vector":
            groups.vector.append(p)
        else:
            groups.matrix.append(p)
            groups.matrix_names.append(canonical_fqn(name))
    return groups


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
                    f"{section}_config": OmegaConf.to_container(values, resolve=True)
                    for section, values in cfg.items()
                    if section != "model"
                },
                allow_val_change=True,
            )
    except ImportError:
        return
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
        return original(grad.clone() if grad.dtype is torch.bfloat16 else grad, *args, **kwargs)

    muon_module._zeropower_via_newtonschulz = non_aliasing
    _muon_alias_patched = True
    logger.warning(
        "Protecting the bfloat16 Muon momentum buffer during Newton-Schulz normalization."
    )


def _resolve_torch_dtype(dtype: torch.dtype | str) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    if not isinstance(dtype, str):
        raise ValueError(f"Unsupported torch dtype: {dtype}.")
    dtype_name = dtype.removeprefix("torch.")
    value = getattr(torch, dtype_name, None)
    if isinstance(value, torch.dtype):
        return value
    raise ValueError(f"Unsupported torch dtype: {dtype}.")


def _build_accumulator(config: Any) -> SecondOrderAccumulator:
    method = config.accumulator.get("method", "shampoo_ema")
    if method == "shampoo_ema":
        return ShampooEmaAccumulator(
            beta2=float(config.accumulator.beta2),
            stat_dtype=_resolve_torch_dtype(
                config.accumulator.get("stat_dtype", torch.float32)
            ),
        )
    if method == "kl_shampoo_ema":
        return KLShampooEmaAccumulator(
            beta2=float(config.accumulator.beta2),
            stat_dtype=_resolve_torch_dtype(
                config.accumulator.get("stat_dtype", torch.float32)
            ),
            qr_frequency=config.accumulator.get("qr_frequency", 10),
            eigenvalue_init=float(config.accumulator.get("eigenvalue_init", 0.1)),
            epsilon=float(config.accumulator.get("epsilon", 1e-8)),
        )
    raise ValueError(f"Unsupported accumulator.method {method!r}.")


def _resolve_zero1_group(
    parameters: list[nn.Parameter],
    process_group: dist.ProcessGroup | None,
) -> dist.ProcessGroup:
    """Resolve named DP, or the complete DTensor mesh in a one-process world.

    TorchTitan still applies FSDP for mixed precision at WORLD_SIZE=1, where
    parameters use a size-one ``fsdp`` Shard axis without ``dp_replicate``.
    This special case uses the real WORLD group; it does not infer a DP group
    from a size-one subgroup in a larger distributed world.
    """
    if not dist.is_initialized():
        raise ValueError("zero1 requires an initialized explicit DP process group.")
    group = process_group
    single_process_world = dist.get_world_size() == 1
    for param in parameters:
        if not isinstance(param, DTensor):
            continue
        mesh = param.device_mesh
        if param.to_local().shape != param.shape or any(
            placement.is_partial() or (placement.is_shard() and mesh.size(axis) != 1)
            for axis, placement in enumerate(param.placements)
        ):
            raise ValueError(
                "zero1 requires complete replicated parameters; real Shard/Partial is unsupported."
            )
        if single_process_world:
            candidate = dist.group.WORLD
            if mesh.mesh.flatten().tolist() != dist.get_process_group_ranks(candidate):
                raise ValueError(
                    "A one-process zero1 DTensor mesh must contain exactly the WORLD rank."
                )
        elif "dp_replicate" not in (mesh.mesh_dim_names or ()):
            raise ValueError(
                "zero1 requires a named dp_replicate DTensor mesh or ordinary "
                "tensors with an explicit process_group."
            )
        else:
            candidate = mesh.get_group("dp_replicate")
        if group is None:
            group = candidate
        elif dist.get_process_group_ranks(candidate) != dist.get_process_group_ranks(group):
            raise ValueError(
                "All zero1 parameters must belong to the same explicit DP process group."
            )
    if group is None:
        raise ValueError(
            "zero1 with ordinary tensors requires process_group; WORLD is never inferred."
        )
    return group


def _validate_scalars(cfg: DictConfig) -> None:
    def finite(value: Any) -> bool:
        return type(value) in (int, float) and math.isfinite(value)

    for section in ("optimizer", "vector", "inner_optimizer", "accumulator"):
        options = cfg.get(section, {})
        for key in ("learning_rate", "weight_decay"):
            if key in options and (not finite(options[key]) or options[key] < 0):
                raise ValueError(f"{section}.{key} must be finite and non-negative")
        for key in (
            "eps",
            "epsilon",
            "radius_scale",
            "solver_tol",
            "update_scale",
            "eigenvalue_init",
        ):
            if key in options and (not finite(options[key]) or options[key] <= 0):
                raise ValueError(f"{section}.{key} must be finite and positive")
        for key in ("beta1", "beta2", "beta3", "momentum"):
            if key in options and not (finite(options[key]) and 0 <= options[key] < 1):
                raise ValueError(f"{section}.{key} must be in [0, 1)")
        betas = options.get("betas")
        if betas is not None and (
            not OmegaConf.is_list(betas)
            or len(betas) != 2
            or not all(finite(b) and 0 <= b < 1 for b in betas)
        ):
            raise ValueError(f"{section}.betas must contain two values in [0, 1)")
        for key in ("solver_iter", "ns_steps", "qr_frequency"):
            if key in options and (type(options[key]) is not int or options[key] <= 0):
                raise ValueError(f"{section}.{key} must be a positive integer")


def resolve_optimizer_config(config: TitanPrecondOptimizersContainer.Config) -> DictConfig:
    """Resolve all options and reject incompatible pairs before touching parameters."""
    if not config.config_path:
        raise ValueError("config_path must point to an optimizer YAML file")
    cfg = OmegaConf.load(config.config_path)
    opt = cfg.optimizer
    method = opt.method
    rotation = method in _ROTATIONS
    if not rotation and method not in _MANIFOLD and method != "muon":
        raise ValueError(f"Unsupported optimizer.method {method!r}")
    family = "rotation" if rotation else "native"
    if config.expected_family is not None and config.expected_family != family:
        raise ValueError(
            f"config_path selects {family} method {method!r}, but this builder requires the "
            f"{config.expected_family} optimizer family for its checkpoint manager."
        )

    cfg.setdefault("distributor", {})
    cfg.distributor.setdefault("mode", opt.get("distributor_mode", "replicated"))
    cfg.distributor.setdefault("validate_distributed_inputs", True)
    cfg.vector.setdefault("method", "adamw")
    overrides = {
        "learning_rate": "optimizer.learning_rate",
        "weight_decay": "optimizer.weight_decay",
        "vector_method": "vector.method",
        "vector_weight_decay": "vector.weight_decay",
        "distributor_mode": "distributor.mode",
        "validate_distributed_inputs": "distributor.validate_distributed_inputs",
    }
    if rotation:
        cfg.rotation.setdefault("basis_execution", "serial")
        overrides.update(
            inner_optimizer_method="inner_optimizer.method",
            beta1="inner_optimizer.beta1",
            beta2="inner_optimizer.beta2",
            beta3="inner_optimizer.beta3",
            rotation_frequency="rotation.frequency",
            rotation_frequency_schedule="rotation.frequency_schedule",
            rotation_basis_execution="rotation.basis_execution",
            rotation_dtype="rotation.rotation_dtype",
            matrix_decomposition="rotation.matrix_decomposition",
            residual_decomposition="rotation.residual_decomposition",
            rotation_decomposition="rotation.rotation_decomposition",
            accumulator_method="accumulator.method",
            accumulator_beta2="accumulator.beta2",
            accumulator_stat_dtype="accumulator.stat_dtype",
            accumulator_qr_frequency="accumulator.qr_frequency",
            accumulator_eigenvalue_init="accumulator.eigenvalue_init",
            accumulator_epsilon="accumulator.epsilon",
        )
    else:
        cfg.setdefault("model", {"n_head": None, "n_kv_head": None})
        overrides["momentum"] = "optimizer.momentum" if method == "muon" else "optimizer.beta1"
        for key in (
            "radius_scale",
            "constraint_type",
            "update_alignment",
            "kahan",
            "solver_iter",
        ):
            if method in _MANIFOLD:
                overrides[key] = f"optimizer.{key}"
            elif getattr(config, key) is not None:
                logger.warning("optimizer.%s has no effect for method=muon", key)

    for field, path in overrides.items():
        value = getattr(config, field)
        if value is not None:
            OmegaConf.update(cfg, path, value)
    cfg.vector.learning_rate = opt.learning_rate
    _validate_scalars(cfg)

    allowed = ("adamw", "signsgd") if rotation else ("adamw", "nsgd")
    if cfg.vector.method not in allowed:
        raise ValueError(
            f"vector.method={cfg.vector.method!r} is unsupported for {method}. "
            f"Choose one of {allowed}."
        )
    if cfg.distributor.mode not in ("replicated", "zero1"):
        raise ValueError(f"Invalid distributor_mode={cfg.distributor.mode!r}")
    if not rotation and cfg.distributor.mode != "replicated":
        raise ValueError(
            f"{method} requires replicated matrices. distributor_mode='zero1' is unsupported."
        )
    if method in _MANIFOLD and opt.constraint_type not in ("spec", "frob"):
        raise ValueError("optimizer.constraint_type must be 'spec' or 'frob'")
    if method in _MANIFOLD and opt.get("qkv_split", False):
        raise ValueError(
            "optimizer.qkv_split=True is not supported by TitanPrecondOptimizersContainer."
        )
    if rotation:
        inner = cfg.inner_optimizer
        if inner.get("betas") is not None and (
            config.beta1 is not None or config.beta2 is not None
        ):
            raise ValueError("Use scalar inner_optimizer.beta1 and beta2 to allow overrides")
        if cfg.accumulator.method != "kl_shampoo_ema" and any(
            value is not None
            for value in (
                config.accumulator_qr_frequency,
                config.accumulator_eigenvalue_init,
                config.accumulator_epsilon,
            )
        ):
            raise ValueError("Accumulator QR and eigenvalue options require kl_shampoo_ema")
        if inner.method not in _INNER:
            raise ValueError(f"Unsupported inner_optimizer.method={inner.method!r}")
        if method in ("aro", "soapbath") and inner.method == "signsgd" and inner.beta1 <= 0:
            raise ValueError(f"{method} with signsgd needs inner_optimizer.beta1 > 0")
        # Validate even when this rank has no matrices or the process group
        # has not been initialized. These components allocate no tensor state.
        validate_basis_execution(cfg.rotation.basis_execution)
        _build_accumulator(cfg)
        _ROTATIONS[method](config=cfg.rotation)
        _INNER[inner.method](config=inner)
        if cfg.vector.method == "signsgd":
            cfg.vector.setdefault("update_scale", 0.2)
    return cfg


def _build_vector_optimizer(
    params: list[nn.Parameter], cfg: DictConfig
) -> torch.optim.Optimizer:
    vector = cfg.vector
    common = dict(lr=vector.learning_rate, weight_decay=vector.weight_decay)
    if vector.method == "signsgd":
        return SignSGDWithMomentum(
            params,
            **common,
            beta1=vector.beta1,
            update_scale=vector.update_scale,
            nesterov=vector.get("nesterov", True),
        )
    if vector.method == "nsgd":
        return NormalizedSGD(
            params,
            **common,
            momentum=vector.betas[0],
            eps=vector.eps,
            update_scale=cfg.optimizer.get("radius_scale", 1.0),
        )
    rotation = cfg.optimizer.method in _ROTATIONS
    betas = (vector.beta1, vector.beta2) if rotation else tuple(vector.betas)
    return torch.optim.AdamW(
        params, **common, betas=betas, eps=vector.eps, foreach=True if rotation else None
    )


def _build_matrix_optimizer(
    groups: ParamGroups, cfg: DictConfig, process_group: dist.ProcessGroup | None
) -> torch.optim.Optimizer:
    opt = cfg.optimizer
    if opt.method in _ROTATIONS:
        return RotationOptimizer(
            groups.matrix,
            lr=opt.learning_rate,
            weight_decay=opt.weight_decay,
            accumulator=_build_accumulator(cfg),
            rotation_provider=_ROTATIONS[opt.method](config=cfg.rotation),
            inner_optimizer=_INNER[cfg.inner_optimizer.method](config=cfg.inner_optimizer),
            distributor_config=DistributorConfig(**cfg.distributor),
            process_group=process_group,
            parameter_names=dict(zip(groups.matrix, groups.matrix_names, strict=True)),
            basis_execution=cfg.rotation.basis_execution,
        )
    if opt.method == "muon":
        _patch_muon_bf16_aliasing()
        return torch.optim.Muon(
            groups.matrix,
            lr=opt.learning_rate,
            weight_decay=opt.weight_decay,
            momentum=opt.get("momentum", 0.95),
            nesterov=opt.get("nesterov", True),
            ns_steps=opt.get("ns_steps", 5),
            adjust_lr_fn=opt.get("adjust_lr_fn"),
        )
    for p in groups.matrix:
        _retract_to_manifold(p, opt.constraint_type, opt.radius_scale)
    return ManifoldOptimizer(groups.matrix, groups.matrix_names, cfg)


class TitanPrecondOptimizersContainer(OptimizersContainer):
    """Drive a matrix optimizer and a vector optimizer with a shared learning rate."""

    @dataclass(kw_only=True, slots=True)
    class Config(OptimizersContainer.Config):
        """Only non-None overrides replace values in the selected recipe."""

        config_path: str
        # Only the registry selects a checkpoint manager. A path override must
        # preserve that choice, and the CLI cannot override the family itself.
        expected_family: Annotated[str | None, tyro.conf.Suppress] = None
        learning_rate: float | None = None
        weight_decay: float | None = None
        vector_method: str | None = None
        vector_weight_decay: float | None = None
        # Muon and manifold methods
        momentum: float | None = None
        radius_scale: float | None = None
        constraint_type: str | None = None
        update_alignment: str | None = None
        kahan: bool | None = None
        solver_iter: int | None = None
        # Rotation methods
        distributor_mode: str | None = None
        validate_distributed_inputs: bool | None = None
        inner_optimizer_method: str | None = None
        beta1: float | None = None
        beta2: float | None = None
        beta3: float | None = None
        rotation_frequency: int | None = None
        rotation_frequency_schedule: str | None = None
        rotation_basis_execution: str | None = None
        rotation_dtype: str | None = None
        matrix_decomposition: str | None = None
        residual_decomposition: str | None = None
        rotation_decomposition: str | None = None
        accumulator_method: str | None = None
        accumulator_beta2: float | None = None
        accumulator_stat_dtype: str | None = None
        accumulator_qr_frequency: int | None = None
        accumulator_eigenvalue_init: float | None = None
        accumulator_epsilon: float | None = None

    def __init__(
        self,
        config: Config,
        *,
        model_parts: list[nn.Module],
        process_group: dist.ProcessGroup | None = None,
    ) -> None:
        cfg = resolve_optimizer_config(config)
        self.distributor_mode = cfg.distributor.mode
        self._rotation = cfg.optimizer.method in _ROTATIONS
        self.optimizers = []
        self.model_parts = model_parts
        seen = {}
        parts = [_split_params(model, seen) for model in model_parts]
        names = {}
        for model in model_parts:
            for name, param in model.named_parameters():
                if param.requires_grad:
                    names.setdefault(param, canonical_fqn(name))
        if len(set(names.values())) != len(names):
            raise ValueError("Distinct parameters have the same canonical FQN")
        if self.distributor_mode == "zero1":
            process_group = _resolve_zero1_group(list(names), process_group)
        self.distributor_process_group = process_group

        # Check every matrix before a manifold retraction changes any weights.
        for groups in parts:
            for param in groups.matrix:
                if param.ndim != 2:
                    raise ValueError("Matrix optimizers require two-dimensional weights")
                local_tensor_view(param)
        for groups in parts:
            if groups.matrix:
                self.optimizers.append(_build_matrix_optimizer(groups, cfg, process_group))
            if groups.vector:
                self.optimizers.append(_build_vector_optimizer(groups.vector, cfg))

        all_params = []
        for optimizer in self.optimizers:
            for group in optimizer.param_groups:
                group["param_names"] = [names[p] for p in group["params"]]
                all_params.extend(group["params"])
        self._validate_params(all_params)
        self._post_init(all_params)
        _log_optimizer_config_to_wandb(cfg)
        logger.info(
            "TitanPrecond: %d matrices (%s, %s), %d vectors (%s), lr=%s",
            sum(len(g.matrix) for g in parts),
            cfg.optimizer.method,
            self.distributor_mode,
            sum(len(g.vector) for g in parts),
            cfg.vector.method,
            cfg.optimizer.learning_rate,
        )

    def _prepare_native_checkpoint(self) -> None:
        # Suppress TorchTitan's dummy step without changing its flat checkpoint format.
        for opt in self.optimizers:
            if isinstance(opt, ManifoldOptimizer):
                opt.materialize_checkpoint_state()
            elif isinstance(opt, torch.optim.Muon):
                for group in opt.param_groups:
                    for p in group["params"]:
                        if not opt.state[p]:
                            opt.state[p]["momentum_buffer"] = torch.zeros_like(p)
            else:
                _materialize_vector_state(opt)

    def state_dict(self) -> dict[str, Any]:
        if not self._rotation:
            self._prepare_native_checkpoint()
            return super().state_dict()
        result = {}
        zero1 = self.distributor_mode == "zero1"
        for optim in self.optimizers:
            if zero1 and isinstance(optim, RotationOptimizer):
                name = optim.param_groups[0]["param_names"][0]
                result[f"rotation_optimizer.{name}"] = _checkpoint_snapshot(
                    optim.distributed_state_dict()
                )
            else:
                # ZeRO-1 stores vectors in TorchTitan's original flat format.
                result.update(_replicated_snapshot(optim, include_metadata=not zero1))
        return result

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if not self._rotation:
            self._prepare_native_checkpoint()
            return super().load_state_dict(state_dict)
        remaining = state_dict.copy()
        zero1 = self.distributor_mode == "zero1"
        if not zero1 and any(_metadata_key(opt) not in remaining for opt in self.optimizers):
            raise ValueError("Incomplete replicated checkpoint metadata")
        staged = []
        try:
            for optim in self.optimizers:
                if zero1 and isinstance(optim, RotationOptimizer):
                    name = optim.param_groups[0]["param_names"][0]
                    key = f"rotation_optimizer.{name}"
                    staged.append(optim.stage_distributed_state_dict(remaining.pop(key)))
                else:
                    staged.append(
                        _stage_replicated_optimizer(optim, remaining, zero1_vector=zero1)
                    )
        except (KeyError, TypeError) as exc:
            raise ValueError(
                f"Invalid {self.distributor_mode} optimizer checkpoint: {exc}"
            ) from exc
        if remaining:
            raise ValueError(f"Unexpected optimizer checkpoint keys: {list(remaining)}")
        # A scheduler can change the current rate independently of its initial
        # value. Each must agree across every matrix and vector group.
        groups = [group for replacement in staged for group in replacement["param_groups"]]
        for key in ("lr", "initial_lr"):
            if len({group.get(key) for group in groups}) > 1:
                raise ValueError(f"Inconsistent tied checkpoint {key} across optimizer groups")
        for optim, replacement in zip(self.optimizers, staged, strict=True):
            optim.__setstate__(replacement)


MacroOptimizersContainer = TitanPrecondOptimizersContainer
