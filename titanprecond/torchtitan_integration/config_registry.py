import os

from torchtitan.components.checkpoint import CheckpointManager
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.lr_scheduler import LRSchedulersContainer
from torchtitan.components.metrics import MetricsProcessor
from torchtitan.components.optimizer import default_adamw
from torchtitan.components.validate import Validator
from torchtitan.config import DebugConfig, TrainingConfig
from torchtitan.distributed.activation_checkpoint import SelectiveAC
from torchtitan.hf_datasets.text_datasets import HuggingFaceTextDataLoader
from torchtitan.models.common import CosSinRoPE, Embedding, Linear
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.qwen3 import (
    _build_qwen3_layers,
    _EMBEDDING_SKIP_INIT,
    _output_linear_init,
    _qwen3_norm,
    model_registry as qwen3_model_registry,
    qwen3_configs,
)
from torchtitan.models.qwen3.model import Qwen3Model
from torchtitan.protocols.model import ModelConfigConverter
from torchtitan.trainer import Trainer

from titanprecond.torchtitan_integration.container import MacroOptimizersContainer

_CONFIG_DIR = os.path.join(os.path.dirname(__file__), "configs")
# Tokenizer assets, laid out as torchtitan's ./assets/hf/<model>. Absolute so it
# resolves from any launch dir. Defaults to <repo>/assets/hf; an installed package
# has no repo root, so TITANPRECOND_HF_ASSETS overrides it. Populate with
# scripts/download_assets.sh -- these files are not distributed.
_HF_ASSETS_ROOT = os.environ.get(
    "TITANPRECOND_HF_ASSETS",
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "assets",
        "hf",
    ),
)
# The 240M model reuses the stock Qwen3 vocabulary, so it reuses that tokenizer.
_QWEN3_TOKENIZER_ASSETS = os.path.join(_HF_ASSETS_ROOT, "Qwen3-0.6B")

def _muon_template(
    base: Trainer.Config,
    *,
    steps: int = 100,
    dataset: str = "c4_test",
    hf_assets_path: str,
    global_batch_size: int = 1024,
    local_batch_size: int = 64,
    seq_len: int = 2048,
    max_norm: float = 1.0,
    warmup_steps: int = 10,
    decay_ratio: float | None = None,
    decay_type: str = "cosine",
    min_lr_factor: float = 0.02,
    log_freq: int = 1,
    val_enable: bool = False,
    val_freq: int = 50,
    val_steps: int = 20,
    seed: int | None = 42,
    deterministic: bool = False,
    optimizer_yaml: str = "macro.yaml",
    checkpoint_enable: bool = False,
    checkpoint_interval: int = 500,
    checkpoint_folder: str = "checkpoint",
) -> Trainer.Config:
    """Apply the muon+AdamW hybrid and a DDP training template to a base config.

    Base supplies model_spec / loss / dataloader; this fills training,
    lr_scheduler, validator, metrics, debug with explicit, editable values.
    gradient_accumulation is derived: GA = global_batch_size / (local_batch_size * dp).
    """
    base.optimizer = MacroOptimizersContainer.Config(
        config_path=os.path.join(_CONFIG_DIR, optimizer_yaml),
    )
    # Base configs carry a repo-relative tokenizer path (e.g. "./assets/hf/Qwen3-0.6B")
    # that would not resolve from the launch dir, so the caller passes an absolute one.
    base.hf_assets_path = hf_assets_path
    # DDP over all ranks: replicate across the full world, no FSDP sharding
    # (muon needs the full matrix on each rank). torchtitan allows only
    # data_parallel_shard_degree to be -1, so derive replicate from WORLD_SIZE
    # (torchrun always exports it; defaults to 1 for a single-process run).
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    base.parallelism.data_parallel_replicate_degree = world_size
    base.parallelism.data_parallel_shard_degree = 1
    base.checkpoint = CheckpointManager.Config(
        enable=checkpoint_enable,
        interval=checkpoint_interval,
        folder=checkpoint_folder,
        # Keep the FULL checkpoint (model + optimizer + lr + dataloader) even on
        # the final save, so resume restores muon/AdamW state, not just weights.
        last_save_model_only=False,
    )
    # c4 is streamed and tokenized per sample, so a single-threaded loader starves
    # the GPUs. Only the streaming IterableDataset shards across DataLoader workers
    # though; the map-style c4_test would duplicate samples, so keep that one
    # single-threaded.
    dl_num_workers = 8 if dataset == "c4" else 0
    base.dataloader = HuggingFaceTextDataLoader.Config(
        dataset=dataset,
        num_workers=dl_num_workers,
        pin_memory=True,
        prefetch_factor=4 if dl_num_workers else None,
        persistent_workers=bool(dl_num_workers),
    )
    base.training = TrainingConfig(
        steps=steps,
        global_batch_size=global_batch_size,
        local_batch_size=local_batch_size,
        seq_len=seq_len,
        max_norm=max_norm,
    )
    base.lr_scheduler = LRSchedulersContainer.Config(
        warmup_steps=warmup_steps,
        decay_ratio=decay_ratio,
        decay_type=decay_type,
        min_lr_factor=min_lr_factor,
    )
    base.metrics = MetricsProcessor.Config(log_freq=log_freq)
    base.validator = Validator.Config(
        enable=val_enable, freq=val_freq, steps=val_steps
    )
    base.debug = DebugConfig(seed=seed, deterministic=deterministic)
    return base


# --- Qwen3 dense flavors -------------------------------------------------------
# Registered from here rather than patched into torchtitan, reusing the stock
# _build_qwen3_layers so inits / GQA / qk_norm / rope match upstream. Every dense
# Qwen3 flavor has the same body and differs only in the five size numbers, so one
# factory reproduces all of them.
#
# fuse_qkv is a per-flavor axis, not a runtime knob: model_registry threads only
# attn_backend through to the flavor function, so a separate flavor is the only way
# to reach QKVLinear without editing upstream.


def _qwen3_dense(
    *,
    dim: int,
    n_layers: int,
    n_heads: int,
    n_kv_heads: int,
    hidden_dim: int,
    head_dim: int = 128,
    vocab_size: int = 151936,
    fuse_qkv: bool = True,
):
    """Build a dense-Qwen3 flavor function ``(attn_backend) -> Qwen3Model.Config``.

    ``fuse_qkv=True`` gives one fused ``wqkv`` per layer (FusedQKVLinear);
    ``False`` gives separate ``wq`` / ``wk`` / ``wv`` (QKVLinear). Both layouts
    share a state_dict format and initialize bit-identically, so they are
    interchangeable for checkpoints.
    """

    # Everything is constructed inside build() rather than captured: the returned
    # function may be called more than once, and the per-flavor Configs must not
    # be shared across models (make_gqa_config does dataclasses.replace on rope).
    def build(attn_backend: str) -> Qwen3Model.Config:
        return Qwen3Model.Config(
            vocab_size=vocab_size,
            dim=dim,
            norm=_qwen3_norm(dim),
            enable_weight_tying=True,
            tok_embeddings=Embedding.Config(
                num_embeddings=vocab_size,
                embedding_dim=dim,
                param_init=_EMBEDDING_SKIP_INIT,
            ),
            lm_head=Linear.Config(
                in_features=dim,
                out_features=vocab_size,
                param_init=_output_linear_init(dim),
            ),
            layers=_build_qwen3_layers(
                fuse_qkv=fuse_qkv,
                n_layers=n_layers,
                dim=dim,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                hidden_dim=hidden_dim,
                attn_backend=attn_backend,
                rope=CosSinRoPE.Config(
                    dim=head_dim,
                    max_seq_len=40960,
                    theta=1000000.0,
                ),
            ),
        )

    return build

# 240M: dim=768, 12 layers, GQA(12 heads / 4 KV, head_dim 128), hidden 3072.
#   -> total 239,392,512 params: 116.7M embedding (tied) + 122.7M non-embedding
#   -> optimizer split: 84 matrix tensors (7/layer: wq, wk, wv, wo, w1, w2, w3)
#      and 50 vector tensors (4/layer norms + final norm + the tied embedding)
_QWEN3_240M = dict(dim=768, n_layers=12, n_heads=12, n_kv_heads=4, hidden_dim=3072)

# Registering into torchtitan's qwen3_configs auto-wires parallelize_qwen3 /
# pipeline_llm / the state-dict adapter, exactly like the built-in sizes.
# fuse_qkv=False gives separate wq/wk/wv, so the matrix optimizer sees 7 tensors per
# layer instead of 5. Parameter count and initialization are unchanged -- only the
# optimizer's view of the model differs, and that is what the geometry acts on.
qwen3_configs.setdefault("qwen3_240m", _qwen3_dense(**_QWEN3_240M, fuse_qkv=False))


def _qwen3_trainer_base(
    flavor: str,
    *,
    local_batch_size: int,
    seq_len: int,
    converters: list[ModelConfigConverter.Config] | None = None,
) -> Trainer.Config:
    """Base Trainer.Config for a dense-Qwen3 flavor registered above.

    _muon_template overwrites optimizer, dataloader, training, lr_scheduler,
    metrics, validator, debug, checkpoint and parallelism, so the base only has to
    supply loss, model_spec and activation_checkpoint; the other fields are kept
    faithful to the stock recipe so the base stands on its own. model_spec is
    preserved by the template, so any converters attached here stay in effect.
    """
    model_spec = qwen3_model_registry(flavor, converters=converters)
    return Trainer.Config(
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model_spec),
            ),
        ),
        hf_assets_path=_QWEN3_TOKENIZER_ASSETS,
        metrics=MetricsProcessor.Config(log_freq=1),
        model_spec=model_spec,
        dataloader=HuggingFaceTextDataLoader.Config(dataset="c4"),
        optimizer=default_adamw(lr=3e-4),
        lr_scheduler=LRSchedulersContainer.Config(warmup_steps=2),
        training=TrainingConfig(
            local_batch_size=local_batch_size, seq_len=seq_len, steps=10
        ),
        checkpoint=CheckpointManager.Config(
            interval=500, last_save_model_only=False
        ),
        activation_checkpoint=SelectiveAC.Config(),
    )


def _qwen3_240m() -> Trainer.Config:
    return _qwen3_trainer_base("qwen3_240m", local_batch_size=4, seq_len=4096)


def _qwen3_240m_template(optimizer_yaml: str) -> Trainer.Config:
    """The shared 240M training recipe; only the optimizer YAML differs."""
    return _muon_template(
        _qwen3_240m(),
        steps=10,
        seq_len=4096,
        local_batch_size=4,
        global_batch_size=-1,
        warmup_steps=2,
        dataset="c4",
        hf_assets_path=_QWEN3_TOKENIZER_ASSETS,
        optimizer_yaml=optimizer_yaml,
    )


def qwen3_240m_muon() -> Trainer.Config:
    """Stock torch.optim.Muon on the matrix weights; no manifold constraint."""
    return _qwen3_240m_template("muon.yaml")


def qwen3_240m_macro() -> Trainer.Config:
    """MACRO. The manifold defaults to frob; pass --optimizer.constraint_type spec
    for the spectral ball."""
    return _qwen3_240m_template("macro.yaml")


def qwen3_240m_muonh() -> Trainer.Config:
    """MuonH: the Muon update with a Frobenius-manifold retraction."""
    return _qwen3_240m_template("muonh.yaml")


def qwen3_240m_sso() -> Trainer.Config:
    """SSO (Spectral Sphere Optimizer)."""
    return _qwen3_240m_template("sso.yaml")
