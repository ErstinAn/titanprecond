import os

from torchtitan.components.checkpoint import CheckpointManager
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.lr_scheduler import LRSchedulersContainer
from torchtitan.components.metrics import MetricsProcessor
from torchtitan.components.validate import Validator
from torchtitan.config import DebugConfig, TrainingConfig
from torchtitan.distributed.activation_checkpoint import SelectiveAC
from torchtitan.hf_datasets.text_datasets import HuggingFaceTextDataLoader
from torchtitan.models.common import ComplexRoPE, CosSinRoPE, Embedding, Linear, RMSNorm
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.llama3 import _EMBEDDING_SKIP_INIT as _LLAMA_EMBEDDING_SKIP_INIT
from torchtitan.models.llama3 import _NORM_INIT as _LLAMA_NORM_INIT
from torchtitan.models.llama3 import (
    _build_llama3_layers,
    llama3_configs,
)
from torchtitan.models.llama3 import _output_linear_init as _llama_output_init
from torchtitan.models.llama3 import model_registry as llama3_model_registry
from torchtitan.models.llama3.model import Llama3Model
from torchtitan.models.qwen3 import (
    _EMBEDDING_SKIP_INIT,
    _build_qwen3_layers,
    _output_linear_init,
    _qwen3_norm,
    qwen3_configs,
)
from torchtitan.models.qwen3 import model_registry as qwen3_model_registry
from torchtitan.models.qwen3.model import Qwen3Model
from torchtitan.protocols.model_spec import ModelSpec
from torchtitan.trainer import Trainer

from titanprecond.torchtitan_integration import (
    RotationCheckpointManager,
    TitanPrecondOptimizersContainer,
)
from titanprecond.torchtitan_integration.container import _ROTATIONS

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
# Both models use the same vocabulary and tied token embeddings.
_QWEN3_TOKENIZER_ASSETS = os.path.join(_HF_ASSETS_ROOT, "Qwen3-0.6B")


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


def _llama3_192m(attn_backend: str) -> Llama3Model.Config:
    """Twelve layers, separate attention projections and a shared embedding."""
    dim, vocab_size = 768, 151936
    return Llama3Model.Config(
        vocab_size=vocab_size,
        dim=dim,
        norm=RMSNorm.Config(normalized_shape=dim, param_init=_LLAMA_NORM_INIT),
        enable_weight_tying=True,
        tok_embeddings=Embedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            param_init=_LLAMA_EMBEDDING_SKIP_INIT,
        ),
        lm_head=Linear.Config(
            in_features=dim, out_features=vocab_size, param_init=_llama_output_init(dim)
        ),
        layers=_build_llama3_layers(
            fuse_qkv=False,
            n_layers=12,
            dim=dim,
            n_heads=12,
            n_kv_heads=4,
            hidden_dim=2048,
            attn_backend=attn_backend,
            rope=ComplexRoPE.Config(dim=64, max_seq_len=40960, theta=500000),
        ),
    )


llama3_configs.setdefault("llama3_192m", _llama3_192m)


def _c4_config(model_spec: ModelSpec, method: str) -> Trainer.Config:
    """Use the original Qwen3 training settings for both model families."""
    checkpoint = RotationCheckpointManager if method in _ROTATIONS else CheckpointManager
    cfg = Trainer.Config(
        model_spec=model_spec,
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(global_vocab_size=decoder_vocab_size(model_spec))
        ),
        hf_assets_path=_QWEN3_TOKENIZER_ASSETS,
        optimizer=TitanPrecondOptimizersContainer.Config(
            config_path=os.path.join(_CONFIG_DIR, f"{method}.yaml"),
            expected_family="rotation" if method in _ROTATIONS else "native",
        ),
        training=TrainingConfig(
            steps=10, global_batch_size=-1, local_batch_size=4, seq_len=4096, max_norm=1.0
        ),
        dataloader=HuggingFaceTextDataLoader.Config(
            dataset="c4",
            num_workers=8,
            pin_memory=True,
            prefetch_factor=4,
            persistent_workers=True,
        ),
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=2, decay_ratio=None, decay_type="cosine", min_lr_factor=0.02
        ),
        checkpoint=checkpoint.Config(
            enable=False, interval=500, folder="checkpoint", last_save_model_only=False
        ),
        activation_checkpoint=SelectiveAC.Config(),
        metrics=MetricsProcessor.Config(log_freq=1),
        validator=Validator.Config(enable=False, freq=50, steps=20),
        debug=DebugConfig(seed=42, deterministic=False),
    )
    cfg.parallelism.data_parallel_replicate_degree = int(os.environ.get("WORLD_SIZE", "1"))
    cfg.parallelism.data_parallel_shard_degree = 1
    return cfg


def qwen3_240m_muon() -> Trainer.Config:
    return _c4_config(qwen3_model_registry("qwen3_240m"), "muon")


def qwen3_240m_macro() -> Trainer.Config:
    return _c4_config(qwen3_model_registry("qwen3_240m"), "macro")


def qwen3_240m_muonh() -> Trainer.Config:
    return _c4_config(qwen3_model_registry("qwen3_240m"), "muonh")


def qwen3_240m_sso() -> Trainer.Config:
    return _c4_config(qwen3_model_registry("qwen3_240m"), "sso")


def llama3_192m_muon() -> Trainer.Config:
    return _c4_config(llama3_model_registry("llama3_192m"), "muon")


def llama3_192m_macro() -> Trainer.Config:
    return _c4_config(llama3_model_registry("llama3_192m"), "macro")


def llama3_192m_muonh() -> Trainer.Config:
    return _c4_config(llama3_model_registry("llama3_192m"), "muonh")


def llama3_192m_sso() -> Trainer.Config:
    return _c4_config(llama3_model_registry("llama3_192m"), "sso")


def llama3_192m_soap() -> Trainer.Config:
    return _c4_config(llama3_model_registry("llama3_192m"), "soap")


def llama3_192m_soapbath() -> Trainer.Config:
    return _c4_config(llama3_model_registry("llama3_192m"), "soapbath")


def llama3_192m_aro() -> Trainer.Config:
    return _c4_config(llama3_model_registry("llama3_192m"), "aro")
