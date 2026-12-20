# TitanPrecond

[![arXiv](https://img.shields.io/badge/arXiv-2605.04418-b31b1b.svg)](https://arxiv.org/abs/2605.04418)
[![Blog: BATH](https://img.shields.io/badge/Blog-BATH-1b76d2.svg)](https://infinity-stars.github.io/blogs/BATH)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**TitanPrecond** is a unified research codebase for matrix-preconditioned optimizers in LLM pre-training, built on [TorchTitan](https://github.com/pytorch/torchtitan) as an out-of-tree backbone (loaded via `--module`, with no TorchTitan fork or patches required).

## Included Works

TitanPrecond currently hosts two optimizer families and their corresponding research works:

1. **Manifold-Constrained Optimizers (`ManifoldOptimizer`: MACRO, MuonH, SSO)**
   - **Paper:** [Demystifying Manifold Constraints in LLM Pre-training](https://arxiv.org/abs/2605.04418) ([PDF](https://arxiv.org/pdf/2605.04418))
   - **Authors:** Kang An<sup>1</sup>, Jiaxiang Li<sup>2</sup>, Donald Goldfarb<sup>3</sup>, Shiqian Ma<sup>4</sup>
   - **Institutions:** <sup>1</sup>Rice University, <sup>2</sup>Virginia Tech, <sup>3</sup>Columbia University, <sup>4</sup>Johns Hopkins University
2. **Rotation-Based Optimizers (`RotationOptimizer`: BATH, SOAP, ARO + ZeRO-1)**
   - **Blog (Paper in Preparation):** [BATH: A Better Basis for Descent](https://infinity-stars.github.io/blogs/BATH)
   - **Authors:** Yuze Ge<sup>\*1</sup>, Kang An<sup>\*2</sup>, Yuxing Liu<sup>\*1</sup>, Shiqian Ma<sup>3</sup>, Tong Zhang<sup>1</sup>, Jiaxiang Li<sup>4</sup> (<sup>\*</sup>equal contribution)
   - **Institutions:** <sup>1</sup>UIUC, <sup>2</sup>Rice University, <sup>3</sup>Johns Hopkins University, <sup>4</sup>Virginia Tech

---

## Overview

- **Manifold Muon family (`ManifoldOptimizer`)**: Riemannian manifold-constrained matrix optimizers (**MACRO**, **MuonH**, **SSO**) over Frobenius (`frob`) and spectral (`spec`) balls, plus stock `torch.optim.Muon`, `NormalizedSGD`, and bf16 Kahan-compensated updates.
- **Rotation Preconditioned family (`RotationOptimizer`)**: Basis-rotated matrix optimizers (**BATH** / `soapbath`, **SOAP**, **ARO**) supporting `adam`, `lion`, and `signsgd` inner updates, paired with optional whole-parameter **ZeRO-1** state sharding across data-parallel workers.
- **Lightweight standalone core**: All optimizers and the distributor depend only on `torch` and `einops`, with TorchTitan kept as an optional extra (`[titan]`).

## Installation

Requires Python `>= 3.10` and a PyTorch build with `torch.optim.Muon` (tested with PyTorch `2.15.0.dev20260830+cu130`).

```bash
# Core library only (torch + einops)
pip install -e .

# Full installation with TorchTitan integration (pinned to commit 73759474)
pip install -e ".[titan]"
```

Download the shared `Qwen3-0.6B` tokenizer used by the C4 training configs:

```bash
bash scripts/download_assets.sh
```

To reuse a local tokenizer directory instead of `<repo>/assets/hf`, export `TITANPRECOND_HF_ASSETS=/path/to/assets/hf`.

## Quickstart

`scripts/train.py` launches TorchTitan on all visible GPUs by default (override with `--nproc`). Any extra flags are forwarded directly to TorchTitan.

```bash
# List all curated configs or preview the torchrun command
python scripts/train.py --list
python scripts/train.py llama3_192m_soap --dry-run --nproc 1

# Manifold Muon family (MACRO, MuonH, SSO, stock Muon)
python scripts/train.py qwen3_240m_macro
python scripts/train.py qwen3_240m_sso --optimizer.constraint_type spec --optimizer.solver_iter 25
python scripts/train.py qwen3_240m_macro --training.dtype bfloat16 --optimizer.kahan True

# Rotation Preconditioned family (BATH / soapbath, SOAP, ARO)
python scripts/train.py llama3_192m_soap --optimizer.rotation_frequency 2
python scripts/train.py llama3_192m_aro --optimizer.inner_optimizer_method lion --optimizer.vector_method adamw

# BATH (soapbath) with whole-parameter ZeRO-1 and checkpointing
python scripts/train.py llama3_192m_soapbath --nproc 4 \
  --optimizer.distributor_mode zero1 \
  --optimizer.rotation_frequency 2 \
  --checkpoint.enable --checkpoint.interval 3 \
  --dump_folder outputs/soapbath
```

## Available Configs

All 11 curated configs stream [C4 (`allenai/c4`)](https://huggingface.co/datasets/allenai/c4) with the `Qwen3-0.6B` tokenizer (12 layers, `dim=768`, 12 attention heads, 4 KV heads, separate `wq`/`wk`/`wv` projections, 84 hidden-layer matrices, tied embeddings):

- **Llama 3 192M** (`192,203,520` params; `head_dim=64`, `hidden_dim=2048`)
- **Qwen3 240M** (`239,392,512` params; `head_dim=128`, `hidden_dim=3072`)

| Optimizer | Description | Llama 3 192M | Qwen3 240M | Recipe |
| :--- | :--- | :--- | :--- | :--- |
| **Muon** | Unconstrained `torch.optim.Muon` baseline | `llama3_192m_muon` | `qwen3_240m_muon` | [`muon.yaml`](titanprecond/torchtitan_integration/configs/muon.yaml) |
| **MuonH** | Muon update with manifold retraction | `llama3_192m_muonh` | `qwen3_240m_muonh` | [`muonh.yaml`](titanprecond/torchtitan_integration/configs/muonh.yaml) |
| **MACRO** | Linear tangent projection + manifold retraction | `llama3_192m_macro` | `qwen3_240m_macro` | [`macro.yaml`](titanprecond/torchtitan_integration/configs/macro.yaml) |
| **SSO** | Bisection tangent solve + manifold retraction | `llama3_192m_sso` | `qwen3_240m_sso` | [`sso.yaml`](titanprecond/torchtitan_integration/configs/sso.yaml) |
| **SOAP** | Basis from Shampoo statistics | `llama3_192m_soap` | N/A | [`soap.yaml`](titanprecond/torchtitan_integration/configs/soap.yaml) |
| **BATH (`soapbath`)** | Basis from KL-Shampoo statistics and momentum | `llama3_192m_soapbath` | N/A | [`soapbath.yaml`](titanprecond/torchtitan_integration/configs/soapbath.yaml) |
| **ARO** | Basis from momentum orthogonalization | `llama3_192m_aro` | N/A | [`aro.yaml`](titanprecond/torchtitan_integration/configs/aro.yaml) |

Defaults run 10 steps (`warmup_steps=2`, `local_batch_size=4`, `seq_len=4096`). Rotation configs refresh their eigenbases every 100 steps by default; pass `--optimizer.rotation_frequency 2` to exercise basis refreshes in a short run.

### Parameter Split & Optimizer Compatibility

`TitanPrecondOptimizersContainer` routes 2D hidden-layer weights to the matrix optimizer and embeddings, `lm_head`, norms, and 1D parameters to the vector optimizer (deduplicating tied embeddings). `--optimizer.learning_rate` ties both groups together.

| Matrix Family | Allowed `vector.method` | Inner Update (`inner_optimizer.method`) | Matrix State Mode |
| :--- | :--- | :--- | :--- |
| `muon`, `muonh`, `macro`, `sso` | `adamw` (default), `nsgd` | N/A | `replicated` only |
| `soap`, `soapbath`, `aro` | `signsgd` (default), `adamw` | `adam`, `lion`, `signsgd` | `replicated` (default) or `zero1` |

Notes:
- Unsupported `(matrix, vector)` pairs (e.g., `soap` + `nsgd`) and cross-family `--optimizer.config_path` overrides are rejected before optimizer construction.
- `soapbath` and `aro` with inner `signsgd` require `inner_optimizer.beta1 > 0`. Rotation statistics and bases stay in `torch.float32` even under bf16 weights.
- For `muonh`, `macro`, and `sso`, the default constraint is `frob` (pass `--optimizer.constraint_type spec` for spectral norm, and `--training.dtype bfloat16 --optimizer.kahan True` for bf16 master weights). For stock `muon`, the container automatically guards against PyTorch's in-place bf16 Newton-Schulz buffer aliasing when `nesterov=False`.

## Distributed Training (ZeRO-1) & Checkpointing

- **Whole-parameter ZeRO-1 (`--optimizer.distributor_mode zero1`)**: Available for `soap`, `soapbath`, and `aro`. All ranks keep full replicated weights (`data_parallel_shard_degree=1`) and synchronized gradients; each rank owns and updates a balanced subset of whole matrices and exchanges updated weights via `all_gather_into_tensor`. Vector state stays replicated.
- **Checkpointing & resume**: Rotation configs use `RotationCheckpointManager` to save and validate bases, strides, moments, and per-matrix step counters; ZeRO-1 requires synchronous saves, identical worker topology, and matching ownership/layouts. Manifold/Muon configs use stock TorchTitan checkpointing (spectral runs also serialize their power-iteration RNG state).
- **Extending a completed run**: Pass the intended final horizon via `--lr_scheduler.total_steps` on both the initial and resumed launches so the cosine schedule stays continuous when `--training.steps` increases.

## Standalone Usage

Both optimizers run without TorchTitan (`pip install -e .`). In the example below, step 1 updates in the identity basis and step 2 refreshes the SOAP basis from Shampoo statistics before rotating the gradient:

```python
from types import SimpleNamespace as Config

import torch
from titanprecond import ManifoldOptimizer, RotationOptimizer
from titanprecond.optimizers.rotation import (
    AdamInnerOptimizer, ShampooEmaAccumulator, SOAPRotationProvider,
)

w = torch.nn.Parameter(torch.eye(4))
cfg = Config(
    optimizer=Config(method="macro", constraint_type="frob", radius_scale=1.0,
                     learning_rate=0.01, beta1=0.9, weight_decay=0.0),
    model=Config(n_head=None, n_kv_head=None),
)
manifold = ManifoldOptimizer([w], ["layer.weight"], cfg)

v = torch.nn.Parameter(torch.randn(4, 6))
rotation = RotationOptimizer(
    [v], lr=3e-4, weight_decay=0.1,
    accumulator=ShampooEmaAccumulator(beta2=0.995),
    rotation_provider=SOAPRotationProvider(config=Config(frequency=2)),
    inner_optimizer=AdamInnerOptimizer(config=Config(beta1=0.9, beta2=0.95)),
)

for _ in range(2):
    manifold.zero_grad()
    rotation.zero_grad()
    (w.sum() + v.square().mean()).backward()
    manifold.step()
    rotation.step()
```

To enable standalone ZeRO-1, pass `distributor_config=DistributorConfig(mode="zero1")` (from `titanprecond.distributed`), an explicit `process_group`, and `parameter_names={v: "layer.weight"}` to `RotationOptimizer`, and synchronize gradients across ranks before calling `step()`.

## Testing

Run the full unit and distributed regression suite from the repository root (CPU tests use Gloo and synthetic gradients; pass `--device cuda` on GPU hosts):

```bash
# Unit tests (algorithms, configs, validation, checkpointing)
python -m unittest discover -s tests -v

# 2-rank native replicated equivalence test
torchrun --standalone --nproc_per_node=2 tests/distributed_native.py --device cpu

# 4-rank replicated vs ZeRO-1 equivalence and cross-refresh resume test
torchrun --standalone --nproc_per_node=4 tests/distributed_rotation.py --device cpu
```

## Repository Structure

```text
titanprecond/
  common/                   Matrix sign (Newton-Schulz / PolarExpress) and power iteration
  distributed/              Whole-parameter ZeRO-1 ownership, buffers, and checkpoint helpers
  optimizers/
    manifold_muon/          Frobenius/spectral manifolds, tangent projections, and retractions
    rotation/               Second-order accumulators, rotation providers, and inner updates
    normalized_sgd.py       Row-wise / vector normalized SGD
    sign_sgd.py             SignSGD with momentum and decoupled weight decay
  torchtitan_integration/
    container.py            Unified OptimizersContainer and parameter routing
    checkpoint.py           RotationCheckpointManager and strict load planner
    config_registry.py      Llama 3 192M and Qwen3 240M C4 recipes
    configs/                Seven optimizer YAML configs
scripts/
  download_assets.sh        Download Qwen3-0.6B tokenizer assets
  train.py                  Multi-GPU torchrun launcher
tests/                      Unit and multi-rank distributed regression tests
```

## Citation

If you find this repository useful in your research, please cite the relevant work(s):

```bibtex
@article{an2026demystifying,
  title={Demystifying Manifold Constraints in LLM Pre-training},
  author={An, Kang and Li, Jiaxiang and Goldfarb, Donald and Ma, Shiqian},
  journal={arXiv preprint arXiv:2605.04418},
  year={2026}
}

@misc{ge2026bath,
  title={BATH: A Better Basis for Descent},
  author={Ge, Yuze and An, Kang and Liu, Yuxing and Ma, Shiqian and Zhang, Tong and Li, Jiaxiang},
  howpublished={\url{https://infinity-stars.github.io/blogs/BATH}},
  year={2026},
  note={Blog post; paper in preparation}
}
```

## Acknowledgements

This codebase builds on [TorchTitan](https://github.com/pytorch/torchtitan) for distributed LLM pretraining infrastructure. See [NOTICE](NOTICE) for attribution of the Newton-Schulz and PolarExpress orthogonalization coefficient schedules.

## License

This project is released under the [MIT License](LICENSE). See [NOTICE](NOTICE) for third-party attribution notices.
