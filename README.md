# TitanPrecond

Matrix / preconditioned optimizers of the Muon family, plus a
[torchtitan](https://github.com/pytorch/torchtitan) integration for LLM
pretraining research.

This repository was formerly named `Manifold_Muon`. The current `main` branch is
a full refactor; the pre-refactor implementation remains available on the
`legacy/manifold-muon` branch and at the `pre-titanprecond-refactor` tag.

The core library depends only on `torch` and `einops`. The torchtitan
integration is an optional extra and lives out-of-tree: it subclasses
torchtitan's `OptimizersContainer` and plugs in through torchtitan's `--module`
hook, so **no torchtitan source is forked or patched**.

## What is in here

### `ManifoldOptimizer` -- one optimizer, three axes

Rather than one class per published method, the matrix optimizer is factored
into independent axes that can be combined freely:

| Axis | Config key | Values |
| --- | --- | --- |
| Constraint (manifold) | `constraint_type` | `frob` (Frobenius ball), `spec` (spectral ball) |
| Tangent projection | `method` | `muonh` (none), `macro` (linear), `sso` (bisection solve) |
| Orthogonalization | msign backend | `newton_schulz`, `polar_express` |
| Update alignment | `update_alignment` | `null`, `adam_rms`, `ngd_rms` |

The named methods are just points in that space:

- **MuonH** -- Muon update with a manifold retraction, no tangent projection.
- **MACRO** -- Riemannian spectral/Frobenius SGD; linear tangent projection, EMA momentum.
- **SSO** (Spectral Sphere Optimizer) -- bisection tangent solve, EMA momentum.

`update_alignment` is not transferable across settings: `adam_rms` steps are
substantially larger than `null` at the same learning rate, so a learning rate
tuned under one setting will not carry over to the other.

### Other optimizers

- `NormalizedSGD` -- normalized SGD, selectable as the vector-parameter optimizer
  with `vector.method: nsgd`.
- Plain `torch.optim.Muon` -- what `muon.yaml` runs on the matrix weights, with no
  manifold constraint. The unconstrained baseline the manifold methods compare to.

### Parameter split

The container splits trainable parameters into two groups and gives each its own
optimizer:

- **matrix** (2-D transformer weights) -> `ManifoldOptimizer`, or plain
  `torch.optim.Muon` under `muon.yaml`
- **vector** (embeddings, `lm_head`, norms, all 1-D) -> AdamW or `NormalizedSGD`

The vector learning rate is always tied to the matrix one, so a single knob moves
both.

### bf16 master weights

Pass `--training.dtype bfloat16 --optimizer.kahan true` to train with bf16 master
weights. `kahan` enables Kahan-compensated accumulation, which carries the part of
each update too small to change the weight's mantissa into the next step instead of
discarding it. Without it, once the learning-rate schedule decays below roughly
half an ulp of a weight's own magnitude (2^-9 to 2^-8 in bf16), those weights stop
moving entirely. It is a no-op in fp32.

Note that `muon.yaml` sets `nesterov: false`, which combined with bf16 parameters
triggers an aliasing bug in upstream `torch.optim.Muon`: its Newton-Schulz helper
normalizes its input in place, and on the `nesterov=False` path that input *is* the
momentum buffer, so the EMA is destroyed every step. The container patches this
whenever it builds a `torch.optim.Muon` and logs a warning when it does.

## Install

From GitHub:

```bash
pip install "titanprecond[titan] @ git+https://github.com/ErstinAn/titanprecond.git"
```

From a checkout:

```bash
pip install -e ".[titan]"
```

## Quickstart

```bash
# 1. Fetch the tokenizer assets the configs expect (not committed).
bash scripts/download_assets.sh          # Qwen/Qwen3-0.6B by default

# 2. Train. Uses every visible GPU by default.
python scripts/train.py qwen3_240m_macro
python scripts/train.py qwen3_240m_sso --nproc 8 --training.steps 20
```

The configs look for assets under `<repo>/assets/hf/<model>`. If you installed
the package rather than working from a checkout, point `TITANPRECOND_HF_ASSETS`
at the directory holding them:

```bash
export TITANPRECOND_HF_ASSETS=/path/to/assets/hf
```

Anything after the config name is forwarded verbatim to torchtitan, so the
optimizer YAML can be overridden inline:

```bash
python scripts/train.py qwen3_240m_sso --optimizer.constraint_type spec
python scripts/train.py qwen3_240m_macro --optimizer.learning_rate 0.02
python scripts/train.py --list         # show the configs
python scripts/train.py --dry-run      # print the torchrun command only
```

`scripts/train.py` is a wrapper over:

```bash
torchrun --nproc_per_node=$NGPU -m torchtitan.train \
  --module titanprecond.torchtitan_integration.config_registry \
  --config qwen3_240m_macro
```

It picks the process count from the visible GPUs, checks the tokenizer assets are
present before launching, and filters the per-request HTTP logging that streaming
c4 otherwise emits by the thousand (pass `--raw` to keep it).

### Configs

`titanprecond.torchtitan_integration.config_registry` provides one builder per
matrix optimizer, all on the same 240M model and training recipe so that only the
optimizer differs:

| Config | Matrix optimizer |
| --- | --- |
| `qwen3_240m_muon` | stock `torch.optim.Muon`, no manifold constraint |
| `qwen3_240m_macro` | MACRO |
| `qwen3_240m_muonh` | MuonH |
| `qwen3_240m_sso` | SSO |

`qwen3_240m` is a 239M-parameter dense Qwen3 (dim 768, 12 layers, GQA 12/4,
head_dim 128, hidden 3072) with the stock 151936 Qwen3 vocabulary and tied
embeddings, using separate `wq`/`wk`/`wv` projections.

Optimizer hyperparameters come from the YAML recipes in
`titanprecond/torchtitan_integration/configs/` and are overridable on the
command line, e.g. `--optimizer.constraint_type spec`.

## Using the optimizers standalone

The core has no torchtitan dependency:

```python
import torch
from titanprecond.optimizers.manifold_muon import ManifoldOptimizer
from titanprecond.common import get_msign, power_iteration
```

## Layout

```
titanprecond/
  common/              shared matrix primitives (power iteration, msign backends)
  optimizers/
    manifold_muon/     ManifoldOptimizer = manifold x projection x msign
    normalized_sgd.py
  torchtitan_integration/
    container.py       the OptimizersContainer subclass and parameter split
    config_registry.py model + training configs
    configs/*.yaml     optimizer hyperparameter recipes
scripts/
  train.py             launcher: picks up the visible GPUs, execs torchrun
  download_assets.sh   fetch the tokenizer from HuggingFace
```

## Notes

- Requires a PyTorch new enough to provide `torch.optim.Muon`.
- torchtitan overrides tyro's `list[str]` handling to be comma-separated
  (`--k v1,v2`, not `--k v1 v2`). This bites when scripting sweeps.

## License

MIT. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for attribution of the
Newton-Schulz and PolarExpress coefficient schedules.
