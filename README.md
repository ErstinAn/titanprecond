# TitanPrecond

TitanPrecond provides two PyTorch optimizers for matrix weights.
`ManifoldOptimizer` constrains the size of each weight matrix.
`RotationOptimizer` changes the basis in which it computes an update and can
distribute matrix optimizer state across workers. Both run as standalone
optimizers or through the [TorchTitan](https://github.com/pytorch/torchtitan)
training interface.

## Run a short training job

Use a checkout of this repository with Python 3.10 or later and a PyTorch
build that provides `torch.optim.Muon`. The integration tests use PyTorch
`2.15.0.dev20260830+cu130`. The `titan` extra installs OmegaConf, Weights &
Biases, and TorchTitan at commit
`737594746fda65a6d94dc9482ef07863a80c8588`. TorchTitan loads the recipes
through its `--module` option. Its source tree stays separate.

```bash
python -m pip install -e ".[titan]"
bash scripts/download_assets.sh
python scripts/train.py --list
python scripts/train.py llama3_192m_soap --dry-run --nproc 1
python scripts/train.py llama3_192m_soap --nproc 1 --optimizer.rotation_frequency 2
python scripts/train.py qwen3_240m_macro --nproc 1
```

Both models stream the Colossal Clean Crawled Corpus (C4) from
`allenai/c4` and use the Qwen3-0.6B tokenizer. The download script places
the tokenizer in `assets/hf/Qwen3-0.6B/`. To reuse local files, set
`TITANPRECOND_HF_ASSETS` to the parent directory of `Qwen3-0.6B/`.
The launcher uses every visible graphics processing unit (GPU) by default.
Use `--nproc` to select a process count and `--raw` to retain request logs.

## Choose a matrix optimizer and model

Each run uses 12 layers, a model width of 768, 12 attention heads, four
key-value heads, and 151,936 vocabulary entries. Llama 3 uses a head width
of 64 and a feed-forward width of 2,048 for 192,203,520 parameters. Qwen3
uses widths of 128 and 3,072 for 239,392,512 parameters. Both models use
separate query, key, and value projections, so each has 84 hidden-layer
matrix weights.

<table rules="rows">
<thead><tr><th>Matrix update</th><th>Llama 3 192M</th><th>Qwen3 240M</th></tr></thead>
<tbody>
<tr><td>PyTorch Muon</td><td><code>llama3_192m_muon</code></td><td><code>qwen3_240m_muon</code></td></tr>
<tr><td>Muon with manifold retraction (<code>muonh</code>)</td><td><code>llama3_192m_muonh</code></td><td><code>qwen3_240m_muonh</code></td></tr>
<tr><td>Linear tangent projection (<code>macro</code>)</td><td><code>llama3_192m_macro</code></td><td><code>qwen3_240m_macro</code></td></tr>
<tr><td>Tangent projection by bisection (<code>sso</code>)</td><td><code>llama3_192m_sso</code></td><td><code>qwen3_240m_sso</code></td></tr>
<tr><td>Basis from Shampoo statistics (<code>soap</code>)</td><td><code>llama3_192m_soap</code></td><td>Unavailable</td></tr>
<tr><td>Basis from matrix statistics and momentum (<code>soapbath</code>)</td><td><code>llama3_192m_soapbath</code></td><td>Unavailable</td></tr>
<tr><td>Basis from momentum (<code>aro</code>)</td><td><code>llama3_192m_aro</code></td><td>Unavailable</td></tr>
</tbody>
</table>

*The 11 C4 configurations share the same training defaults. Pass the name
in either model column to `scripts/train.py`.*

The defaults run 10 steps with two warmup steps, four sequences per worker,
and 4,096 tokens per sequence. The rotation recipes refresh the basis every
100 updates to a matrix. Set `--optimizer.rotation_frequency 2` to exercise
basis changes in a short run. Each method reads its settings from
[`configs/<method>.yaml`](titanprecond/torchtitan_integration/configs).
Options on the command line override the corresponding recipe values.
Keep `--optimizer.config_path` in the same optimizer family as the named
configuration so the checkpoint manager matches the optimizer.

## Match the vector optimizer to the matrix update

`TitanPrecondOptimizersContainer` routes two-dimensional hidden weights to
the matrix optimizer. The vector group contains token embeddings, the output
head, the final normalization layer, and all one-dimensional parameters.
The input and output share a single embedding weight, so the container
updates it once. Frozen parameters stay out of both groups.
`--optimizer.learning_rate` sets the learning rate for both optimizers.

<table rules="rows">
<thead><tr><th>Matrix method</th><th>Vector methods</th><th>Matrix state</th></tr></thead>
<tbody>
<tr><td><code>muon</code>, <code>muonh</code>, <code>macro</code>, <code>sso</code></td><td><code>adamw</code> (default), <code>nsgd</code></td><td>Replicated</td></tr>
<tr><td><code>soap</code>, <code>soapbath</code>, <code>aro</code></td><td><code>signsgd</code> (default), <code>adamw</code></td><td>Replicated or assigned by matrix</td></tr>
</tbody>
</table>

*Vector compatibility depends on the matrix method. The container rejects
unsupported pairs before it constructs an optimizer.*

Both families support adaptive moment estimation with decoupled weight
decay (`adamw`). Normalized stochastic gradient descent (`nsgd`) normalizes
each embedding row separately and each one-dimensional vector as a whole.
Sign-based stochastic gradient descent (`signsgd`) uses momentum and a
default update scale of 0.2.

The inner optimizer acts on gradients in the rotated basis. Choose
adaptive moment estimation (`adam`), `lion`, or `signsgd` independently
of the vector method. The `soap` recipe uses `adam` by default. Both
`soapbath` and `aro`
default to `signsgd` and require a positive `inner_optimizer.beta1`
when you select `signsgd` for the inner update. All three recipes store
statistics and bases in `torch.float32`, including for bfloat16 weights.

```bash
python scripts/train.py llama3_192m_aro --optimizer.inner_optimizer_method lion \
  --optimizer.vector_method adamw --optimizer.accumulator_beta2 0.99
python scripts/train.py qwen3_240m_sso --optimizer.constraint_type spec \
  --optimizer.solver_iter 25 --optimizer.vector_method nsgd
python scripts/train.py qwen3_240m_macro --training.dtype bfloat16 --optimizer.kahan True
```

The `muonh`, `macro`, and `sso` recipes use a Frobenius norm constraint by
default. Use `spec` to estimate the spectral norm by power iteration.
A zero matrix stays at zero until an update moves it. If the cached
probe then gives a zero estimate, the optimizer draws a fresh probe.
The `kahan` option carries rounding residuals and the retraction correction
into the next update. The stock Muon recipe skips the constraint.
Its adapter protects the bfloat16 momentum buffer from in-place normalization
in the PyTorch Newton-Schulz routine when Nesterov momentum is disabled.

## Distribute rotation state and resume a checkpoint

Zero Redundancy Optimizer stage 1 (ZeRO-1) assigns each complete matrix
to one worker according to estimated optimizer state size. All workers
hold full weights and synchronized gradients. Each owner updates its
matrices, then the workers gather the updated weights. Vector state stays
replicated. Muon and the manifold methods keep their state on each worker
because their update paths have no owner assignment or weight exchange.

```bash
python scripts/train.py llama3_192m_soapbath --nproc 4 \
  --optimizer.distributor_mode zero1 --optimizer.rotation_frequency 2 \
  --checkpoint.enable --checkpoint.interval 3 --dump_folder outputs/soapbath
```

Use the same output folder, optimizer settings, and scheduler horizon to resume.
If you plan to extend a run across restarts, pass the final step count through
`--lr_scheduler.total_steps` on every launch so the cosine schedule stays
continuous when `--training.steps` increases. ZeRO-1 requires synchronous saves,
the same worker group, and matching ownership and matrix layouts. Muon and
manifold runs use the stock TorchTitan checkpoint manager. Spectral runs save
the random generator state for power iteration. C4 sample order on resume
follows the upstream data loader.

`RotationCheckpointManager` restores basis matrices, strides, moments,
and per-matrix step counters. Replicated checkpoints require algorithm and
layout metadata. Both modes reject differences in the current or initial
learning rate across parameter groups. Loading uses temporary model and
optimizer buffers so these checks finish before the new weights and
optimizer state take effect.

## Use either optimizer without TorchTitan

Install the core with `python -m pip install -e .`. Only `torch` and
`einops` are required. The example updates two independent matrices twice.
The first starts at a Frobenius norm of two, the target for four rows and
a radius scale of one. The second uses `adam` in the identity basis at
step 1. At step 2, `soap` refreshes the basis from the Shampoo statistics
before it rotates the gradient and computes the update.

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

For standalone ZeRO-1, import `DistributorConfig` from
`titanprecond.distributed` and pass `distributor_config=DistributorConfig(mode="zero1")`
to `RotationOptimizer`. Supply the initialized data parallel group as
`process_group` and stable parameter names as `parameter_names={v: "layer.weight"}`.
Synchronize gradients across the group before calling `step()`. The
distributor checks gradient presence and exchanges the updated parameters.
Use `distributed_state_dict()` and `load_distributed_state_dict()` on each
worker to preserve ownership metadata in standalone ZeRO-1 checkpoints.

## Find the implementation and run the tests

```text
titanprecond/
  common/                   Matrix sign and power iteration
  distributed/              Ownership, buffers, layout checks and synchronization
  optimizers/
    manifold_muon/          Constraints, tangent projections and retractions
    rotation/               Statistics, bases, inner updates and owner state
    normalized_sgd.py       Row and vector normalization
    sign_sgd.py             Sign updates with momentum
  torchtitan_integration/
    container.py            Optimizer selection and parameter routing
    checkpoint.py           Rotation checkpoint manager and state helpers
    config_registry.py      Model and training configurations
    configs/                Seven optimizer recipes
scripts/                    Tokenizer download and training launcher
tests/                      Unit and distributed regressions
```

Run these checks from the repository root with the `titan` extra installed.
The central processing unit (CPU) tests use Gloo and synthetic gradients.
The two-worker test compares native updates and optimizer state with a
single-worker reference. The four-worker test compares replicated and
ZeRO-1 runs across a save at step 3 and a basis refresh at step 4. Each
distributed test also accepts `--device cuda` on a compatible GPU host.

```bash
python -m unittest discover -s tests -v
torchrun --standalone --nproc_per_node=2 tests/distributed_native.py --device cpu
torchrun --standalone --nproc_per_node=4 tests/distributed_rotation.py --device cpu
```

## License and coefficient sources

The [MIT license](LICENSE) covers TitanPrecond. See [NOTICE](NOTICE)
for the sources of the Newton-Schulz and PolarExpress coefficients.
