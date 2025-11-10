# AI Agent Instructions for Manifold_Muon

This project implements manifold-based optimization algorithms for training LLMs, with a focus on Stiefel manifold constraints and spectral methods.

## Core Architecture

### Key Components
- Training orchestration: `main.py` coordinates distributed training using PyTorch DDP
- Models (`src/model/`): GPT and LLaMA implementations with configurable sizes
- Optimizers (`optimizers/`): Various manifold-constrained optimization algorithms
- Configuration (`config/`): Hydra-based configs for models, datasets, and training

### Data Flow
1. Model initialization with specified architecture (GPT2/LLaMA)
2. Dataset loading with distributed samplers when using DDP
3. Optimizer setup with manifold constraints
4. Training loop with mixed precision (BF16) support

## Critical Patterns

### Manifold Optimization
- Tall matrix constraint (m ≥ n) is enforced for weight matrices
- Retraction methods (`msign`, `landing`, `mclip`) project weights onto Stiefel manifold
- Special handling for Q/K matrices in attention (optional skip with `skip_qk=True`)
Example from `optimizers/landing_muon.py`:
```python
if self.retraction == 'landing':
    scale = p.size(-2) / p.size(-1)
    landing_update = weight @ (weight.t() @ weight - scale * torch.eye(weight.size(1), device=weight.device))
```

### Mixed Precision Training
- BF16 mixed precision enabled by default (`train.use_bf16=True`)
- Careful handling of dtype in manifold operations, example from `PolarExpress`:
```python
X = G.bfloat16() # for speed
X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01)
```

## Development Workflows

### Training Commands
Primary methods (in order of preference):
1. Wrapper script:
```bash
cd script
./submit_train_slurm.sh gpt2 openwebtext landing_muon my-project
```

2. Direct SLURM:
```bash
cd slurm-files
sbatch --export=MODEL=gpt2,DATASET=openwebtext,OPTIMIZER=landing_muon train_model.slurm
```

3. Local debugging:
```bash
python -m torch.distributed.run --standalone --nproc_per_node=4 main.py dataset=openwebtext model=gpt2 optimizer=landing_muon
```

### Parameter Tuning
- Use WandB sweeps for hyperparameter optimization:
```bash
cd script
./submit_sweep_slurm.sh config/wandb-sweep/sweep-landingmuon_SkipQKretraction_grad.yaml 5
```
- Key parameters to tune: `learning_rate`, `retraction` method, `landing_lambda`

## Common Issues & Solutions

1. NaN during training:
   - Enable Stiefel initialization: `model.init=stiefel`
   - Reduce learning rate
   - Check gradient norms with `train.monitor_enabled=True`

2. Memory issues:
   - Ensure BF16 is enabled (`train.use_bf16=True`)
   - Reduce batch size
   - Use gradient accumulation (`train.gradient_accumulation_steps`)

3. Training instability:
   - Try different retraction methods (`msign`, `landing`, `mclip`)
   - Enable Q/K skip for attention matrices (`optimizer.skip_qk=True`)
   - Adjust spectral conditioning in SCALE optimizer for embeddings

## Integration Points

1. Weights & Biases:
   - All runs automatically logged to W&B
   - Training metrics: loss, learning rates per parameter group
   - Configure project in `train.wandb_project`

2. Distributed Training:
   - Uses PyTorch DDP for multi-GPU training
   - Proper gradient reduction and synchronization handled in `main.py`
   - Supports both single-node and multi-node training