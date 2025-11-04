# Manifold_Muon

Training LLMs with manifold-based optimization algorithms (Stiefel manifold, spectral methods).

## Quick Start

### Environment Setup

```bash
# On HPC system
module load python/miniforge3_pytorch/2.7.0
python -m pip install --user -r requirements.txt
```

### Training Methods

#### Method 1: Using Wrapper Scripts (Recommended)

**Single Training Job:**
```bash
cd script
./submit_train_slurm.sh <model> <dataset> <optimizer> <wandb_project> [dataset_path]

# Example:
./submit_train_slurm.sh gpt2 openwebtext landing_muon my-project /u/kan1/datasets/openwebtext
```

**WandB Sweep:**
## !!!PLEASE NOTICE: need to CHANGE the 'dataset.dataset_path="/projects/bfgo/data"' in the sweep yaml file
```bash
cd script
./submit_sweep_slurm.sh <sweep_config_path> <sweep_times>

# Example:
./submit_sweep_slurm.sh /u/kan1/Manifold_Muon/config/wandb-sweep/sweep-landingmuon_SkipQKretraction_grad.yaml 5
```

#### Method 2: Direct SLURM Submission

**Single Training:**
```bash
cd slurm-files
sbatch --export=MODEL=gpt2,DATASET=openwebtext,OPTIMIZER=landing_muon,WANDB_PROJECT=debug train_model.slurm
```

**WandB Sweep:**
```bash
cd slurm-files
sbatch --export=SWEEP_CONFIG=/path/to/sweep.yaml,SWEEP_TIMES=5 sweep_model.slurm
```

#### Method 3: Direct Execution (for debugging)

```bash
python -m torch.distributed.run \
    --standalone \
    --nproc_per_node=4 \
    main.py \
    dataset=openwebtext \
    model=gpt2 \
    optimizer=landing_muon \
    train.wandb_project=debug
```

## Configuration

Training uses Hydra for configuration management. Override any parameter:

```bash
# Example: Custom learning rate and retraction method
./submit_train_slurm.sh gpt2 openwebtext landing_muon debug
# Then edit slurm-files/train_model.slurm to add:
# optimizer.learning_rate=0.005 \
# optimizer.retraction=msign \
# model.init=stiefel
```

### Available Options

**Models:** `gpt2`, `nanogpt`, `llama_60m`, `llama_130m`, `llama_350m`, `llama_1b`

**Datasets:** `openwebtext`, `shakespeare_char`

**Optimizers:** `landing_muon`, `muon`, `lagragian_muon`, `manifold_muon`, `admm_muon`

**Key Parameters:**
- `optimizer.learning_rate`: Learning rate (default: 0.01)
- `optimizer.retraction`: Retraction method - `msign`, `landing`, or `mclip` (default: msign)
- `optimizer.skip_qk`: Skip Q/K retraction (default: False)
- `model.normalize_layer`: Enable RMSNorm layers (default: True)
- `model.init`: Initialization - `normal`, `stiefel`, or `colnorm` (default: normal)
- `train.use_bf16`: Enable BF16 mixed precision (default: True)
- `train.warmup_steps`: LR warmup steps (default: 240)

## Project Structure

```
├── config/              # Hydra configs (dataset, model, optimizer)
├── src/
│   ├── model/          # GPT and LLaMA implementations
│   └── utils/          # Data loading, monitoring, NaN detection
├── optimizers/         # Manifold optimizer implementations
├── slurm-files/        # SLURM submission scripts
├── script/             # Wrapper scripts for easy job submission
├── main.py             # Training entry point
└── logs/               # Training outputs and WandB logs
```

## Optimizer Details

**Landing Muon** (current focus):
- Applies Muon update (momentum orthogonalized by Newton-Schulz)
- Retracts to Stiefel manifold using msign/landing/mclip
- Automatically handles tall matrix constraint (m ≥ n)

**SCALE Optimizer:**
- Automatically applied to embedding and LM head layers
- Column normalization with spectral conditioning

For detailed documentation, see [CLAUDE.md](CLAUDE.md).

## Common Issues

**NaN in training:** Try `model.init=stiefel`, reduce `optimizer.learning_rate`, or increase `train.global_clip_value`.

**Out of memory:** Reduce `train.batch_size` or enable `train.use_bf16=True`.

## License

MIT License
