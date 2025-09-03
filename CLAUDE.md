# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository Overview

This is a deep learning research repository focused on advanced optimization algorithms, particularly adaptive Shampoo-based optimizers (ASGO, DASGO) and other second-order optimization methods for training neural networks.

## Core Architecture

### Main Components

1. **Optimizers** (`/optimizers/`)
   - Custom optimizer implementations: `asgo.py`, `dasgo.py`, `shampoo.py`, `muon.py`, `adamw.py`
   - Block and ensemble variants: `Block_asgo.py`, `ES_asgo.py`
   - Low-rank variants: `muon_lowrank.py`
   - Utility functions in `/optimizers/utils/` for matrix decomposition, scheduling, and DDP verification

2. **LLM Training** (`/LLMmodels/`)
   - Main training script: `main.py` (supports DDP training)
   - Sweep script: `main-sweep.py` (for hyperparameter sweeps)
   - Model implementations: `model/gpt_model.py`, `model/llama_model.py`
   - Configuration via Hydra YAML files in `config/`

3. **Image Classification** (`/Image classification/`)
   - Training pipeline for vision models (ResNet, ViT)
   - Similar structure to LLMmodels with `main.py` and `main-sweep.py`

4. **Fine-tuning** (`/finetune/`)
   - Scripts for fine-tuning pre-trained models: `finetune_clm.py`, `finetune_fim.py`

5. **Similarity Analysis** (`/Similarity/`)
   - Tools for analyzing model similarity metrics

## Common Commands

### Training LLM Models

```bash
# Single GPU training
python LLMmodels/main.py dataset=openwebtext model=nanogpt optimizer=asgo scheduler=cosineannealinglr

# Multi-GPU DDP training (uses torchrun)
python -m torch.distributed.run --standalone --nproc_per_node=4 LLMmodels/main.py \
    dataset=openwebtext model=nanogpt optimizer=asgo scheduler=cosineannealinglr \
    train.DDP=True train.train_steps=1200

# Interactive script for multi-GPU training
bash LLMmodels/script.sh
```

### Training Image Classification Models

```bash
# Single GPU
python "Image classification/main.py" dataset=cifar10 model=resnet50 optimizer=asgo

# Multi-GPU DDP
python -m torch.distributed.run --standalone --nproc_per_node=4 "Image classification/main.py" \
    dataset=cifar10 model=resnet50 optimizer=asgo train.DDP=True
```

### Running Hyperparameter Sweeps

```bash
# For LLM models
python LLMmodels/main-sweep.py

# For image classification
python "Image classification/main-sweep.py"
```

## Configuration System

The repository uses Hydra for configuration management. Key configuration files:

- `train_config.yaml`: Main training configuration
- `optimizer/*.yaml`: Optimizer-specific configurations
- `model/*.yaml`: Model architectures
- `dataset/*.yaml`: Dataset configurations
- `scheduler/*.yaml`: Learning rate schedulers
- `wandb-sweep/*.yaml`: Sweep configurations for hyperparameter tuning

Override configurations via command line:
```bash
python main.py optimizer.learning_rate=0.01 train.batch_size=128
```

## Key Implementation Details

### Optimizer Integration
- All optimizers inherit from `torch.optim.Optimizer`
- Custom optimizers support:
  - Adaptive preconditioning (ASGO/DASGO)
  - Matrix decomposition methods (SVD, Newton-Schulz)
  - Momentum and weight decay
  - Update frequency control

### DDP Support
- Automatic process group initialization when `train.DDP=True`
- Rank-based logging and WandB reporting (only rank 0)
- Data distribution verification utilities

### WandB Integration
- Automatic logging of metrics and hyperparameters
- Project specified via `train.wandb_project`
- Sweep support for hyperparameter optimization

## Dependencies

Core requirements (see `requirements.txt`):
- PyTorch 2.3.0 with CUDA support
- Hydra for configuration
- WandB for experiment tracking
- Transformers for pre-trained models
- einops for tensor operations

## Environment Variables

When using DDP training:
- `CUDA_VISIBLE_DEVICES`: GPU selection
- `OMP_NUM_THREADS`: Thread control (typically 6)
- `NCCL_P2P_DISABLE`: Set to 1 for some multi-GPU setups