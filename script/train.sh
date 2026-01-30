#!/bin/bash
# Interactive training script for direct (non-SLURM) training with torchrun
#
# Usage:
#   ./train.sh
#
# Required inputs (prompted interactively):
#   - CUDA_VISIBLE_DEVICES: GPU devices to use (e.g., 0,1,2,3)
#   - Conda environment name
#   - Model name (default: gpt2)
#   - Dataset name (default: openwebtext)
#   - Optimizer name (REQUIRED, no default)
#   - WandB project name
#   - Dataset path (default: /home/jasonjx/nanoGPT/data)

echo "=== Manifold_Muon Training Configuration ==="
echo "Please enter the following parameters:"
echo ""

# Get CUDA_VISIBLE_DEVICES
echo -n "Enter CUDA_VISIBLE_DEVICES (e.g., 0,1,2,3): "
read cuda_devices

# Get conda environment name
echo -n "Enter conda environment name: "
read env_name

# Get model (with default)
echo -n "Enter model [default: gpt2]: "
read model
model=${model:-gpt2}

# Get dataset (with default)
echo -n "Enter dataset [default: openwebtext]: "
read dataset
dataset=${dataset:-openwebtext}

# Get optimizer (REQUIRED)
echo -n "Enter optimizer (REQUIRED): "
read optimizer

# Get WandB project name
echo -n "Enter WandB project name: "
read wandb_project

# Get dataset path (with default)
echo -n "Enter dataset path [default: /home/jasonjx/nanoGPT/data]: "
read dataset_path
dataset_path=${dataset_path:-/home/jasonjx/nanoGPT/data}

# Validate required inputs
if [ -z "$cuda_devices" ]; then
    echo "Error: CUDA_VISIBLE_DEVICES cannot be empty"
    exit 1
fi

if [ -z "$env_name" ]; then
    echo "Error: Conda environment name cannot be empty"
    exit 1
fi

if [ -z "$wandb_project" ]; then
    echo "Error: WandB project name cannot be empty"
    exit 1
fi

if [ -z "$optimizer" ]; then
    echo "Error: Optimizer name cannot be empty"
    exit 1
fi

# Count number of GPUs
gpu_count=$(echo $cuda_devices | tr ',' '\n' | wc -l)

# Set environment variables
export CUDA_VISIBLE_DEVICES=$cuda_devices

# Print environment information
echo ""
echo "=========================================="
echo "Training Environment Information"
echo "=========================================="
echo "Start time: $(date)"
echo "Running on host: $(hostname)"
echo "Current directory: $(pwd)"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "Number of GPUs: $gpu_count"
echo ""
echo "Training Configuration:"
echo "  Model: $model"
echo "  Dataset: $dataset"
echo "  Optimizer: $optimizer"
echo "  WandB Project: $wandb_project"
echo "  Dataset Path: $dataset_path"
echo "=========================================="

# Activate environment
echo ""
echo "=== Activating Conda Environment: $env_name ==="
eval "$(conda shell.bash hook)"
conda activate $env_name

# Change to project root directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

echo "Working directory: $(pwd)"

# Run training command
echo ""
echo "=== Starting Training ==="
python -m torch.distributed.run \
    --standalone \
    --nproc_per_node=$gpu_count \
    main.py \
    dataset=${dataset} \
    model=${model} \
    train.wandb_project=${wandb_project} \
    dataset.dataset_path=${dataset_path} \
    train.train_steps=2400 \
    train.batch_size=32 \
    train.warmup_steps=100 \
    train.warmup_factor=1e-3 \
    train.min_lr=1e-6 \
    train.monitor_enabled=True \
    optimizer=${optimizer} \
    train.monitor_interval=20 \
    train.use_bf16=True \
    model.normalize_layer=True \
    model.init='normal'

echo ""
echo "=== Training Completed ==="
echo "End time: $(date)"
