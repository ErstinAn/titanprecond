#!/bin/bash
# Interactive training script for direct (non-SLURM) training with torchrun
#
# Usage:
# ./train.sh
#
# Required inputs (prompted interactively):
# - CUDA_VISIBLE_DEVICES: GPU devices to use (e.g., 0,1,2,3)
# - Conda environment name
# - Model name (default: gpt2)
# - Dataset name (default: openwebtext)
# - Optimizer name (REQUIRED, no default)
# - WandB project name
# - Dataset path (default: /home/jasonjx/nanoGPT/data)

echo "=== Manifold_Muon Training Configuration ==="
echo "Please enter the following parameters:"
echo ""

# Set environment variables
export cuda_devices="4,5,6,7"
export optimizer="MuonH"
export wandb_project="debug"
export dataset_path="/mnt/disks/local/ka56_workspace/data"
export dataset="openwebtext"
export model="gpt2_small"
export resume_checkpoint="/mnt/disks/local/ka56_workspace/checkpoints/03-05/GPT2_MuonH//latest.pt"

# Count number of GPUs
gpu_count=$(echo $cuda_devices | tr ',' '\n' | wc -l)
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
echo " Model: $model"
echo " Dataset: $dataset"
echo " Optimizer: $optimizer"
echo " WandB Project: $wandb_project"
echo " Dataset Path: $dataset_path"
echo " Resume Checkpoint: $resume_checkpoint"
echo "=========================================="

# Change to project root directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

echo "Working directory: $(pwd)"

# Run training command
echo ""
echo "=== Starting Training ==="
OMP_NUM_THREADS=6 python -m torch.distributed.run \
--standalone \
--nproc_per_node=$gpu_count \
resume_train.py \
dataset=${dataset} \
model=${model} \
train.wandb_project=${wandb_project} \
dataset.dataset_path=${dataset_path} \
train.train_steps=3600 \
train.batch_size=64 \
train.test_batch_size=64 \
train.val_iters=360 \
train.val_steps=10 \
train.warmup_steps=360 \
train.warmup_factor=1e-3 \
train.min_lr_ratio=0.02 \
train.gradient_accumulation_steps=4 \
train.monitor_enabled=False \
optimizer=${optimizer} \
optimizer.constraint_type='frob' \
optimizer.radius_scale=2.0 \
train.monitor_interval=200 \
train.use_bf16=True \
train.checkpoint.enabled=True \
train.checkpoint.interval=200 \
train.checkpoint.save_dir="/mnt/disks/local/ka56_workspace/checkpoints" \
model.normalize_layer="pre-norm" \
model.QK_norm=True \
train.resume.enabled=True \
train.resume.checkpoint_path=$resume_checkpoint \

echo ""
echo "=== Training Completed ==="
echo "End time: $(date)"