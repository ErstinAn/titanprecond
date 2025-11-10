#!/bin/bash
#SBATCH --job-name=lagragian_muon_debug
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=6
#SBATCH --exclusive
#SBATCH --mem=200G
#SBATCH --output='/u/kan1/Manifold_Muon/logs/slurm_outputs/%x_%j.out'
#SBATCH --partition=ghx4-interactive
#SBATCH --account=bfgo-dtai-gh
#SBATCH --gpus-per-node=4
#SBATCH --gpu-bind=verbose,closest
#SBATCH --mail-type=all
#SBATCH --mail-user=ka56@rice.edu

# Usage: sbatch --export=MODEL=gpt2,DATASET=openwebtext,OPTIMIZER=muon,WANDB_PROJECT=debug train_model.slurm 
# OR: sbatch train_model.slurm (uses defaults)

# Parse environment variables with defaults
MODEL=${MODEL:-gpt2}
DATASET=${DATASET:-openwebtext}
OPTIMIZER=${OPTIMIZER:-adamw_msign}
WANDB_PROJECT=${WANDB_PROJECT:-debug}
DATASET_PATH=${DATASET_PATH:-/u/kan1/datasets/openwebtext}

# Load system modules
# Note: python/miniforge3_pytorch/2.7.0 is compiled for CUDA 12.6, so we use that version
module load python/miniforge3_pytorch/2.7.0
# CUDA 12.6 will be automatically loaded by the python module


# Job information
echo "=========================================="
echo "BASGO LLM Training Job"
echo "=========================================="
echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo ""
echo "Training Configuration:"
echo "  Model: ${MODEL}"
echo "  Dataset: ${DATASET}"
echo "  Optimizer: ${OPTIMIZER}"
echo "  WandB Project: ${WANDB_PROJECT}"
echo "  GPUs: 4 (DDP training)"
echo "=========================================="

# Change to training directory
cd ../

# Start training with distributed setup
echo "Starting training..."
OMP_NUM_THREADS=6 python -m torch.distributed.run \
    --standalone \
    --nproc_per_node=4 \
    main.py \
    --config-name=train_config \
    dataset=${DATASET} \
    model=${MODEL} \
    train.wandb_project=${WANDB_PROJECT} \
    dataset.dataset_path=${DATASET_PATH} \
    train.train_steps=2400 \
    train.batch_size=32 \
    train.warmup_steps=240 \
    train.warmup_factor=1e-3 \
    train.min_lr=1e-6 \
    train.monitor_enabled=True \
    optimizer=${OPTIMIZER} \
    optimizer.learning_rate=0.01 \
    optimizer.skip_qk=True \
    train.monitor_interval=200 \
    train.use_bf16=True \
    model.normalize_layer=True \
    model.init='stiefel'

echo ""
echo "Training completed: $(date)"
