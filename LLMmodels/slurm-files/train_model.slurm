#!/bin/bash
#SBATCH --job-name=nanocha_StiefelInit_NOLinearWarmup_msign
#SBATCH --time=02:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=6
#SBATCH --exclusive
#SBATCH --mem=200G
#SBATCH --output=/u/kan1/Manifold_Muon/LLMmodels/logs/%x_%j.out
#SBATCH --partition=ghx4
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
OPTIMIZER=${OPTIMIZER:-asgo}
WANDB_PROJECT=${WANDB_PROJECT:-debug}

# Load system modules
module load cuda/12.4.0
module load python/miniforge3_pytorch/2.7.0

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
cd /u/kan1/Manifold_Muon/LLMmodels

# Start training with distributed setup
echo "Starting training..."
OMP_NUM_THREADS=6 python -m torch.distributed.run \
    --standalone \
    --nproc_per_node=4 \
    main.py \
    dataset=${DATASET} \
    model=${MODEL} \
    train.wandb_project=${WANDB_PROJECT} \
    train.train_steps=2400 \
    train.warmup_steps=0 \
    train.warmup_factor=1.0 \
    train.logging=True \
    train.normalized_training=True \
    optimizer=${OPTIMIZER} \
    optimizer.learning_rate=0.01 \
    optimizer.landing_lambda=1.0 \
    optimizer.alignment=True \
    optimizer.retraction=msign \
    train.monitor_interval=200 \
    model.normalize=True \
    model.init='stiefel'  # 'normal' or 'stiefel'

echo ""
echo "Training completed: $(date)"