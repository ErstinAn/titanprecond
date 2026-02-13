#!/bin/bash
#SBATCH --job-name=MonitorStep_runtime_analysis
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

# Usage: sbatch --export=OPTIMIZER=ProjectedMuon,MODEL=gpt2,DATASET=openwebtext,WANDB_PROJECT=debug train_model.slurm 
# OR: sbatch train_model.slurm (uses defaults)

# Parse environment variables with defaults
OPTIMIZER=${OPTIMIZER:-RSSGD}
MODEL=${MODEL:-gpt2}
DATASET=${DATASET:-openwebtext}
WANDB_PROJECT=${WANDB_PROJECT:-debug}
DATASET_PATH=${DATASET_PATH:-/projects/bfgo/data}

# Load system modules
# Note: python/miniforge3_pytorch/2.7.0 is compiled for CUDA 12.6, so we use that version
module load python/miniforge3_pytorch/2.7.0
# CUDA 12.6 will be automatically loaded by the python module


# Job information
echo "=========================================="
echo "LLM Training Job"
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
    dataset=${DATASET} \
    model=${MODEL} \
    train.wandb_project=${WANDB_PROJECT} \
    dataset.dataset_path=${DATASET_PATH} \
    train.wandb_project="123M|QWEN|Token3.77B|Tuned|bf16" \
    train.verbose=False \
    train.monitor_enabled=True \
    train.DDP=True \
    train.monitor_interval=300 \
    train.use_bf16=True \
    train.train_steps=2400 \
    train.batch_size=64 \
    train.warmup_steps=240 \
    train.warmup_factor=1e-3 \
    train.min_lr=1e-6 \
    optimizer=${OPTIMIZER} \
    optimizer.learning_rate=3e-3 \
    optimizer.qkv_split=True \
    model.normalize_layer=True \

echo ""
echo "Training completed: $(date)"