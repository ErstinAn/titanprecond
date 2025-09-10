#!/bin/bash

# Wrapper script for submitting SLURM jobs with arguments
# Usage: ./submit_job.sh <model> <dataset> <optimizer> <wandb_project>
# Example: ./submit_job.sh gpt2 openwebtext muon debug

MODEL=${1:-gpt2}
DATASET=${2:-openwebtext}
OPTIMIZER=${3:-asgo}
WANDB_PROJECT=${4:-debug}

echo "Submitting job with:"
echo "  Model: $MODEL"
echo "  Dataset: $DATASET"
echo "  Optimizer: $OPTIMIZER"
echo "  WandB Project: $WANDB_PROJECT"

sbatch --account=bfgo-dtai-gh --export=MODEL=$MODEL,DATASET=$DATASET,OPTIMIZER=$OPTIMIZER,WANDB_PROJECT=$WANDB_PROJECT train_model.slurm