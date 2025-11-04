#!/bin/bash

# Wrapper script for submitting SLURM jobs with arguments
# Usage: ./submit_job.sh <model> <dataset> <optimizer> <wandb_project>
# Example: ./submit_job.sh gpt2 openwebtext muon debug DATASET_PATH

MODEL=${1:-gpt2}
DATASET=${2:-openwebtext}
OPTIMIZER=${3:-muon}
WANDB_PROJECT=${4:-debug}
DATASET_PATH=${5:-/projects/bfgo/data}

cd ../slurm-files

echo "Submitting job with:"
echo "  Model: $MODEL"
echo "  Dataset: $DATASET"
echo "  Optimizer: $OPTIMIZER"
echo "  WandB Project: $WANDB_PROJECT"
echo "  Dataset Path: $DATASET_PATH"

sbatch --export=MODEL=$MODEL,DATASET=$DATASET,OPTIMIZER=$OPTIMIZER,WANDB_PROJECT=$WANDB_PROJECT,DATASET_PATH=$DATASET_PATH train_model.slurm