#!/bin/bash

#SBATCH --job-name=1e-1_asgo_qklayer
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=48
#SBATCH --mem=256G
#SBATCH --output=asgo_qklayer_lr1e-1.%j.output
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:4

#SBATCH --mail-type=all
#SBATCH --mail-user=ka56@rice.edu

# Print the job Information
echo "Job started at $(date)"
echo "Running on host: $(hostname)"
echo "Directory: $(pwd)"
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"

# Print the current training job description
echo "=== Training Job Description ==="
echo "This job trains a SimpleViT model on CIFAR-10 dataset."


source /home/u.ka167251/setup_env.sh

cd /home/u.ka167251/AdaShampoo/LLMmodels
OMP_NUM_THREADS=6 /scratch/user/u.ka167251/dl_env/bin/python -m torch.distributed.run --standalone  --nproc_per_node=4 main.py dataset=openwebtext scheduler=cosineannealinglr model=gpt2 optimizer=asgo optimizer.learning_rate=0.1 optimizer.update_freq=1 \
optimizer.StateWarmup_steps=0 optimizer.qk_layer=true