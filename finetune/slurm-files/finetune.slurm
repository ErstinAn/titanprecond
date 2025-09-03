#!/bin/bash

#SBATCH --job-name=Finetune_GPT2Large_muonseed_clm
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --mem=256G
#SBATCH --output=Finetune_GPT2Large_muonseed_clm.%j.output
#SBATCH --partition=gpu_debug
#SBATCH --gres=gpu:h100:1

#SBATCH --mail-type=all
#SBATCH --mail-user=ka56@rice.edu

# learning_rates=("7e-4" "9e-4" "1e-3" "3e-3" "5e-3") asgo lr condidate
# learning_rates=("7e-4" "9e-4" "1e-3" "3e-3" "5e-3") dasgo lr 
# learning_rates=("1e-4" "3e-4" "5e-4" "7e-4" "1e-3") muon lr
# learning_rates=("1e-5" "3e-5" "5e-5" "7e-5" "1e-4")
seed_list=("41" "42" "43")

# 循环遍历每个学习率
for SEED in "${seed_list[@]}"; do
  # 为当前学习率设置环境变量
  LEARNING_RATE="5e-4"
  export OPTIMIZER_NAME="muon" # 将优化器名称也设置为环境变量，保持一致性

  # 打印当前实验的信息
  echo "======================================================="
  echo "Starting finetuning with learning rate: $lr"
  echo "Job started at $(date)"
  echo "Running on host: $(hostname)"
  echo "Directory: $(pwd)"
  echo "SLURM_JOB_ID: $SLURM_JOB_ID"
  echo "======================================================="

  source /home/u.ka167251/setup_env.sh

  cd /home/u.ka167251/AdaShampoo/finetune
#   /scratch/user/u.ka167251/dl_env/bin/accelerate launch finetune_fim.py \
#     --dataset_name "wikitext" \
#     --dataset_config_name "wikitext-2-raw-v1" \
#     --model_name_or_path "openai-community/gpt2-large" \
#     --learning_rate "$LEARNING_RATE" \
#     --optimizer_name "$OPTIMIZER_NAME" \
#     --lr_scheduler_type "cosine" \
#     --num_train_epochs 2 \
#     --fim_rate 0.5 \
#     --fim_spm_rate 0.2 \
#     --per_device_train_batch_size 8 \
#     --seed "$SEED"
    /scratch/user/u.ka167251/dl_env/bin/accelerate launch finetune_clm.py \
    --dataset_name "wikitext" \
    --dataset_config_name "wikitext-2-raw-v1" \
    --model_name_or_path "openai-community/gpt2-large" \
    --learning_rate "$LEARNING_RATE" \
    --optimizer_name "$OPTIMIZER_NAME" \
    --lr_scheduler_type "cosine" \
    --num_train_epochs 2 \
    --per_device_train_batch_size 8 \
    --seed "$SEED"
    
  echo "Finished finetuning with learning rate: $lr at $(date)"
  echo "-------------------------------------------------------"
done