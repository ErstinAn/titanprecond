#!/bin/bash

## NECESSARY JOB SPECIFICATIONS
#SBATCH --job-name=Test_ASGO_freq_sensitivity
#SBATCH --output=logs/Test_ASGO_freq_sensitivity.%j.out
#SBATCH --time=6:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=48
#SBATCH --mem=488G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:4

#SBATCH --mail-type=all
#SBATCH --mail-user=ka56@rice.edu

source /home/u.ka167251/setup_env.sh

cd /home/u.ka167251/AdaShampoo/LLMmodels

echo ' === ParamTuning for GPT2 ==='
/scratch/user/u.ka167251/dl_env/bin/python << 'EOF'
import wandb
from omegaconf import OmegaConf
print('Starting wandb login')
wandb.login(key='8617cedd3e7d7fb43dddae8a5012433c8ec64b05', relogin=True)
sweep_cfg = OmegaConf.load("./config/wandb-sweep/sweep-asgo.yaml")
sweep_cfg = OmegaConf.to_container(sweep_cfg, resolve=True)
sweep_id = wandb.sweep(sweep=sweep_cfg, entity='AdaShampoo', project='update freq sensitivity')
print(f'sweep_id is initialized as {sweep_id}')
wandb.agent(sweep_id, count=5, function=None)
EOF
