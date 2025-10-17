#!/bin/bash
#SBATCH --job-name=LandingMuon_Lambda_sweep
#SBATCH --time=15:00:00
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

# Load system modules
module load cuda/12.4.0
module load python/miniforge3_pytorch/2.7.0

# Job information
echo "=========================================="
echo "BASGO WandB Sweep Job"
echo "=========================================="
echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "=========================================="

# Change to training directory
cd /u/kan1/Manifold_Muon/LLMmodels

# Start WandB sweep
echo "Starting WandB sweep..."
python << 'EOF'
import wandb
from omegaconf import OmegaConf

print('Loading sweep configuration...')
sweep_cfg = OmegaConf.load("/u/kan1/Manifold_Muon/LLMmodels/config/wandb-sweep/sweep-landingmuon.yaml")
sweep_cfg = OmegaConf.to_container(sweep_cfg, resolve=True)

print('Creating WandB sweep...')
sweep_id = wandb.sweep(sweep=sweep_cfg, project='Model_GPT2|Token2.5B|Tuned', entity='ParameterEfficient_Landing')
print(f'Sweep ID: {sweep_id}')

print('Starting sweep agent (5 runs)...')
wandb.agent(sweep_id, count=5, function=None)
EOF

echo ""
echo "Sweep completed: $(date)"
