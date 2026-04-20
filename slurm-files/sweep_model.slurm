#!/bin/bash
#SBATCH --job-name=debug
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

# Usage: sbatch --export=SWEEP_CONFIG=/path/to/sweep.yaml,SWEEP_TIMES=5 sweep_model.slurm
# OR: Use submit_sweep_slurm.sh wrapper script (recommended)
# Note: Dataset path should be manually set in the sweep config YAML file

# Parse environment variables with defaults
SWEEP_CONFIG=${SWEEP_CONFIG:-/u/kan1/Manifold_Muon/config/wandb-sweep/120M_fro_vs_obl.yaml}
SWEEP_TIMES=${SWEEP_TIMES:-15}

# Load system modules
# Note: python/miniforge3_pytorch/2.7.0 is compiled for CUDA 12.6, so we use that version
source /u/kan1/env_setting/activate_llm.sh
# CUDA 12.6 will be automatically loaded by the python module

# Setup multi-node communication
export MASTER_ADDR=$(scontrol show hostname $SLURM_NODELIST | head -n 1)
export MASTER_PORT=29500
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=/work/nvme/bfgo/hf_cache  

# Job information
echo "=========================================="
echo "ARO WandB Sweep Job"
echo "=========================================="
echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "MASTER_ADDR: $MASTER_ADDR"
echo "MASTER_PORT: $MASTER_PORT"
echo "Total GPUs: 4 (1 node × 4 GPUs)"
echo ""
echo "Sweep Configuration:"
echo "  Sweep Config: $SWEEP_CONFIG"
echo "  Sweep Times: $SWEEP_TIMES"
echo "=========================================="

# Change to training directory
cd ../

# Start WandB sweep
echo "Starting WandB sweep..."

# Export SWEEP_TIMES so it's available in the heredoc
export SWEEP_TIMES
export SWEEP_CONFIG

python << EOF
import os
import yaml  # Use PyYAML instead of OmegaConf to avoid resolving WandB variables like \${args_no_hyphens}
import wandb

# Login to WandB (required in no-tty SLURM batch environment)
wandb.login(key='8617cedd3e7d7fb43dddae8a5012433c8ec64b05', relogin=True)

# Get sweep config and sweep times from environment
sweep_config_path = os.environ.get('SWEEP_CONFIG', '/u/kan1/constraint_LLM_training/config/wandb-sweep/111.yaml')
sweep_times = int(os.environ.get('SWEEP_TIMES', '3'))

print(f'Loading sweep configuration from: {sweep_config_path}')

# Use PyYAML to load config - it won't try to resolve \${...} variables
with open(sweep_config_path, 'r') as f:
    sweep_cfg = yaml.safe_load(f)

# Extract project name from sweep config
project_name = sweep_cfg.get('project', 'NanoChat|Token2.5B|Tuned|bf16')
entity_name = sweep_cfg.get('entity', 'AdaShampoo')

print(f'Creating WandB sweep...')
print(f'  Project: {project_name}')
print(f'  Entity: {entity_name}')

sweep_id = wandb.sweep(sweep=sweep_cfg, project=project_name, entity=entity_name)
print(f'Sweep ID: {sweep_id}')

print(f'Starting sweep agent ({sweep_times} runs)...')
wandb.agent(sweep_id, count=sweep_times, function=None)
EOF

echo ""
echo "Sweep completed: $(date)"
