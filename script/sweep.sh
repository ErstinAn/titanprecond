#!/bin/bash
# Interactive WandB sweep script for direct (non-SLURM) training with torchrun
#
# Usage:
# ./sweep.sh
#
# Required inputs (prompted interactively):
# - CUDA_VISIBLE_DEVICES: GPU devices to use (e.g., 0,1,2,3)
# - Conda environment name
# - Sweep config YAML path (REQUIRED)
# - Number of sweep runs (default: 3)

# Set environment variables
export cuda_devices="2,5,6,7"
export wandb_project="NanoChat|Token2.5B|Tuned|bf16"
export dataset_path="/home/jasonjx/modded_nanogpt/data"
export dataset="openwebtext"
export model="gpt2"
export sweep_config="/home/jasonjx/Manifold_Muon/config/wandb-sweep/sweep-ProjectedMuon_lr.yaml"
export sweep_count=15

# Count number of GPUs
gpu_count=$(echo $cuda_devices | tr ',' '\n' | wc -l)
export CUDA_VISIBLE_DEVICES=$cuda_devices

# Print environment information
echo ""
echo "=========================================="
echo "WandB Sweep Environment Information"
echo "=========================================="
echo "Start time: $(date)"
echo "Running on host: $(hostname)"
echo "Current directory: $(pwd)"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "Number of GPUs: $gpu_count"
echo ""
echo "Sweep Configuration:"
echo " Sweep Config: $sweep_config"
echo " Sweep Count: $sweep_count"
echo "=========================================="

# Change to project root directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

echo "Working directory: $(pwd)"

with-proxy wandb login 8617cedd3e7d7fb43dddae8a5012433c8ec64b05

# Export variables for Python script
export SWEEP_CONFIG="$sweep_config"
export SWEEP_TIMES="$sweep_count"
export GPU_COUNT="$gpu_count"

# Run WandB sweep
echo ""
echo "=== Starting WandB Sweep ==="

with-proxy python << 'EOF'
import os
import subprocess
import wandb
from omegaconf import OmegaConf

# Get configuration from environment
sweep_config_path = os.environ.get('SWEEP_CONFIG')
sweep_times = int(os.environ.get('SWEEP_TIMES', '3'))
gpu_count = int(os.environ.get('GPU_COUNT', '1'))

print(f'Loading sweep configuration from: {sweep_config_path}')

sweep_cfg = OmegaConf.load(sweep_config_path)
sweep_cfg = OmegaConf.to_container(sweep_cfg, resolve=True)

# Extract project name from sweep config
project_name = sweep_cfg.get('project', 'NanoChat|Token2.5B|Tuned')
entity_name = 'ParameterEfficient_Landing'

print(f'Creating WandB sweep...')
print(f' Project: {project_name}')
print(f' Entity: {entity_name}')

sweep_id = wandb.sweep(sweep=sweep_cfg, project=project_name, entity=entity_name)
print(f'Sweep ID: {sweep_id}')

print(f'Starting sweep agent ({sweep_times} runs)...')
wandb.agent(sweep_id, function=None, count=sweep_times)
EOF

echo ""
echo "=== Sweep Completed ==="
echo "End time: $(date)"
