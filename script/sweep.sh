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
export cuda_devices="0,1,2,3,4,5,6,7" # Set this to the GPUs you want to use (e.g., "0,1,2,3" for 4 GPUs)
export wandb_project="123M|QWEN|noNorm|Token3.77B|bs1024|bf16"
export dataset_path="/mnt/disks/local/ka56_workspace/data" # should be "/home/jasonjx/data" for 1B sweep
export dataset="openwebtext"
export model="gpt2_small"
export sweep_config="/home/ka56/Manifold_Muon/config/wandb-sweep/355M_noNorm_spec_ablation.yaml"
export sweep_count=4

# Count number of GPUs
gpu_count=$(echo $cuda_devices | tr ',' '\n' | wc -l)
export CUDA_VISIBLE_DEVICES=$cuda_devices
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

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

wandb login 8617cedd3e7d7fb43dddae8a5012433c8ec64b05

# Export variables for Python script
export SWEEP_CONFIG="$sweep_config"
export SWEEP_TIMES="$sweep_count"
export GPU_COUNT="$gpu_count"

# Run WandB sweep
echo ""
echo "=== Starting WandB Sweep ==="

python << EOF
import os
import yaml  # Use PyYAML instead of OmegaConf to avoid resolving WandB variables like \${args_no_hyphens}
import wandb

# Get sweep config and sweep times from environment
sweep_config_path = os.environ.get('SWEEP_CONFIG', '/u/kan1/Manifold_Muon/config/wandb-sweep/111.yaml')
sweep_times = int(os.environ.get('SWEEP_TIMES', '3'))

print(f'Loading sweep configuration from: {sweep_config_path}')

# Use PyYAML to load config - it won't try to resolve \${...} variables
with open(sweep_config_path, 'r') as f:
    sweep_cfg = yaml.safe_load(f)

# Extract project name from sweep config
project_name = sweep_cfg.get('project', 'SwiGLUNanoChat|Token2.5B|Tuned|bf16')
entity_name = 'ParameterEfficient_Landing'

print(f'Creating WandB sweep...')
print(f'  Project: {project_name}')
print(f'  Entity: {entity_name}')

sweep_id = wandb.sweep(sweep=sweep_cfg, project=project_name, entity=entity_name)
print(f'Sweep ID: {sweep_id}')

print(f'Starting sweep agent ({sweep_times} runs)...')
wandb.agent(sweep_id, count=sweep_times, function=None)
EOF

echo ""
echo "=== Sweep Completed ==="
echo "End time: $(date)"
