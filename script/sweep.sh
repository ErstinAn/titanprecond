#!/bin/bash
# Interactive WandB sweep script for direct (non-SLURM) training with torchrun
#
# Usage:
#   ./sweep.sh
#
# Required inputs (prompted interactively):
#   - CUDA_VISIBLE_DEVICES: GPU devices to use (e.g., 0,1,2,3)
#   - Conda environment name
#   - Sweep config YAML path (REQUIRED)
#   - Number of sweep runs (default: 3)

echo "=== Manifold_Muon WandB Sweep Configuration ==="
echo "Please enter the following parameters:"
echo ""

# Get CUDA_VISIBLE_DEVICES
echo -n "Enter CUDA_VISIBLE_DEVICES (e.g., 0,1,2,3): "
read cuda_devices

# Get conda environment name
echo -n "Enter conda environment name: "
read env_name

# Get sweep config path
echo -n "Enter sweep config YAML path: "
read sweep_config

# Get number of sweep runs (with default)
echo -n "Enter number of sweep runs [default: 3]: "
read sweep_count
sweep_count=${sweep_count:-3}

# Validate required inputs
if [ -z "$cuda_devices" ]; then
    echo "Error: CUDA_VISIBLE_DEVICES cannot be empty"
    exit 1
fi

if [ -z "$env_name" ]; then
    echo "Error: Conda environment name cannot be empty"
    exit 1
fi

if [ -z "$sweep_config" ]; then
    echo "Error: Sweep config path cannot be empty"
    exit 1
fi

# Validate sweep config file exists
if [ ! -f "$sweep_config" ]; then
    echo "Error: Sweep config file does not exist: $sweep_config"
    exit 1
fi

# Count number of GPUs
gpu_count=$(echo $cuda_devices | tr ',' '\n' | wc -l)

# Set environment variables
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
echo "  Sweep Config: $sweep_config"
echo "  Sweep Count: $sweep_count"
echo "=========================================="

# Activate environment
echo ""
echo "=== Activating Conda Environment: $env_name ==="
eval "$(conda shell.bash hook)"
conda activate $env_name

# Change to project root directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

echo "Working directory: $(pwd)"

# Export variables for Python script
export SWEEP_CONFIG="$sweep_config"
export SWEEP_TIMES="$sweep_count"
export GPU_COUNT="$gpu_count"

# Run WandB sweep
echo ""
echo "=== Starting WandB Sweep ==="

python << 'EOF'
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
print(f'  Project: {project_name}')
print(f'  Entity: {entity_name}')

sweep_id = wandb.sweep(sweep=sweep_cfg, project=project_name, entity=entity_name)
print(f'Sweep ID: {sweep_id}')

def run_training():
    """Function to run training with torchrun for each sweep run."""
    import subprocess
    import sys

    cmd = [
        sys.executable, '-m', 'torch.distributed.run',
        '--standalone',
        f'--nproc_per_node={gpu_count}',
        'main-sweep.py'
    ]

    print(f'Running: {" ".join(cmd)}')
    result = subprocess.run(cmd)
    return result.returncode

print(f'Starting sweep agent ({sweep_times} runs)...')
wandb.agent(sweep_id, function=run_training, count=sweep_times)
EOF

echo ""
echo "=== Sweep Completed ==="
echo "End time: $(date)"
