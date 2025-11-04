#!/bin/bash

# Wrapper script for submitting WandB Sweep SLURM jobs
# Usage: ./submit_sweep_slurm.sh <sweep_config_path> <sweep_times>
# Example: ./submit_sweep_slurm.sh /u/kan1/Manifold_Muon/config/wandb-sweep/sweep-landingmuon_SkipQKretraction_grad.yaml 5
# Note: Dataset path should be manually set in the sweep config YAML file

SWEEP_CONFIG=${1:-/u/kan1/Manifold_Muon/config/wandb-sweep/sweep-muon_warmup.yaml}
SWEEP_TIMES=${2:-3}

# Validate sweep config file exists
if [ ! -f "$SWEEP_CONFIG" ]; then
    echo "Error: Sweep config file not found: $SWEEP_CONFIG"
    exit 1
fi

cd ../slurm-files

echo "Submitting WandB Sweep job with:"
echo "  Sweep Config: $SWEEP_CONFIG"
echo "  Sweep Times: $SWEEP_TIMES"
echo ""

sbatch --export=SWEEP_CONFIG="$SWEEP_CONFIG",SWEEP_TIMES="$SWEEP_TIMES" sweep_model.slurm
