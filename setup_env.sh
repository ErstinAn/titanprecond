#!/bin/bash

# BASGO LLM Training Environment Setup
# For first-time setup on NCSA Delta system
# Run this script ONCE to set up your environment

set -e

echo "=========================================="
echo "BASGO LLM Training Environment Setup"
echo "=========================================="

# Load required system modules
echo "Loading system modules..."
module load cuda/12.4.0
module load python/miniforge3_pytorch/2.7.0

echo "System modules loaded:"
echo "  CUDA: $(module list cuda 2>&1 | grep cuda || echo 'Not loaded')"
echo "  Python: $(which python)"
echo "  Python version: $(python --version)"

# Install required packages to user directory
echo ""
echo "Installing packages to ~/.local ..."
echo "This may take a few minutes..."

python -m pip install --user -r requirements.txt

# Verify critical packages
echo ""
echo "Verifying installation..."
python -c "
import sys
critical_packages = ['torch', 'transformers', 'hydra', 'omegaconf', 'wandb', 'datasets']

print('Package verification:')
all_good = True
for pkg in critical_packages:
    try:
        module = __import__(pkg)
        version = getattr(module, '__version__', 'unknown')
        location = getattr(module, '__file__', 'unknown')
        if '/.local/' in location or '/site-packages/' in location:
            print(f'  ✅ {pkg:<15} v{version}')
        else:
            print(f'  ⚠️  {pkg:<15} v{version} (unexpected location)')
    except ImportError:
        print(f'  ❌ {pkg:<15} FAILED')
        all_good = False

if all_good:
    print('\\n🎉 Environment setup complete!')
    print('You can now run LLM training jobs.')
else:
    print('\\n❌ Some packages failed to install.')
    print('Please check the error messages above.')
"

echo ""
echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. You can now run training with:"
echo "   sbatch --export=MODEL=gpt2,DATASET=openwebtext,OPTIMIZER=muon train_model.slurm"
echo ""
echo "2. To install additional packages in the future:"
echo "   module load cuda/12.4.0 python/miniforge3_pytorch/2.7.0"
echo "   python -m pip install --user package_name"
echo ""
echo "3. No need to run this setup script again!"