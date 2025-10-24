#!/bin/bash
# Fix PyTorch environment by removing local installations
# This script removes locally installed torch packages and uses system-provided versions

set -e

echo "=========================================="
echo "Fixing PyTorch Environment"
echo "=========================================="

# Load system modules first
echo "Loading system modules..."
module load python/miniforge3_pytorch/2.7.0

echo ""
echo "Current Python: $(which python)"
echo "Python version: $(python --version)"

# Remove locally installed torch packages
echo ""
echo "Removing locally installed torch packages..."
python -m pip uninstall -y torch torchvision torchaudio 2>/dev/null || echo "No local torch packages found or already removed"

echo ""
echo "Verifying system torch..."
python -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'PyTorch location: {torch.__file__}')
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'NCCL available: {torch.distributed.is_nccl_available()}')
if torch.cuda.is_available():
    print(f'CUDA version: {torch.version.cuda}')
    print(f'GPU count: {torch.cuda.device_count()}')
"

echo ""
echo "=========================================="
echo "Environment Fixed!"
echo "=========================================="
echo ""
echo "You can now run training jobs."
