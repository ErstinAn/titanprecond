#!/bin/bash
# Setup script for rustbpe environment
# This script installs Rust toolchain and builds the rustbpe package required for nanochat

set -e  # Exit on error

echo "=========================================="
echo "rustbpe Environment Setup"
echo "=========================================="
echo ""

# Check if Python is available
echo "[1/5] Checking Python environment..."
if command -v python &> /dev/null; then
    PYTHON_VERSION=$(python --version 2>&1)
    echo "✓ Python found: $PYTHON_VERSION"
else
    echo "✗ Python not found!"
    echo ""
    echo "Please load a Python module first. Examples:"
    echo "  module load python/miniforge3_pytorch/2.7.0"
    echo "  module load python3"
    echo "  conda activate <your_env>"
    echo ""
    exit 1
fi

# Check PyTorch
if python -c "import torch" 2>/dev/null; then
    TORCH_VERSION=$(python -c "import torch; print(torch.__version__)")
    echo "✓ PyTorch found: $TORCH_VERSION"
else
    echo "⚠ Warning: PyTorch not found, but continuing..."
fi
echo ""

# Install Rust if not already installed
if ! command -v rustc &> /dev/null; then
    echo "[2/5] Installing Rust toolchain..."
    echo "This will install Rust to ~/.cargo"
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
    source "$HOME/.cargo/env"
    echo "✓ Rust installed successfully"
else
    echo "[2/5] Rust already installed"
    source "$HOME/.cargo/env"
    rustc --version
fi
echo ""

# Install maturin (Rust-Python build tool)
echo "[3/5] Installing maturin..."
pip install --user maturin patchelf
echo "✓ maturin and patchelf installed"
echo ""

# Build rustbpe wheel
echo "[4/5] Building rustbpe package..."
# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR/rustbpe"
maturin build --release
echo "✓ rustbpe wheel built successfully"
echo ""

# Install rustbpe wheel
echo "[5/5] Installing rustbpe package..."
WHEEL_FILE=$(ls -t target/wheels/*.whl | head -1)
echo "Installing: $WHEEL_FILE"
pip install --user --force-reinstall "$WHEEL_FILE"
echo "✓ rustbpe package installed"
echo ""

# Verify installation
echo "=========================================="
echo "Verifying installation..."
echo "=========================================="
python -c "import rustbpe; print('✓ rustbpe import successful')"
python -c "from nanochat.tokenizer import get_tokenizer; print('✓ nanochat.tokenizer import successful')"
echo ""

echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo ""
echo "To use rustbpe in future sessions, make sure to:"
echo "1. Load your Python environment (with PyTorch)"
echo "2. Source Rust environment (if using Rust tools): source ~/.cargo/env"
echo ""
echo "You can now run the training scripts:"
echo "  sbatch slurm_muon_adamw.sh"
echo "  sbatch slurm_spectral_scale.sh"
echo ""
echo "Note: Make sure to update SLURM scripts with your Python module/environment!"
echo ""
