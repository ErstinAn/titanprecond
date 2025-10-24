#!/usr/bin/env python
"""
Quick test script to verify the environment is correctly set up.

Run this after running setup_rustbpe.sh to ensure everything works.

Usage:
    module load python/miniforge3_pytorch/2.7.0
    python test_environment.py
"""

import sys

def test_imports():
    """Test that all required imports work."""
    print("=" * 60)
    print("Testing Environment Setup")
    print("=" * 60)
    print()

    tests_passed = 0
    tests_failed = 0

    # Test 1: rustbpe
    print("[1/8] Testing rustbpe import...", end=" ")
    try:
        import rustbpe
        print("✓ PASS")
        tests_passed += 1
    except ImportError as e:
        print(f"✗ FAIL: {e}")
        tests_failed += 1

    # Test 2: nanochat tokenizer
    print("[2/8] Testing nanochat.tokenizer import...", end=" ")
    try:
        from nanochat.tokenizer import get_tokenizer
        print("✓ PASS")
        tests_passed += 1
    except ImportError as e:
        print(f"✗ FAIL: {e}")
        tests_failed += 1

    # Test 3: PyTorch
    print("[3/8] Testing PyTorch import...", end=" ")
    try:
        import torch
        print(f"✓ PASS (version {torch.__version__})")
        tests_passed += 1
    except ImportError as e:
        print(f"✗ FAIL: {e}")
        tests_failed += 1

    # Test 4: WandB
    print("[4/8] Testing wandb import...", end=" ")
    try:
        import wandb
        print(f"✓ PASS (version {wandb.__version__})")
        tests_passed += 1
    except ImportError as e:
        print(f"✗ FAIL: {e}")
        tests_failed += 1

    # Test 5: nanochat GPT model
    print("[5/8] Testing nanochat.gpt import...", end=" ")
    try:
        from nanochat.gpt import GPT, GPTConfig
        print("✓ PASS")
        tests_passed += 1
    except ImportError as e:
        print(f"✗ FAIL: {e}")
        tests_failed += 1

    # Test 6: SpectralMuon optimizer
    print("[6/8] Testing SpectralMuon optimizer import...", end=" ")
    try:
        from nanochat.spectral_muon import SpectralMuon
        print("✓ PASS")
        tests_passed += 1
    except ImportError as e:
        print(f"✗ FAIL: {e}")
        tests_failed += 1

    # Test 7: SCALE optimizer
    print("[7/8] Testing SCALE optimizer import...", end=" ")
    try:
        from nanochat.scale import SCALE
        print("✓ PASS")
        tests_passed += 1
    except ImportError as e:
        print(f"✗ FAIL: {e}")
        tests_failed += 1

    # Test 8: Training scripts
    print("[8/8] Testing training script imports...", end=" ")
    try:
        import scripts.train_muon_adamw
        import scripts.train_spectral_scale
        print("✓ PASS")
        tests_passed += 1
    except ImportError as e:
        print(f"✗ FAIL: {e}")
        tests_failed += 1

    print()
    print("=" * 60)
    print(f"Test Results: {tests_passed}/{tests_passed + tests_failed} passed")
    print("=" * 60)
    print()

    if tests_failed == 0:
        print("✓ All tests passed! Environment is correctly set up.")
        print()
        print("You can now run training scripts:")
        print("  sbatch slurm_muon_adamw.sh")
        print("  sbatch slurm_spectral_scale.sh")
        return 0
    else:
        print(f"✗ {tests_failed} test(s) failed. Please run setup_rustbpe.sh")
        print()
        print("To fix:")
        print("  ./setup_rustbpe.sh")
        return 1

if __name__ == "__main__":
    exit_code = test_imports()
    sys.exit(exit_code)
