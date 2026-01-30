# Manifold_Muon Project Context

## Project Overview

**Manifold_Muon** is a research codebase dedicated to training Large Language Models (LLMs) using advanced manifold-based optimization algorithms. The primary focus is on the **Muon** family of optimizers (MomentUm Orthogonalized by Newton-schulz) and its variants (e.g., `landing_muon`), which apply updates on the Stiefel manifold or utilize spectral conditioning to enhance training stability and performance.

### Key Features
*   **Novel Optimizers:** Implementations of `muon`, `landing_muon` (with retraction strategies like `msign`, `landing`, `mclip`), `lagragian_muon`, and `manifold_muon`.
*   **Model Support:** Architectures for GPT-2, NanoGPT, and LLaMA (ranging from 60M to 1B parameters).
*   **HPC Ready:** Built-in support for SLURM job scheduling and Distributed Data Parallel (DDP) training.
*   **Experiment Tracking:** integrated with Weights & Biases (WandB).
*   **Configuration:** Uses Hydra for flexible and modular experiment configuration.

## Directory Structure

*   `config/`: Hydra configuration files (YAML).
    *   `dataset/`: Dataset configs (e.g., `openwebtext`, `shakespeare_char`).
    *   `model/`: Model architecture configs (e.g., `gpt2`, `llama_1b`).
    *   `optimizer/`: Optimizer hyperparameters (e.g., `landing_muon`, `muon`).
    *   `train_config.yaml`: Main training configuration.
*   `optimizers/`: Core implementation of manifold optimizers.
    *   `muon.py`: Base Muon optimizer using Newton-Schulz orthogonalization.
    *   `landing_muon.py`: Advanced Muon variant with landing/retraction terms.
    *   `scale.py`: SCALE optimizer for embeddings/heads.
*   `src/`: Source code for models and utilities.
    *   `model/`: LLM definitions (`gpt_model.py`, `llama_model.py`).
    *   `utils/`: Data loading, monitoring, and NaN detection.
*   `script/`: Shell scripts for easy job submission (`submit_train_slurm.sh`).
*   `slurm-files/`: SLURM batch scripts (`train_model.slurm`).
*   `main.py`: Primary training entry point.
*   `main-sweep.py`: Entry point for hyperparameter sweeps.

## Building and Running

### Prerequisites
*   Python environment with PyTorch (see `requirements.txt`).
*   Access to an HPC environment (SLURM) is assumed for the provided scripts, but local execution is possible.

### Key Commands

**1. Install Dependencies:**
```bash
python -m pip install --user -r requirements.txt
```

**2. Run Training (Local / Debug):**
```bash
# Direct execution using torchrun
python -m torch.distributed.run \
    --standalone \
    --nproc_per_node=<num_gpus> \
    main.py \
    dataset=openwebtext \
    model=gpt2 \
    optimizer=landing_muon \
    train.wandb_project=debug
```

**3. Run Training (SLURM Wrapper):**
```bash
cd script
./submit_train_slurm.sh <model> <dataset> <optimizer> <wandb_project> [dataset_path]
# Example:
# ./submit_train_slurm.sh gpt2 openwebtext landing_muon my-project
```

**4. Run Training (Direct SLURM):**
```bash
cd slurm-files
sbatch --export=MODEL=gpt2,DATASET=openwebtext,OPTIMIZER=landing_muon,WANDB_PROJECT=debug train_model.slurm
```

## Configuration (Hydra)

Configuration is managed via `config/train_config.yaml` and sub-configs. You can override parameters via the command line.

**Common Overrides:**
*   `optimizer.learning_rate=0.005`
*   `optimizer.retraction=msign` (or `landing`, `mclip`)
*   `model.init=stiefel`
*   `train.use_bf16=true`

## Development Conventions

*   **Optimizer Implementation:** New optimizers should likely inherit from `torch.optim.Optimizer` and follow the pattern in `optimizers/muon.py`, handling parameter groups and orthogonalization steps (often using `zeropower_via_PolarExpress` or `zeropower_via_newtonschulz5`).
*   **Mixed Precision:** The codebase heavily utilizes BFloat16 (`train.use_bf16`). Ensure operations (especially custom optimizer logic) are compatible or cast explicitly.
*   **Parameter Handling:** Optimizers often distinguish between ≥2D parameters (weights) and 1D parameters (biases/norms), applying manifold updates only to the former.
*   **Logging:** Use `wandb.log()` for metrics. The `TrainingMonitor` class in `src/utils/monitor_utils.py` handles detailed spectral norm monitoring.
