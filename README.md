# Manifold_Muon

This repository contains the code for Riemannian Muon. It provides a framework for training and evaluating Large Language Models (LLMs) using various optimizers, with a special focus on manifold-based techniques.

## Getting Started

### Prerequisites

-   Python 3.8+
-   PyTorch (installed via system module)
-   CUDA 12.4.0

### Installation

1.  **Clone the repository:**

    ```bash
    git clone https://github.com/ErstinAn/Manifold_Muon.git
    cd Manifold_Muon
    ```

2.  **Install the required packages:**

    ```bash
    pip install -r requirements.txt
    ```

### How to Run

#### Configuration

The training configuration is defined in YAML files located in the `LLMmodels/config` directory. Please refer to the config files for supported models and datasets. The main configuration file is `train_config.yaml`, which includes defaults for the dataset, model, and optimizer.

You can override the default configurations from the command line.

#### Training Command

Use the following command to run a training session. The `dataset`, `model`, and `optimizer` arguments are required. Available configurations are located in the `LLMmodels/config` directory.

```bash
python -m torch.distributed.run \
    --standalone \
    --nproc_per_node=4 \
    main.py \
    dataset=${DATASET} \
    model=${MODEL} \
    train.wandb_project=${WANDB_PROJECT} \
    optimizer=${OPTIMIZER} \
    optimizer.learning_rate=0.01 \
    optimizer.retraction=\'msign\' \
    train.monitor_interval=200
```

To run a training job on a SLURM cluster, you can use the `train_model.slurm` script. You can specify the model, dataset, optimizer, and WandB project as environment variables.

```bash
sbatch --export=MODEL=gpt2,DATASET=openwebtext,OPTIMIZER=riemann_muon,WANDB_PROJECT=my-project train_model.slurm
```

This command will launch a training job with the GPT-2 model on the OpenWebText dataset, using the `riemann_muon` optimizer. The results will be logged to the `my-project` project on Weights & Biases.

## Project Structure

```
Manifold_Muon/
├── LLMmodels/
│   ├── config/         # Hydra configuration files
│   ├── model/          # LLM model implementations (GPT-2, LLaMA)
│   ├── slurm-files/    # SLURM submission scripts
│   ├── utils/          # Utility functions for data loading, monitoring, etc.
│   └── main.py         # Main training script
├── optimizers/
│   ├── utils/          # Utility functions for optimizers
│   ├── adamw.py        # AdamW optimizer
│   ├── muon.py         # Muon optimizer
│   ├── riemann_muon.py # Riemannian (Landing) Muon optimizer
│   ├── landing_muon.py # Landing Muon optimizer
│   ├── lagrange_muon.py# Lagrange Muon optimizer
│   ├── manifold_muon.py# Manifold Muon optimizer by Jeremy
│   └── scale.py        # Scaling for optimizers
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

## Optimizers

This project includes several optimizers implemented in the `optimizers` directory:

-   **AdamW**: A standard AdamW optimizer.
-   **Muon**: An implementation of Muon that skips Nesterov momentum.
-   **Riemannian Muon**: An implementation of the Msign/Landing of the rGrad.
-   **Projected Muon**: An implementation of the Alternative Projection Muon.
-   **Landing Muon**: A new implementation of the Muon update with Landing/Msign retraction optimizer.
-   **Manifold Muon**: An implementation of the Dual Ascent method proposed in the blog 'https://thinkingmachines.ai/blog/modular-manifolds/#the-shape-of-a-manifold-optimizer'
The optimizers can be selected in the training configuration.

## Oct.6 updates:
- Implemented manifold Muon optimizer based on Jeremy Bernstein's blog post, using dual variable ascent.
- Corrected the Riemannian Gradient computation in `riemann_muon.py` to follow Algorithm 4.
- Enforced that weight matrices must be tall (m >= n) in both `riemann_muon.py` and `manifold_muon.py`.
- Added an `alignment` parameter to optimizers for scaling updates.
- Added new sweep configurations for `riemann_muon` and `manifold_muon` optimizers.
- Added monitoring for the optimizer's update step, including SVD metrics, to WandB.

## Oct.17 updates:
- **Optimizer Updates**:
    - Implemented `landing_muon.py`, Use Landing/Msign to retract the parameter back to stiefel manifold after the Muon update. To choose the retraction method: change 'retraction' in Manifold_Muon/LLMmodels/config/optimizer/landing_muon.yaml
    - Added `scale.py` follow Algorithm in https://arxiv.org/pdf/2506.16659 with momentum
    - Updated `manifold_muon.py`: An implementation of the Dual Ascent method proposed in the blog 'https://thinkingmachines.ai/blog/modular-manifolds/#the-shape-of-a-manifold-optimizer'
    - Added `projected_muon.py`: An implementation of the Alternative Projection Muon.
- **Model Updates (gpt_model.py)**:
    - Added Stiefel manifold initialization for weight matrices (`init='stiefel'`).
    - Implemented a configurable option to enable/disable normalization layers throughout the model.
    - Change the GPT-2 model implementation to the repo 'https://github.com/karpathy/nanochat/blob/master/nanochat/gpt.py'
- **Key Configuration Update**:
    - 'Manifold_Muon/LLMmodels/config/optimizer/landing_muon.yaml': `retraction=landing` use Landing retraction, `retraction=msign` use msign retraction
    - 'Manifold_Muon/LLMmodels/config/train_config.yaml': `normalized_training=True` use SCALE optimizer train lm_head and embedding otherwise use AdamW
    - '/u/kan1/Manifold_Muon/LLMmodels/config/model/gpt2.yaml': `normalize= True` keep RMS normalization ortherwise remove all RMS normalization in the model
    - '/u/kan1/Manifold_Muon/LLMmodels/config/model/gpt2.yaml': `init = stiefel` initialize weight as an Ortho matrix 
## License

This project is licensed under the MIT License. See the `LICENSE` file for details.