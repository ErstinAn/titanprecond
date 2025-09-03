# BASGO - Block-wise Adaptive Shampoo with Gradient Optimization

A research repository focused on advanced optimization algorithms, particularly Block-wise Adaptive Shampoo-based optimizers (ASGO, Block-ASGO, ES-ASGO) and their variants for training deep neural networks.

## Overview

BASGO implements state-of-the-art second-order optimization methods with a focus on:
- Adaptive preconditioning techniques
- Block-wise optimization strategies
- Ensemble methods for improved convergence
- Support for multiple domains: NLP, Computer Vision, and Speech Recognition

## Repository Structure

```
BASGO/
├── optimizers/          # Core optimizer implementations
│   ├── asgo.py         # Adaptive Shampoo with Gradient Optimization
│   ├── Block_asgo.py   # Block-wise ASGO variant
│   ├── ES_asgo.py      # Ensemble ASGO variant
│   ├── dasgo.py        # Distributed ASGO
│   └── utils/          # Optimizer utilities
├── LLMmodels/          # Language model training
├── Image classification/ # Vision model training  
├── finetune/           # Fine-tuning scripts
└── Similarity/         # Model similarity analysis
```

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### Training Language Models
```bash
python LLMmodels/main.py dataset=openwebtext model=nanogpt optimizer=asgo
```

### Training Vision Models
```bash
python "Image classification/main.py" dataset=cifar10 model=resnet50 optimizer=asgo
```

### Multi-GPU Training
```bash
python -m torch.distributed.run --standalone --nproc_per_node=4 LLMmodels/main.py \
    dataset=openwebtext model=nanogpt optimizer=asgo train.DDP=True
```

## Key Features

- **Adaptive Optimization**: Dynamic learning rate and preconditioning
- **Block-wise Processing**: Efficient memory usage for large models
- **DDP Support**: Distributed training across multiple GPUs
- **Hydra Configuration**: Flexible experiment configuration
- **WandB Integration**: Comprehensive experiment tracking

## License

MIT License

## Citation

If you use this code in your research, please cite:
```
@software{basgo2024,
  title={BASGO: Block-wise Adaptive Shampoo with Gradient Optimization},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/BASGO}
}
```