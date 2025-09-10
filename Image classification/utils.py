"""Utility functions for ImageNet ViT training."""

import os
import random
import logging
from typing import Dict, Tuple, Optional, Any
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, Subset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, _LRScheduler
from torchvision import transforms
from torchvision.datasets import ImageFolder
import wandb

from models.vit import create_vit_model


def seed_everything(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_logger(rank: int, name: str = 'training') -> logging.Logger:
    """Setup logger for distributed training."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    # Only rank 0 logs to console
    if rank == 0:
        handler = logging.StreamHandler()
        handler.setLevel(logging.INFO)
        formatter = logging.Formatter(
            '[%(asctime)s][%(name)s][%(levelname)s] - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    
    return logger


class DistributedEvalSampler(torch.utils.data.Sampler):
    """Distributed sampler for evaluation that ensures all data is covered."""
    
    def __init__(self, dataset, num_replicas=None, rank=None):
        if num_replicas is None:
            num_replicas = dist.get_world_size() if dist.is_initialized() else 1
        if rank is None:
            rank = dist.get_rank() if dist.is_initialized() else 0
        
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.num_samples = len(range(rank, len(self.dataset), num_replicas))
    
    def __iter__(self):
        indices = list(range(self.rank, len(self.dataset), self.num_replicas))
        return iter(indices)
    
    def __len__(self):
        return self.num_samples


def get_imagenet_transforms(
    split: str,
    image_size: int = 224,
    resize_size: int = 256,
    use_randaugment: bool = False,
    ) -> transforms.Compose:
    """Get data transformations for ImageNet."""
    
    # ImageNet normalization
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    
    if split == 'train':
        transform_list = [
            transforms.RandomResizedCrop(
                image_size,
                scale=(0.08, 1.0),
                ratio=(0.75, 4.0/3.0)
            ),
            transforms.RandomHorizontalFlip(),
        ]
        
        if use_randaugment:
            # Add RandAugment if needed
            from torchvision.transforms import RandAugment
            transform_list.append(RandAugment())
        
        transform_list.extend([
            transforms.ToTensor(),
            normalize,
        ])
    else:
        transform_list = [
            transforms.Resize(resize_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            normalize,
        ]
    
    return transforms.Compose(transform_list)


def get_imagenet_dataloaders(
    cfg: Any,
    world_size: int = 1,
    rank: int = 0,
    use_ddp: bool = False,
    ) -> Dict[str, DataLoader]:
    """Create all ImageNet data loaders including eval_train split."""
    
    data_dir = Path(cfg.dataset.data_dir)
    batch_size = cfg.train.batch_size
    num_workers = cfg.dataset.num_workers
    
    dataloaders = {}
    
    # Training data loader
    train_transform = get_imagenet_transforms(
        'train',
        cfg.dataset.image_size,
        cfg.dataset.resize_size,
        cfg.dataset.use_randaugment,
    )
    
    train_dataset = ImageFolder(
        data_dir / 'train',
        transform=train_transform
    )
    
    if use_ddp:
        train_sampler = torch.utils.data.distributed.DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True
        )
        shuffle = False
    else:
        train_sampler = None
        shuffle = True
    
    dataloaders['train'] = DataLoader(
        train_dataset,
        batch_size=batch_size // world_size if use_ddp else batch_size,
        shuffle=shuffle,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True if num_workers > 0 else False,
    )
    
    # Evaluation transforms (same for all eval splits)
    eval_transform = get_imagenet_transforms(
        'val',
        cfg.dataset.image_size,
        cfg.dataset.resize_size,
        False,
    )
    
    # Eval_train data loader (subset of training data for evaluation)
    eval_train_dataset = ImageFolder(
        data_dir / 'train',
        transform=eval_transform
    )
    
    # Create a subset for eval_train (first 51200 samples after shuffling)
    indices = list(range(len(eval_train_dataset)))
    random.Random(42).shuffle(indices)  # Fixed seed for consistency
    eval_train_indices = indices[:cfg.dataset.num_eval_train_examples]
    eval_train_subset = Subset(eval_train_dataset, eval_train_indices)
    
    if use_ddp:
        eval_train_sampler = DistributedEvalSampler(
            eval_train_subset,
            num_replicas=world_size,
            rank=rank
        )
    else:
        eval_train_sampler = None
    
    dataloaders['eval_train'] = DataLoader(
        eval_train_subset,
        batch_size=cfg.dataset.eval_batch_size // world_size if use_ddp else cfg.dataset.eval_batch_size,
        shuffle=False,
        sampler=eval_train_sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=True if num_workers > 0 else False,
    )
    
    # Validation data loader
    val_dataset = ImageFolder(
        data_dir / 'val',
        transform=eval_transform
    )
    
    if use_ddp:
        val_sampler = DistributedEvalSampler(
            val_dataset,
            num_replicas=world_size,
            rank=rank
        )
    else:
        val_sampler = None
    
    dataloaders['validation'] = DataLoader(
        val_dataset,
        batch_size=cfg.dataset.eval_batch_size // world_size if use_ddp else cfg.dataset.eval_batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=True if num_workers > 0 else False,
    )
    
    # Test data loader (if test set exists)
    test_dir = data_dir / 'test'
    if test_dir.exists():
        test_dataset = ImageFolder(
            test_dir,
            transform=eval_transform
        )
        
        if use_ddp:
            test_sampler = DistributedEvalSampler(
                test_dataset,
                num_replicas=world_size,
                rank=rank
            )
        else:
            test_sampler = None
        
        dataloaders['test'] = DataLoader(
            test_dataset,
            batch_size=cfg.dataset.eval_batch_size // world_size if use_ddp else cfg.dataset.eval_batch_size,
            shuffle=False,
            sampler=test_sampler,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=False,
            persistent_workers=True if num_workers > 0 else False,
        )
    
    return dataloaders


def get_vit_model(cfg: Any, device: torch.device) -> nn.Module:
    """Initialize ViT model with configuration."""
    
    model = create_vit_model(
        variant=cfg.model.variant,
        num_classes=cfg.model.num_classes,
        dropout_rate=cfg.model.dropout_rate,
        use_glu=cfg.model.use_glu,
        use_post_layer_norm=cfg.model.use_post_layer_norm,
    )
    
    model = model.to(device)
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model created with {num_params / 1e6:.2f}M parameters")
    
    return model


class WarmupCosineScheduler(_LRScheduler):
    """Learning rate scheduler with warmup and cosine annealing."""
    
    def __init__(
        self,
        optimizer,
        warmup_steps: int,
        total_steps: int,
        min_lr: float = 0.0,
        last_epoch: int = -1,
    ):
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)
    
    def get_lr(self):
        if self.last_epoch < self.warmup_steps:
            # Linear warmup
            factor = self.last_epoch / self.warmup_steps
            return [base_lr * factor for base_lr in self.base_lrs]
        else:
            # Cosine annealing
            progress = (self.last_epoch - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            factor = 0.5 * (1.0 + np.cos(np.pi * progress))
            return [
                self.min_lr + (base_lr - self.min_lr) * factor
                for base_lr in self.base_lrs
            ]


def get_optimizer_and_scheduler(
    model: nn.Module,
    cfg: Any,
    total_steps: int,
    ) -> Tuple[torch.optim.Optimizer, _LRScheduler]:
    """Create optimizer and learning rate scheduler."""
    
    # Create optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=cfg.optimizer.lr,
        betas=(cfg.optimizer.beta1, cfg.optimizer.beta2),
        weight_decay=cfg.optimizer.weight_decay,
        eps=cfg.optimizer.eps,
    )
    
    # Create scheduler
    warmup_steps = int(cfg.optimizer.warmup_ratio * total_steps)
    scheduler = WarmupCosineScheduler(
        optimizer,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        min_lr=cfg.optimizer.min_lr,
    )
    
    return optimizer, scheduler


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_ddp: bool = False,
    ) -> Dict[str, float]:
    """Evaluate model on a dataset split."""
    
    model.eval()
    
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(dataloader):
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Calculate accuracy
            _, predicted = torch.max(outputs, 1)
            correct = (predicted == labels).sum().item()
            
            total_loss += loss.item() * images.size(0)
            total_correct += correct
            total_samples += images.size(0)
    
    # Aggregate metrics across GPUs if using DDP
    if use_ddp:
        metrics_tensor = torch.tensor(
            [total_loss, total_correct, total_samples],
            dtype=torch.float32,
            device=device
        )
        dist.all_reduce(metrics_tensor)
        total_loss, total_correct, total_samples = metrics_tensor.tolist()
    
    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples
    
    return {
        'loss': avg_loss,
        'accuracy': accuracy,
        'top1_error': 1.0 - accuracy,
    }


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: _LRScheduler,
    epoch: int,
    step: int,
    best_accuracy: float,
    checkpoint_dir: Path,
    is_best: bool = False,
    use_ddp: bool = False,
    ):
    """Save training checkpoint."""
    
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # Get model state dict
    if use_ddp:
        model_state = model.module.state_dict()
    else:
        model_state = model.state_dict()
    
    checkpoint = {
        'epoch': epoch,
        'step': step,
        'model_state_dict': model_state,
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_accuracy': best_accuracy,
    }
    
    # Save latest checkpoint
    checkpoint_path = checkpoint_dir / 'checkpoint_latest.pth'
    torch.save(checkpoint, checkpoint_path)
    
    # Save best checkpoint if needed
    if is_best:
        best_path = checkpoint_dir / 'checkpoint_best.pth'
        torch.save(checkpoint, best_path)
    
    # Save periodic checkpoint
    if step % 10000 == 0:
        periodic_path = checkpoint_dir / f'checkpoint_step_{step}.pth'
        torch.save(checkpoint, periodic_path)


def load_checkpoint(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[_LRScheduler] = None,
    checkpoint_path: str = None,
    use_ddp: bool = False,
    ) -> Dict[str, Any]:
    """Load training checkpoint."""
    
    if not os.path.exists(checkpoint_path):
        print(f"No checkpoint found at {checkpoint_path}")
        return {
            'epoch': 0,
            'step': 0,
            'best_accuracy': 0.0,
        }
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # Load model state
    if use_ddp:
        model.module.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint['model_state_dict'])
    
    # Load optimizer state
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    # Load scheduler state
    if scheduler is not None:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    return {
        'epoch': checkpoint.get('epoch', 0),
        'step': checkpoint.get('step', 0),
        'best_accuracy': checkpoint.get('best_accuracy', 0.0),
    }


class AverageMeter:
    """Computes and stores the average and current value."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(output: torch.Tensor, target: torch.Tensor, topk=(1,)) -> list:
    """Computes the accuracy over the k top predictions."""
    
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        
        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        
        return res