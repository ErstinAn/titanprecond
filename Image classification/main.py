"""Main training script for ImageNet ViT classification."""

import os
import sys
import time
import datetime
from pathlib import Path
from typing import Dict, Any

import hydra
from omegaconf import DictConfig, OmegaConf
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.elastic.multiprocessing.errors import record
import wandb

from utils import (
    seed_everything,
    setup_logger,
    get_imagenet_dataloaders,
    get_vit_model,
    get_optimizer_and_scheduler,
    evaluate_model,
    save_checkpoint,
    load_checkpoint,
    AverageMeter,
    accuracy,
)


def setup_distributed():
    """Initialize distributed training."""
    if 'LOCAL_RANK' in os.environ:
        local_rank = int(os.environ['LOCAL_RANK'])
        global_rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        
        dist.init_process_group(
            backend='nccl',
            init_method='env://',
            world_size=world_size,
            rank=global_rank
        )
        
        torch.cuda.set_device(local_rank)
        device = torch.device('cuda', local_rank)
        
        return True, local_rank, global_rank, world_size, device
    else:
        return False, 0, 0, 1, torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def setup_wandb(cfg: DictConfig, rank: int) -> Any:
    """Initialize Weights & Biases logging."""
    if rank == 0:
        timestamp = datetime.datetime.now().strftime("%m%d_%H%M")
        run = wandb.init(
            project=cfg.train.wandb_project,
            name=f'ViT-{cfg.model.variant}_{timestamp}',
            config=OmegaConf.to_container(cfg, resolve=True),
            resume="never",
        )
        return run
    return None


def train_one_epoch(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    optimizer,
    scheduler,
    device: torch.device,
    epoch: int,
    cfg: DictConfig,
    logger,
    use_ddp: bool = False,
    rank: int = 0,
    world_size: int = 1,
) -> Dict[str, float]:
    """Train for one epoch."""
    
    model.train()
    
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    
    end = time.time()
    
    for batch_idx, (images, labels) in enumerate(dataloader):
        # Measure data loading time
        data_time.update(time.time() - end)
        
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        if cfg.train.global_clip_value > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.global_clip_value)
        
        optimizer.step()
        scheduler.step()
        
        # Measure accuracy and record loss
        acc1 = accuracy(outputs, labels, topk=(1,))
        
        # Update meters
        losses.update(loss.item(), images.size(0))
        top1.update(acc1[0].item(), images.size(0))
        
        # Measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()
        
        # Logging
        if batch_idx % cfg.train.train_verbose_step == 0 and rank == 0:
            logger.info(
                f'Epoch: [{epoch}][{batch_idx}/{len(dataloader)}]\t'
                f'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                f'Data {data_time.val:.3f} ({data_time.avg:.3f})\t'
                f'Loss {losses.val:.4f} ({losses.avg:.4f})\t'
                f'Acc@1 {top1.val:.3f} ({top1.avg:.3f})\t'
                f'LR {scheduler.get_last_lr()[0]:.6f}'
            )
    
    return {
        'train_loss': losses.avg,
        'train_acc1': top1.avg,
        'learning_rate': scheduler.get_last_lr()[0],
    }


@record
@hydra.main(version_base="1.2", config_path="config", config_name="config")
def main(cfg: DictConfig) -> None:
    """Main training function."""
    
    # Setup distributed training
    use_ddp, local_rank, global_rank, world_size, device = setup_distributed()
    
    # Set random seeds
    seed_everything(cfg.train.seed + global_rank)
    
    # Setup logger
    logger = setup_logger(global_rank, 'training')
    
    if global_rank == 0:
        logger.info("Starting ImageNet ViT training...")
        logger.info(f"Model: ViT {cfg.model.variant}, Dataset: {cfg.dataset.dataset_name}")
        logger.info(f"Using {'DDP' if use_ddp else 'single GPU'} training")
        logger.info(f"World size: {world_size}, Local rank: {local_rank}")
    
    # Setup WandB
    wandb_run = setup_wandb(cfg, global_rank)
    
    # Prepare data loaders
    logger.info("Loading datasets...")
    dataloaders = get_imagenet_dataloaders(cfg, world_size, global_rank, use_ddp)
    
    # Setup model
    logger.info("Creating model...")
    model = get_vit_model(cfg, device)
    
    if use_ddp:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)
    
    # Setup loss function
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    
    # Calculate total training steps
    steps_per_epoch = len(dataloaders['train'])
    total_epochs = cfg.train.train_steps // steps_per_epoch
    total_steps = total_epochs * steps_per_epoch
    
    if global_rank == 0:
        logger.info(f"Training for {total_epochs} epochs ({total_steps} steps)")
    
    # Setup optimizer and scheduler
    optimizer, scheduler = get_optimizer_and_scheduler(model, cfg, total_steps)
    
    # Load checkpoint if resuming
    start_epoch = 0
    best_acc1 = 0.0
    
    if cfg.train.resume_from_checkpoint and cfg.train.checkpoint_path:
        checkpoint_info = load_checkpoint(
            model, optimizer, scheduler, cfg.train.checkpoint_path, use_ddp
        )
        start_epoch = checkpoint_info['epoch']
        best_acc1 = checkpoint_info['best_accuracy']
        
        if global_rank == 0:
            logger.info(f"Resumed from epoch {start_epoch}, best accuracy: {best_acc1:.4f}")
    
    # Training loop
    for epoch in range(start_epoch, total_epochs):
        if use_ddp:
            dataloaders['train'].sampler.set_epoch(epoch)
        
        # Train one epoch
        train_metrics = train_one_epoch(
            model, dataloaders['train'], criterion, optimizer, scheduler,
            device, epoch, cfg, logger, use_ddp, global_rank, world_size
        )
        
        # Validation
        if (epoch + 1) % (cfg.train.val_iters // steps_per_epoch) == 0:
            logger.info("Running validation...")
            
            # Evaluate on eval_train split
            eval_train_metrics = evaluate_model(
                model, dataloaders['eval_train'], criterion, device, use_ddp
            )
            
            # Evaluate on validation split
            val_metrics = evaluate_model(
                model, dataloaders['validation'], criterion, device, use_ddp
            )
            
            if global_rank == 0:
                logger.info(
                    f'Validation Results - Epoch: [{epoch}]\t'
                    f'Eval_train Acc@1: {eval_train_metrics["accuracy"] * 100:.3f}\t'
                    f'Val Acc@1: {val_metrics["accuracy"] * 100:.3f}\t'
                    f'Val Loss: {val_metrics["loss"]:.4f}'
                )
                
                # Check if best model
                is_best = val_metrics["accuracy"] > best_acc1
                best_acc1 = max(val_metrics["accuracy"], best_acc1)
                
                # Log to WandB
                if wandb_run:
                    wandb_run.log({
                        'epoch': epoch,
                        'train_loss': train_metrics['train_loss'],
                        'train_acc1': train_metrics['train_acc1'],
                        'eval_train_acc1': eval_train_metrics['accuracy'] * 100,
                        'val_loss': val_metrics['loss'],
                        'val_acc1': val_metrics['accuracy'] * 100,
                        'learning_rate': train_metrics['learning_rate'],
                        'best_acc1': best_acc1 * 100,
                    })
                
                # Save checkpoint
                if cfg.train.save_checkpoints:
                    save_checkpoint(
                        model, optimizer, scheduler, epoch + 1,
                        (epoch + 1) * steps_per_epoch, best_acc1,
                        Path(cfg.train.checkpoint_dir),
                        is_best, use_ddp
                    )
                
                # Check if target reached
                if val_metrics['accuracy'] >= cfg.targets.validation_accuracy:
                    logger.info(f"Validation target reached: {val_metrics['accuracy']:.4f}")
        
        if use_ddp:
            dist.barrier()
    
    # Final evaluation
    if global_rank == 0:
        logger.info("Running final evaluation...")
        
        # Evaluate on all splits
        final_metrics = {}
        
        eval_train_metrics = evaluate_model(
            model, dataloaders['eval_train'], criterion, device, use_ddp
        )
        final_metrics['eval_train'] = eval_train_metrics
        
        val_metrics = evaluate_model(
            model, dataloaders['validation'], criterion, device, use_ddp
        )
        final_metrics['validation'] = val_metrics
        
        # Evaluate on test set if available
        if 'test' in dataloaders:
            test_metrics = evaluate_model(
                model, dataloaders['test'], criterion, device, use_ddp
            )
            final_metrics['test'] = test_metrics
        
        # Log final results
        logger.info("Final Results:")
        logger.info(f"Eval_train accuracy: {final_metrics['eval_train']['accuracy'] * 100:.4f}%")
        logger.info(f"Validation accuracy: {final_metrics['validation']['accuracy'] * 100:.4f}%")
        if 'test' in final_metrics:
            logger.info(f"Test accuracy: {final_metrics['test']['accuracy'] * 100:.4f}%")
        
        # Log to WandB
        if wandb_run:
            wandb_run.log({
                'final_eval_train_acc': final_metrics['eval_train']['accuracy'] * 100,
                'final_val_acc': final_metrics['validation']['accuracy'] * 100,
                'final_test_acc': final_metrics.get('test', {}).get('accuracy', 0) * 100,
            })
            
            wandb_run.finish()
        
        logger.info("Training completed!")
    
    # Cleanup
    if use_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()