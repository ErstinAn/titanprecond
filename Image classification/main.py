import sys
import hydra
from omegaconf import DictConfig, OmegaConf
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import torch
import torch.nn as nn
from classification.utils.data_utils import load_train_test_loaders
from classification.utils.utils import *
from optimizers.utils import *
from optimizers.utils.utils import get_optimizer_and_lr_scheduler
from optimizers.utils.ddp_verification import verify_data_distribution, verify_model_sync
import wandb  
import time
import datetime
from torch.nn.parallel import DistributedDataParallel
from torch import distributed as dist
from torch.distributed.elastic.multiprocessing.errors import record
import math
import pdb
import warnings

def debug_print(msg):
    local_rank = os.environ.get("LOCAL_RANK", "?")
    pid = os.getpid()
    print(f"[RANK {local_rank}, PID {pid}] {msg}", flush=True)

def train(epoch, model, criterion, optimizer, lr_scheduler, cfg, train_loader, run, device = 'cuda'):
    model.train()
    epoch_acc = 0
    epoch_loss = 0
    for batch_idx, (inputs, targets) in enumerate(train_loader):
        inputs, targets = inputs.to(cfg.train.device), targets.to(cfg.train.device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        if cfg.train.global_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.global_clip_value)
        optimizer.step()
        lr_scheduler.step()
        acc = (outputs.argmax(1) == targets).float().mean()
        epoch_acc += acc
        epoch_loss += loss
        if cfg.train.verbose and (batch_idx + 1) % (cfg.train.train_verbose_step) == 0:
            print(f'\r[{cfg.optimizer.optimizer_name}] Step: {batch_idx + 1} in Epoch {epoch + 1}, '
              f'step_loss: {loss:.3f}, '
              f'step_acc: {acc * 100:.3f},'
              f'Epoch_Loss: {epoch_loss/(batch_idx + 1):.3f}, '
              f'Epoch_Acc: {epoch_acc/(batch_idx + 1) * 100:.3f}', 
              end='\r\n', flush=True)
        wandb.log({
            "train_step_loss": loss,
            'train_step': epoch * len(train_loader) + batch_idx
        })
        wandb.log({
            "lr": optimizer.param_groups[0]['lr'],
            'train_step': epoch * len(train_loader) + batch_idx
        })
    return epoch_loss/len(train_loader), epoch_acc/len(train_loader)

with torch.no_grad():
    def validate(epoch, model, criterion, cfg, valid_loader):
        model.eval()
        print('Validating...')
        epoch_val_loss = 0
        epoch_val_acc = 0
        for batch_idx, (inputs, targets) in enumerate(valid_loader):
            inputs, targets = inputs.to(cfg.train.device), targets.to(cfg.train.device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            acc = (outputs.argmax(1) == targets).float().mean()
            epoch_val_loss += loss
            epoch_val_acc += acc
            if (batch_idx + 1) % (cfg.train.val_verbose_step) == 0:
                print(f'\r[{cfg.optimizer.optimizer_name}] Step: {batch_idx + 1} in Epoch {epoch + 1}, '
                f'step_loss: {loss:.3f}, '
                f'step_acc: {acc * 100:.3f}, '
                f'Val Loss: {epoch_val_loss/(batch_idx + 1):.3f}, '
                f'Val Acc: {epoch_val_acc/(batch_idx + 1) * 100:.3f}',
                end='\r\n', flush=True)
            wandb.log({
                "val_step_acc": acc,
                'val_step': epoch * len(valid_loader) + batch_idx
            })
        return epoch_val_loss/len(valid_loader), epoch_val_acc/len(valid_loader)

@hydra.main(config_path="config", config_name="train_config", version_base="1.2")
def main(cfg: DictConfig):
    timestamp = datetime.datetime.now().strftime("%m%d_%H%M")
    hydra_cfg = hydra.core.hydra_config.HydraConfig.get()
    wandb.init(
        entity = 'AdaShampoo',
        # project=f'Train {cfg.model.model_name} on {cfg.dataset.dataset_name}',
        project='AdaShampoo',
        name=f'{cfg.optimizer.optimizer_name}_{timestamp}',
        reinit=True,
        resume="never",  # 显式禁止恢复
        dir = hydra_cfg.runtime.output_dir
    )
    wandb.config.update(OmegaConf.to_container(cfg, resolve=True), allow_val_change=True)
    if cfg.train.randomlized == True:
        seed_everything(cfg.train.seed)
    # Set plot for wandb
    wandb_plot()
    print('===== Train process starts =====')
    print(f'Model: {cfg.model.model_name}, Dataset: {cfg.dataset.dataset_name}, Optimizer: {cfg.optimizer.optimizer_name}')
    train_loader, test_loader = load_train_test_loaders(cfg)
    model = get_classify_network(cfg).to(cfg.train.device)
    criterion = nn.CrossEntropyLoss()
    # print_paramwise_parameters(model)
    optimizer, lr_scheduler = get_optimizer_and_lr_scheduler(model, train_loader, cfg, total_steps = len(train_loader) * cfg.train.epochs)
    train_start_time = time.time()
    for epoch in range(cfg.train.epochs):
        print('\nEpoch: %d' % epoch)
        train_epoch_loss, _ = train(epoch, model, criterion, optimizer, lr_scheduler, cfg, train_loader)
        epoch_time = time.time() - train_start_time
        _, val_epoch_acc = validate(epoch, model, criterion, cfg, test_loader)
        wandb.log({
             "val_epoch_acc": val_epoch_acc,
            "train_epoch_loss": train_epoch_loss
        }, step = epoch)
        wandb.log({
            "val_epoch_time_acc": val_epoch_acc,
            "train_epoch_time_loss": train_epoch_loss,
            "epoch_time": epoch_time
        })


if __name__ == "__main__":
    wandb.login(key='8617cedd3e7d7fb43dddae8a5012433c8ec64b05', relogin=True)
    main()