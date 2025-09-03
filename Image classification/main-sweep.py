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
import pdb
import wandb



def train_sweep(model, optimizer, lr_scheduler, cfg, train_loader):
    model.train()
    for _, (inputs, targets) in enumerate(train_loader):
        inputs, targets = inputs.to(cfg.train.device), targets.to(cfg.train.device)
        optimizer.zero_grad()
        outputs = model(inputs)
        creterion = nn.CrossEntropyLoss()
        loss = creterion(outputs, targets)
        loss.backward()
        optimizer.step()
        lr_scheduler.step()
    return

with torch.no_grad():
    def validate_sweep(model, cfg, valid_loader):
        model.eval()
        epoch_val_loss = 0
        epoch_val_acc = 0
        for _, (inputs, targets) in enumerate(valid_loader):
            inputs, targets = inputs.to(cfg.train.device), targets.to(cfg.train.device)
            outputs = model(inputs)
            creterion = nn.CrossEntropyLoss()
            loss = creterion(outputs, targets)
            acc = (outputs.argmax(1) == targets).float().mean()
            epoch_val_loss += loss
            epoch_val_acc += acc
        return epoch_val_acc/len(valid_loader)

@hydra.main(config_path="config", config_name="train_config", version_base="1.2")
def main(cfg: DictConfig):
    hydra_cfg = hydra.core.hydra_config.HydraConfig.get()
    wandb.init(
        entity = 'AdaShampoo',
        project=f'{cfg.model.model_name}_{cfg.dataset.dataset_name}',
        name=f'{cfg.optimizer.optimizer_name} Tuning',
        dir = hydra_cfg.runtime.output_dir
    )
    # Set the Tuning hyperparameters
    if 'lr' in wandb.config:
        cfg.optimizer.learning_rate = wandb.config.lr
    if 'weight_decay' in wandb.config:
        cfg.optimizer.weight_decay = wandb.config.weight_decay
    if 'beta1' in wandb.config:
        cfg.optimizer.beta1 = wandb.config.beta1
    if 'beta2' in wandb.config:
        cfg.optimizer.beta2 = wandb.config.beta2
    if 'damping' in wandb.config:
        cfg.optimizer.damping = wandb.config.damping
    if 'update_freq' in wandb.config:
        cfg.optimizer.update_freq = wandb.config.update_freq
    if 'warmup_steps' in wandb.config:
        cfg.train.warmup_steps = wandb.config.warmup_steps
    if 'warmup_factor' in wandb.config:
        cfg.train.warmup_factor = wandb.config.warmup_factor


    OmegaConf.resolve(cfg)
    if cfg.train.randomlized == True:
        seed_everything(cfg.train.seed)
    # Set plot for wandb
    print('===== Train process starts =====')
    print(f'Model: {cfg.model.model_name}, Dataset: {cfg.dataset.dataset_name}, Optimizer: {cfg.optimizer.optimizer_name}')
    train_loader, test_loader = load_train_test_loaders(cfg)
    model = get_classify_network(cfg).to(cfg.train.device)
    # print_paramwise_parameters(model)
    optimizer, lr_scheduler = get_optimizer_and_lr_scheduler(model, train_loader, cfg, total_steps = len(train_loader) * cfg.train.epochs)
    for _ in range(cfg.train.epochs):
        try:
            train_sweep(model, optimizer, lr_scheduler, cfg, train_loader)
            val_epoch_acc = validate_sweep(model, cfg, test_loader)
            wandb.log({"val_epoch_acc": val_epoch_acc})
        except:
            wandb.log({"val_epoch_acc": 0.0})
            raise Exception("Error in training")


if __name__ == "__main__":
    main()