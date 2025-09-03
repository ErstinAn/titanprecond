from importlib import import_module
from optimizers.utils.scheduler import *
import torch.nn as nn
import torch.optim.lr_scheduler as scheduler
import time
import logging
from torch import distributed as dist
import os
import glob

class LocalTimer:
    def __init__(self, device: torch.device):
        if device.type == 'cuda':
            self.sync = lambda: torch.cuda.synchronize(device=device)
        elif device.type == 'cpu':
            self.sync = lambda: torch.cpu.synchronize(device=device)
        self.start_time = None
        self.measurements = []
    
    def __enter__(self):
        self.sync()
        self.start_time = time.time()
        return self
    
    def __exit__(self, type, value, traceback):
        if traceback is None:
            self.sync()
            end_time = time.time()
            self.measurements.append(end_time - self.start_time)
        self.start_time = None

    def avg_elapsed(self):
        return sum(self.measurements) / len(self.measurements)
    
    def reset(self):
        self.measurements = []
        self.start_time = None

def setup_rank_logger(rank, logname):
    logger = logging.getLogger(f"optimizer_rank_{rank}")
    logger.setLevel(logging.DEBUG)
    fh = logging.FileHandler(logname + f"rank_{rank}.log")
    fh.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(fh)
    return logger

class MultiOptimizer:
    def __init__(self, optimizers):
        self.optimizers = optimizers
        self.param_groups = []
        for opt in optimizers:
            self.param_groups.extend(opt.param_groups)
    
    def step(self, closure = None):
        for opt in self.optimizers:
            opt.step(closure)
    
    def zero_grad(self, set_to_none=True):
        for opt in self.optimizers:
            opt.zero_grad(set_to_none)
    
    def state_dict(self):
        state_dict = {}
        for i,opt in enumerate(self.optimizers):
            state_dict[f'optimizer_{i}'] = opt.state_dict()
        return state_dict
    
    def load_state_dict(self, state_dict):
        for i, opt in enumerate(self.optimizers):
            if f'optimizer_{i}' in state_dict:
                opt.load_state_dict(state_dict[f'optimizer_{i}'])
    
    def add_param_group(self, param_group):
        if self.optimizers:
            return self.optimizers[0].add_param_group(param_group)
    
    def __getattr_(self, name):
        for opt in self.optimizers:
            if hasattr(opt, name):
                return getattr(opt, name)
        raise AttributeError(f"Optimizer {self.optimizers[0].__class__.__name__} has no attribute {name}")


def info_accumulate(model, criterion, optimizer, cfg, train_iter, logger = None):
    model.train()
    if cfg.train.logging == True:
        logger.info(f'==== Optimizer State Warmup Start! ==== \n')
    if cfg.train.DDP:
        # Get local_rank from environment variable set by torchrun
        # Initialize the process group
        rank = dist.get_rank()
        local_rank = rank % torch.cuda.device_count()
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
    else:
        rank = 0
        local_rank = 0
        device = torch.device(cfg.train.device)
    for _ in range(cfg.optimizer.StateWarmup_steps):
        for micro_step in range(cfg.train.gradient_accumulation_steps):
            inputs, targets = next(train_iter)
            inputs, targets = inputs.to(device), targets.to(device)
            if cfg.train.logging == True:
                logger.info(f'The first data from rank {rank} is {inputs[0,:10]} \n')
                logger.info(f'The second data from rank {rank} is {inputs[1,:10]}\n')
            if cfg.train.DDP:
                model.require_backward_grad_sync = (micro_step == cfg.train.gradient_accumulation_steps - 1)
            outputs = model(inputs)
            loss = criterion(outputs.view(-1,outputs.size(-1)), targets.view(-1))
            loss /= cfg.train.gradient_accumulation_steps
            loss.backward()
        del inputs, targets, outputs, loss
        if cfg.train.global_clip_value != 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.global_clip_value)
        optimizer.StateWarmup()
    # optimizer.InvsersePrecond_Init()

def get_lr_scheduler(optimizer, cfg, total_steps):
    if cfg.scheduler.name == 'steplr':
        lr_scheduler = scheduler.StepLR(optimizer, step_size = (total_steps // cfg.scheduler.decay_times), gamma = cfg.scheduler.decay_rate)
    elif cfg.scheduler.name == 'cosineannealinglr':
        lr_scheduler = scheduler.CosineAnnealingLR(optimizer, T_max = (total_steps - cfg.train.warmup_steps), eta_min = cfg.scheduler.eta_min * cfg.optimizer.learning_rate )
    elif cfg.scheduler.name == 'linearlr':
        lr_scheduler = scheduler.LinearLR(optimizer, start_factor = 1.0, end_factor = cfg.scheduler.factor, total_iters = (total_steps - cfg.train.warmup_steps))
    elif cfg.scheduler.name == 'onecyclelr':
        lr_scheduler = scheduler.OneCycleLR(optimizer, max_lr = cfg.optimizer.learning_rate, total_steps = total_steps, pct_start = cfg.scheduler.pct_start, div_factor= (1 / cfg.train.warmup_factor), final_div_factor= (1 /cfg.scheduler.factor))
    elif cfg.scheduler.name == 'Plateaulr':
        pass
    else:
        raise ValueError(f"Invalid scheduler: {cfg.scheduler.name} is not recognized.")
    
    if cfg.train.warmup_steps > 1:
        warmupscheduler = scheduler.LinearLR(optimizer, start_factor = cfg.train.warmup_factor, end_factor = 1.0, total_iters = cfg.train.warmup_steps)
    else:
        warmupscheduler = None

    if cfg.scheduler.name == 'onecyclelr':
        return lr_scheduler
    else:
        lr_scheduler = scheduler.SequentialLR(
            optimizer,
            schedulers = [warmupscheduler, lr_scheduler],
            milestones = [cfg.train.warmup_steps]
        )
    return lr_scheduler

def get_optimizer_and_lr_scheduler(model, criterion, train_iter, cfg, total_steps, logger = None):
    embedding_params = []
    other_params = []
    other_names = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            if 'emb' in name.lower():
                embedding_params.append(param)
            else:
                other_params.append(param)
                other_names.append(name)
    assert len(embedding_params) >= 1, "No embedding parameters found in the model."
    optimizers_list = []
    if embedding_params:
        embedding_optimizer = torch.optim.Adam(
            embedding_params,
            lr = cfg.train.embedding_learning_rate,
            betas=(0.9, 0.99),
        )
        optimizers_list.append(embedding_optimizer)
    
    if other_params:
        if cfg.optimizer.optimizer_name == 'adamw':
            optimizer = torch.optim.AdamW(
                other_params,
                lr = cfg.optimizer.learning_rate,
                betas=(cfg.optimizer.beta1, cfg.optimizer.beta2),
                weight_decay=cfg.optimizer.weight_decay,
                eps=cfg.optimizer.damping,
            )
        else:
            module = import_module(f'optimizers.{cfg.optimizer.optimizer_name}')
            optimizer_class = getattr(module, cfg.optimizer.optimizer_name)
            optimizer = optimizer_class(other_params, other_names, cfg)
        # if cfg.optimizer.StateWarmup_steps > 0 and hasattr(optimizer, 'StateWarmup'):
        #     print(f'Optimizer State Warmup is on!')
        #     info_accumulate(model, criterion, optimizer, cfg, train_iter, logger = logger)
        #     print(f'Optimizer State Warmup is done!')
        optimizers_list.append(optimizer)
    optimizer = MultiOptimizer(optimizers_list)
    lr_scheduler_list = []
    for opt in optimizer.optimizers:
        lr_scheduler = get_lr_scheduler(opt, cfg, total_steps = total_steps)
        lr_scheduler_list.append(lr_scheduler)
    print('There are {} optimizers'.format(len(optimizers_list)))
    return optimizer, lr_scheduler_list

def get_paramwise_params(model):
    paramwise_params = []
    paramwise_names = []
    seen_params = set()
    for name, param in model.named_parameters():
        if id(param) not in seen_params and param.requires_grad:
            paramwise_names += [name.lower()]
            paramwise_params += [param]
            seen_params.add(id(param))
    return paramwise_params, paramwise_names