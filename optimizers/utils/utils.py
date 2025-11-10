from importlib import import_module
from optimizers.utils.scheduler import *
from optimizers.scale import SCALE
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

def get_lr_scheduler(optimizer, cfg, total_steps):

    # Warmup from near-zero (1/warmup_steps of target lr) to full learning rate
    warmup_steps = cfg.train.warmup_steps
    warmup_start_factor = cfg.train.warmup_factor
    if warmup_steps > 0:
        warmupscheduler = scheduler.LinearLR(optimizer, start_factor=warmup_start_factor, end_factor=1.0, total_iters=warmup_steps)
    else:
        warmupscheduler = None
    lr_scheduler = scheduler.CosineAnnealingLR(optimizer, T_max = (total_steps - warmup_steps), eta_min = cfg.train.min_lr)
    if warmupscheduler is not None:
        lr_scheduler = scheduler.SequentialLR(
            optimizer,
            schedulers = [warmupscheduler, lr_scheduler],
            milestones = [warmup_steps]
        )
    return lr_scheduler

def get_optimizer_and_lr_scheduler(model, cfg, total_steps):
    real_model = model.module if hasattr(model, "module") else model
    matrix_params, matrix_names, emb_params, lm_head_params = real_model.get_parameter_groups()

    # matrix_params, matrix_names, emb_params, lm_head_params = model.module.get_parameter_groups()
    col_norm_params = emb_params + lm_head_params
    # This is only for debugging
    # matrix_params = matrix_params + lm_head_params
    # for name, param in model.named_parameters():
    #     if param.requires_grad:
    #         if 'emb' in name.lower() or param.ndim == 1:
    #             Adam_params.append(param)
    #         else:
    #             other_params.append(param)
    #             other_names.append(name)
    assert len(col_norm_params) >= 1, "No embedding and lm_head parameters found in the model."
    optimizers_list = []
    if cfg.optimizer.optimizer_name != 'muon':
        emb_optimizer = SCALE(
            emb_params,
            ['wte'],
            cfg,
            is_embed=True,
        )
        optimizers_list.append(emb_optimizer)
        output_optimizer = SCALE(
            lm_head_params,
            ['lm_head'],
            cfg,
            is_output=True,
        )
        optimizers_list.append(output_optimizer)
    else:
        col_optimizer = torch.optim.AdamW(
            col_norm_params,
            lr=cfg.optimizer.learning_rate,
            betas=(0.9, 0.99),
            weight_decay=0.1,
            eps=1e-8,
        )
        optimizers_list.append(col_optimizer)

    if matrix_params:
        qk_params, qk_names = [], []
        other_params, other_names = [], []

        # Split Q/K and other layers
        for pname, p in zip(matrix_names, matrix_params):
            lname = pname.lower()
            if ".attn.c_q." in lname or ".attn.c_k." in lname:
                qk_params.append(p)
                qk_names.append(pname)
            else:
                other_params.append(p)
                other_names.append(pname)

        # Muon for Q/K
        if len(qk_params) > 0:
            from optimizers.muon import muon
            qk_optimizer = muon(qk_params, qk_names, cfg)
            optimizers_list.append(qk_optimizer)

        # AdamW-MSign for other
        if len(other_params) > 0:
            from optimizers.adamw_msign import adamw_msign
            other_optimizer = adamw_msign(other_params, other_names, cfg)
            optimizers_list.append(other_optimizer)

    optimizer = MultiOptimizer(optimizers_list)
    lr_scheduler_list = []
    for opt in optimizer.optimizers:
        lr_scheduler = get_lr_scheduler(opt, cfg, total_steps=total_steps)
        lr_scheduler_list.append(lr_scheduler)
    print('There are {} optimizers'.format(len(optimizers_list)))
    return optimizer, lr_scheduler_list
