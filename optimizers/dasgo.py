import torch
from optimizers.utils import *
from config import *
from einops import rearrange
import pdb
import math
from importlib import import_module

class dasgo(torch.optim.Optimizer):
    #  function initializes the optimizer with the model's parameters and some hyperparameters from args.
    def __init__(self, model, cfg):
        # Set the parameter name list
        defaults = {'beta2': cfg.optimizer.beta2, 'lr': cfg.optimizer.learning_rate, 'eps': cfg.optimizer.damping, 
                    'momentum': cfg.optimizer.beta1, 'weight_decay': cfg.optimizer.weight_decay}
        optim_groups = []
        params, names = get_paramwise_params(model)
        for name, param in zip(names, params):
            state = {
                'name': name,
                'params': param,
            }
            optim_groups.append(state)
        super().__init__(optim_groups, defaults)
        self.wqk_names = {"to_q", "to_k"} if cfg.optimizer.qk_layer else {}
        try:
            self.n_heads = cfg.model.heads
        except:
            self.n_heads = cfg.model.n_head

    
    def step(self, closure = None):
        for group in self.param_groups:
            eps = group['eps']
            momentum = group['momentum']
            lr = group['lr']
            beta2 = group['beta2']
            wd = group['weight_decay']
            name = group['name']
            for p in group['params']:
                state = self.state[p]
                if any(qkname in name for qkname in self.wqk_names) and p.ndim > 1:
                    grad = rearrange(p.grad.data, 'n (h d) -> h n d', h = self.n_heads)
                else:
                    grad = p.grad.data
                if grad.ndim == 1:
                    if len(state) == 0:
                        state["momentum_buffer"] = torch.zeros_like(grad, memory_format=torch.preserve_format)
                        state['precond'] = 0.0
                        state['step'] = 0
                    state['momentum_buffer'].lerp_(grad, 1 - momentum)
                    state['precond'] = state['precond'] * beta2 + (1 - beta2) * torch.sum(grad * grad).item()
                    state['step'] += 1
                    update = math.pow(state['precond'] + eps, -0.5) * state['momentum_buffer']
                if grad.ndim == 2:
                    if len(state) == 0:
                        dim = grad.size(1)
                        state['momentum_buffer'] = torch.zeros_like(grad, memory_format=torch.preserve_format)
                        state['precond'] = torch.zeros(dim).to(grad.device)
                        state['step'] = 0
                    state['momentum_buffer'].lerp_(grad, 1 - momentum)
                    state['precond'].lerp_(torch.sum(grad * grad, dim = 0, keepdim = False), 1 - beta2)
                    state['step'] += 1
                    alpha = max(1, p.size(-2) / p.size(-1)) ** 0.5
                    update = state['momentum_buffer'] * state['precond'].add(eps).pow(-0.5)
                    update = alpha * update
                if grad.ndim == 3:
                    if len(state) == 0:
                        state['momentum_buffer'] = torch.zeros_like(grad, memory_format=torch.preserve_format)
                        state['precond'] = torch.zeros(grad.size(0), 1, grad.size(-1)).to(grad.device)
                        state['step'] = 0
                    state['momentum'].lerp_(grad, 1 - momentum)
                    state['precond'].lerp_(torch.sum(grad * grad, dim = 1, keepdim = True), 1- beta2)
                    state['step'] += 1
                    alpha = max(1, p.size(-2) / p.size(-1)) ** 0.5
                    update = state['momentum_buffer'] * state['precond'].add(eps).pow(-0.5)
                    update = alpha * update
                    if any(qkname in name for qkname in self.wqk_names):
                        update = rearrange(update, 'h n d -> n (h d)')
                adjustment = math.sqrt(1 - beta2 ** state['step']) / (1 - momentum ** state['step'])
                p.data.add_(update, alpha=-group['lr'] * adjustment)
                if wd > 0:
                    p.data.mul_(1 - wd * lr)