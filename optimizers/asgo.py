import torch
from optimizers.utils import *
from config import *
from einops import rearrange
from optimizers.utils.utils import *
from optimizers.utils.matrix_decom import zeropower_via_newtonschulz5
import pdb
import math
from importlib import import_module
import logging

    
class asgo(torch.optim.Optimizer):
    #  function initializes the optimizer with the model's parameters and some hyperparameters from args.
    def __init__(self, params, names, cfg):
        square_inverse_lib = import_module('optimizers.utils.matrix_decom')
        self._matrix_power = getattr(square_inverse_lib, cfg.optimizer.inv_method)
        self.matalg_steps = cfg.optimizer.matalg_steps
        self.allign_type = cfg.optimizer.allign_type
        assert self.allign_type in ['RMS', 'induced-RMS', 'none', 'muon_grafting'], f'Invalid allign_type {self.allign_type}'
        defaults = {'beta2': cfg.optimizer.beta2, 'lr': cfg.optimizer.learning_rate, 'eps': cfg.optimizer.damping, 
                    'momentum': cfg.optimizer.beta1, 'update_freq': cfg.optimizer.update_freq, 'weight_decay': cfg.optimizer.weight_decay,
                    'precond_side': cfg.optimizer.precond_side}
        optim_groups = []
        for name, param in zip(names, params):
            state = {
                'name': name,
                'params': param,
            }
            optim_groups.append(state)
        super().__init__(optim_groups, defaults)
        self.wqk_names = {"to_q", "to_k"} if cfg.optimizer.qk_layer else {}
        self.n_heads = cfg.model.n_head

    @torch.no_grad()
    def step(self, closure = None):
        for group in self.param_groups:
            eps = group['eps']
            momentum = group['momentum']
            update_freq = group['update_freq']
            beta2 = group['beta2']
            wd = group['weight_decay']
            name = group['name']
            for p in group['params']:
                state = self.state[p]
                if any(qkname in name for qkname in self.wqk_names) and p.ndim > 1:
                    grad = rearrange(p.grad, 'n (h d) -> h n d', h = self.n_heads)
                else:
                    grad = p.grad
                assert grad.ndim >= 2, f'1D parameter and embedding should be handled by AdamW'
                if grad.ndim == 2:
                    m, n = grad.size(0), grad.size(1)
                    
                    # Determine preconditioning side based on dimensions
                    # if m > n:
                    #     use_left_precond = False
                    # elif m < n:
                    #     use_left_precond = True
                    # else:  # m == n
                    #     use_left_precond = group['precond_side'] == 'left'

                    use_left_precond = group['precond_side'] == 'left'
                    
                    # Initialize state if needed
                    if len(state) == 0:
                        dim = m if use_left_precond else n
                        state['momentum_buffer'] = torch.zeros_like(grad, memory_format=torch.preserve_format)
                        state['precond'] = torch.zeros(dim, dim).to(grad.device)
                        state['inverse_precond'] = torch.zeros(dim, dim).to(grad.device)
                        state['step'] = 0
                        state['use_left_precond'] = use_left_precond
                    
                    # Update momentum buffer
                    state['momentum_buffer'].lerp_(grad, 1 - momentum)
                    
                    # Compute preconditioner matrix
                    if use_left_precond:
                        precond_tmp = torch.mm(grad, grad.t())  # m x m
                    else:
                        precond_tmp = torch.mm(grad.t(), grad)  # n x n
                    
                    state['precond'].lerp_(precond_tmp, 1 - beta2)
                    del precond_tmp
                    
                    # Update inverse preconditioner periodically
                    if state['step'] % update_freq == 0:
                        inverse_precond_tmp = self._matrix_power(state['precond'], eps=eps, N=self.matalg_steps)
                        if torch.isnan(inverse_precond_tmp).any() or torch.isinf(inverse_precond_tmp).any():
                            print(f'[WARNING] Step {state["step"]}: NaN/Inf detected in parameter "{name}". Skipping inverse_precond update.')
                        else:
                            state['inverse_precond'].copy_(inverse_precond_tmp)
                            update_time = (state['step'] // update_freq) + 1
                            state['inverse_precond'].mul_(math.sqrt(1 - beta2 ** update_time))
                        del inverse_precond_tmp
                    
                    assert not torch.allclose(state['inverse_precond'], torch.zeros_like(state['inverse_precond'])), f'Inverse precond is all zeros'
                    
                    # Apply preconditioning
                    if use_left_precond:
                        update = state['inverse_precond'] @ state['momentum_buffer']  # Left preconditioning
                    else:
                        update = state['momentum_buffer'] @ state['inverse_precond']  # Right preconditioning
                    if self.allign_type == 'RMS':
                        update.mul_((0.2 * math.sqrt(grad.size(0) * grad.size(1))) / (torch.linalg.matrix_norm(update, ord='fro').item()))
                    elif self.allign_type == 'induced-RMS':
                        update.mul_(math.sqrt(grad.size(0)) / (math.sqrt(grad.size(1)) * torch.linalg.matrix_norm(update, ord=2).item()))
                    elif self.allign_type == 'muon_grafting':
                        muon_update = zeropower_via_newtonschulz5(state['momentum_buffer'], steps = 5)
                        grafting = muon_update.norm() / update.norm()
                        alpha = max(1, grad.size(-2) / grad.size(-1))**0.5
                        update = alpha * grafting * update
                    else: # none
                        pass
                    state['step'] += 1
                else:
                    raise ValueError('Missing Training Param')
                alpha = 1 / (1 - momentum ** state['step'])
                if wd > 0: 
                    p.mul_(1 - group['lr'] * wd)
                p.add_(update, alpha=-group['lr'] * alpha)
                
    
    # @torch.no_grad()
    # def StateWarmup(self):
    #     for group in self.param_groups:
    #         for p in group['params']:
    #             state = self.state[p]
    #             grad = p.grad
    #             if grad.ndim == 2:
    #                 m, n = grad.size(0), grad.size(1)
                    
    #                 # Determine preconditioning side based on dimensions
    #                 if m > n:
    #                     use_left_precond = False
    #                 elif m < n:
    #                     use_left_precond = True
    #                 else:  # m == n
    #                     use_left_precond = group['precond_side'] == 'left'
                    
    #                 # Initialize state if needed
    #                 if len(state) == 0:
    #                     dim = m if use_left_precond else n
    #                     state['momentum_buffer'] = torch.zeros_like(grad, memory_format=torch.preserve_format)
    #                     state['precond'] = torch.zeros(dim, dim).to(grad.device)
    #                     state['inverse_precond'] = torch.eye(dim).to(grad.device)
    #                     state['step'] = 0
    #                     state['use_left_precond'] = use_left_precond
                    
    #                 # Update momentum buffer
    #                 state['momentum_buffer'].lerp_(grad, 1 - group['momentum'])
                    
    #                 # Compute preconditioner matrix
    #                 if use_left_precond:
    #                     precond_tmp = torch.mm(grad, grad.t())  # m x m
    #                 else:
    #                     precond_tmp = torch.mm(grad.t(), grad)  # n x n
                    
    #                 state['precond'].lerp_(precond_tmp, 1 - group['beta2'])
    #                 del precond_tmp
                