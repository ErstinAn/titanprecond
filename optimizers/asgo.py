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
        defaults = {'beta2': cfg.optimizer.beta2, 'lr': cfg.optimizer.learning_rate, 'eps': cfg.optimizer.damping, 
                    'momentum': cfg.optimizer.beta1, 'update_freq': cfg.optimizer.update_freq, 'weight_decay': cfg.optimizer.weight_decay}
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
                if grad.ndim == 1:
                    if len(state) == 0:
                        state["momentum_buffer"] = torch.zeros_like(grad, memory_format=torch.preserve_format)
                        state['precond'] = 0.0
                        state['step'] = 0
                    state['momentum_buffer'].lerp_(grad, 1 - momentum)
                    state['precond'] = state['precond'] * beta2 + (1 - beta2) * torch.sum(grad * grad).item()
                    state['step'] += 1
                    update = math.sqrt(1 - beta2 ** state['step']) * math.pow(state['precond'] + eps, -0.5) * state['momentum_buffer']
                elif grad.ndim == 2:
                    if len(state) == 0:
                        dim = grad.size(0) if grad.size(0) < grad.size(1) else grad.size(1)
                        state['momentum_buffer'] = torch.zeros_like(grad, memory_format=torch.preserve_format)
                        state['precond'] = torch.zeros(dim, dim).to(grad.device)
                        state['inverse_precond'] = torch.zeros(dim, dim).to(grad.device)
                        state['step'] = 0
                    state['momentum_buffer'].lerp_(grad, 1 - momentum)
                    precond_tmp = torch.mm(grad, grad.t()) if grad.size(0) < grad.size(1) else torch.mm(grad.t(), grad) 
                    state['precond'].lerp_(precond_tmp, 1 - beta2)
                    del precond_tmp
                    if state['step'] % update_freq == 0:
                        # print(f'Now update the inverse precond at step {state["step"]}')
                        inverse_precond_tmp = self._matrix_power(state['precond'], eps = eps, N = self.matalg_steps)
                        if torch.isnan(inverse_precond_tmp).any() or torch.isinf(inverse_precond_tmp).any():
                            print(f'[WARNING] Step {state["step"]}: NaN/Inf detected in parameter "{name}". Skipping inverse_precond update.')
                        else:
                            state['inverse_precond'].copy_(inverse_precond_tmp)
                            update_time = (state['step'] // update_freq) + 1
                            state['inverse_precond'].mul_(math.sqrt(1 - beta2 ** update_time))
                        del inverse_precond_tmp
                    # update x d_out / d_in
                    alpha = max(1, grad.size(-2) / grad.size(-1))**0.5
                    muon_update = zeropower_via_newtonschulz5(state['momentum_buffer'], steps = 5)
                    assert torch.allclose(state['inverse_precond'], torch.zeros_like(state['inverse_precond'], device = grad.device)) == False, f'Inverse precond is all zeros'
                    update = state['inverse_precond'] @ state['momentum_buffer'] if grad.size(0) < grad.size(1) else state['momentum_buffer'] @ state['inverse_precond']
                    grafting = muon_update.norm() / update.norm()
                    update = alpha * grafting * update
                    state['step'] += 1
                # elif grad.ndim == 3:
                #     # Tensor Case is Unfinished
                #     print('ndim = 3 case which is unfinished!!!')
                #     if len(state) == 0:
                #         dim = grad.size(-2) if grad.size(-2) < grad.size(-1) else grad.size(-1)
                #         state['momentum_buffer'] = torch.zeros_like(grad, memory_format=torch.preserve_format)
                #         state['precond'] = torch.zeros(grad.size(0), dim, dim).to(grad.device)
                #         # I = eps * torch.eye(grad.size(-1), device = grad.device)
                #         state['inverse_precond'] = torch.zeros_like(state['precond'], memory_format=torch.preserve_format)
                #     state['precond'].lerp_(torch.einsum('k n i,k n j -> kij', grad, grad), 1 - beta2)
                #     if state['step'] % update_freq == 0:
                #         state['inverse_R'].copy_(_matrix_power(state['R'], eps = eps, N = 10))
                #     alpha = max(1, (p.data.size(-2) / p.data.size(-1)))**0.5
                #     update = torch.einsum('kni,kij->knj', state['momentum_buffer'], state['inverse_R'])
                #     update = rearrange(alpha * update, 'h n d -> n (h d)')
                #     state['step'] += 1
                else:
                    raise ValueError('Missing Training Param')
                alpha = 1 / (1 - momentum ** state['step'])
                p.add_(update, alpha=-group['lr'] * alpha)
                if wd > 0:
                    p.mul_(1 - group['lr'] * wd)
    
    @torch.no_grad()
    def StateWarmup(self):
        for group in self.param_groups:
            for p in group['params']:
                state = self.state[p]
                grad = p.grad
                if grad.ndim == 2:
                    if len(state) == 0:
                        dim = grad.size(0) if grad.size(0) < grad.size(1) else grad.size(1)
                        state['momentum_buffer'] = torch.zeros_like(grad, memory_format=torch.preserve_format)
                        state['precond'] = torch.zeros(dim, dim).to(grad.device)
                        state['inverse_precond'] = torch.eye(dim).to(grad.device)
                        state['step'] = 0
                    state['momentum_buffer'].lerp_(grad, 1 - group['momentum'])
                    precond_tmp = torch.mm(grad, grad.t()) if grad.size(0) < grad.size(1) else torch.mm(grad.t(), grad) 
                    state['precond'].lerp_(precond_tmp, 1 - group['beta2'])
                    del precond_tmp
                    # state['step'] += 1
    # @torch.no_grad()
    # def InvsersePrecond_Init(self):
    #     for group in self.param_groups:
    #         for p in group['params']:
    #             state = self.state[p]
    #             grad = p.grad
    #             if grad.ndim == 2:
    #                 state['inverse_precond'].copy_(self._matrix_power(state['precond'], 1e-6, self.matalg_steps))
    #                 state['inverse_precond'].mul_(math.sqrt(1 - group['beta2'] ** state['step']))
                