import torch
from optimizers.utils import *
from config import *
from einops import rearrange
from optimizers.utils.utils import *
from optimizers.utils.matrix_decom import zeropower_via_newtonschulz5
import math
from importlib import import_module
import logging

    
class ES_asgo(torch.optim.Optimizer):
    #  function initializes the optimizer with the model's parameters and some hyperparameters from args.
    def __init__(self, params, names, cfg):
        square_inverse_lib = import_module('optimizers.utils.matrix_decom')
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
                        state['v'] = torch.zeros_like(grad, memory_format=torch.preserve_format)
                        state['step'] = 0
                    state['momentum_buffer'].lerp_(grad, 1 - momentum)
                    state['v'].lerp_(grad * grad, 1 - group['beta2'])
                    state['step'] += 1
                    scale = math.sqrt(1 - group['beta2'] ** state['step']) / (1 - group['momentum'] ** state['step'])
                    update = state['momentum_buffer'] / state['v'].add(eps).sqrt()
                elif grad.ndim == 2:
                    grad2 = grad.t()if grad.size(-1) > grad.size(-2) else grad
                    if len(state) == 0:
                        state['momentum_buffer'] = torch.zeros_like(grad2, memory_format=torch.preserve_format)
                        state['second_moment'] = torch.zeros(grad2.size(-1), grad2.size(-1)).to(grad2.device)
                        state['U'] = torch.zeros(grad2.size(-1), grad2.size(-1)).to(grad2.device)
                        state['diag_correction'] = torch.zeros(grad2.size(-1)).to(grad2.device)
                        state['step'] = 0
                    state['momentum_buffer'].lerp_(grad2, 1 - momentum)
                    state['U'].lerp_(torch.mm(grad2.t(), grad2) , 1 - beta2)
                    if state['step'] % update_freq == 0:
                        # print(f'Now update the projection matrix U at step {state["step"]}')
                        U, _, _ = torch.linalg.svd(state['second_moment'])
                        state['U'].copy_(U)
                        del U, _
                    # update x d_out / d_in
                    alpha = max(1, grad.size(-2) / grad.size(-1))**0.5
                    assert not torch.allclose(state['U'], torch.zeros_like(state['U'], memory_format = torch.preserve_format)), f'Projection matrix U is all zeros'
                    s = (grad2 @ state['U']).diag().pow(2)
                    state['diag_correction'].lerp_(s, 1 - beta2)
                    muon_update = zeropower_via_newtonschulz5(state['momentum_buffer'], steps = 5)
                    grafting = muon_update.norm()
                    del muon_update
                    update = state['momentum_buffer'] @ (state['diag_correction'] + eps).pow(-0.5).diag() @ state['U'].t()
                    grafting = grafting / update.norm()
                    update = alpha * update.t() if grad.size(-1) > grad.size(-2) else alpha * update
                    update = grafting * update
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
                if wd > 0:
                    p.mul_(1 - group['lr'] * wd)
                p.add_(update, alpha=-group['lr'] * alpha)

        
    
    @torch.no_grad()
    def StateWarmup(self):
        for group in self.param_groups:
            for p in group['params']:
                state = self.state[p]
                grad = p.grad
                if grad.ndim == 2:
                    grad2 = grad.t() if grad.size(-1) > grad.size(-2) else grad
                    if len(state) == 0:
                        state['momentum_buffer'] = torch.zeros_like(grad2, memory_format=torch.preserve_format)
                        state['precond'] = torch.zeros(grad2.size(1), grad.size(1)).to(grad.device)
                        state['inverse_precond'] = torch.eye(grad2.size(1), grad2.size(1)).to(grad.device)
                        state['step'] = 0
                    state['momentum_buffer'].lerp_(grad, 1 - group['momentum'])
                    state['precond'].lerp_(torch.mm(grad2, grad2.t()) , 1 - group['beta2'])
                    state['step'] += 1
                