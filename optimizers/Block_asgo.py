import torch
import math
from optimizers.utils import *
from config import *
import pdb
from einops import rearrange
from optimizers.utils.utils import *
import math
from importlib import import_module

class Block_asgo(torch.optim.Optimizer):
    def __init__(self, params, names, cfg):
        square_inverse_lib = import_module('optimizers.utils.matrix_decom')
        self._matrix_power = getattr(square_inverse_lib, cfg.optimizer.inv_method)
        self.matalg_steps = cfg.optimizer.matalg_steps
        defaults = {'beta2': cfg.optimizer.beta2, 'lr': cfg.optimizer.learning_rate, 'r_damping':cfg.optimizer.r_damping, 'l_damping':cfg.optimizer.l_damping,
                    'momentum': cfg.optimizer.beta1, 'update_freq': cfg.optimizer.update_freq, 'weight_decay': cfg.optimizer.weight_decay}
        optim_groups = []
        self.update_normalization = cfg.optimizer.update_normalization
        for name, param in zip(names, params):
            state = {'name': name,
                     'params': param,}
            optim_groups.append(state)
        super().__init__(optim_groups, defaults)
        self.wqk_names = {"to_q", "to_k"} if cfg.optimizer.qk_layer else {}
        try:
            self.n_heads = cfg.model.heads
        except:
            self.n_heads = cfg.model.n_head
    
    def step(self, closure = None):
        for group in self.param_groups:
            name = group['name']
            r_damping = group['r_damping']
            l_damping = group['l_damping']
            momentum = group['momentum']
            lr = group['lr']
            update_freq = group['update_freq']
            beta2 = group['beta2']
            wd = group['weight_decay']
            N = self.matalg_steps
            for p in group['params']:
                state = self.state[p]
                if any(qkname in name for qkname in self.wqk_names) and p.ndim > 1:
                    grad = rearrange(p.grad.data, 'n (h d) -> h n d', h = self.n_heads)
                elif any(convname in name for qkname in self.wqk_names) and p.ndim > 1:
                    pass 
                else:
                    grad = p.grad.data
                if grad.ndim == 1:
                    # Under 1D case, we don't have G^TG preconditioner as normalization
                    if len(state) == 0:
                        state['momentum_buffer'] = torch.zeros_like(grad, memory_format = torch.preserve_format)
                        state['precond_r'] = torch.tensor(0.0).to(grad.device)
                        state['precond_l'] = torch.zeros_like(grad, memory_format = torch.preserve_format)
                        state['step'] = 0
                    state['momentum_buffer'].lerp_(grad, 1 - momentum)
                    state['precond_r'].mul_(beta2).add_(torch.sum(grad * grad), alpha = (1 - beta2))
                    state['precond_l'].mul_(beta2).addcmul_(grad, grad.conj(), value = (1 - beta2))
                    # state['precond'] = beta2 * state['precond'] + (1 - beta2) * norm
                    state['step'] += 1
                    update = state['precond_r'].add(r_damping).pow(-0.5) * state['precond_l'].div(state['precond_l'].norm()).add(l_damping).pow(-0.5) * state['momentum_buffer']
                    update.mul_(1 - beta2 ** state['step'] / (1 - momentum ** state['step']))
                elif grad.ndim == 2:
                    grad2 = grad.t() if grad.size(0) < grad.size(1) else grad
                    diag_dim, precond_dim = grad2.size(0), grad2.size(1)
                    assert diag_dim >= precond_dim, f'precond has larger dimension which may cause time complexity issue'
                    if len(state) == 0:
                        state['momentum_buffer'] = torch.zeros_like(grad2, memory_format = torch.preserve_format)
                        state['precond_l'] = torch.zeros(diag_dim).to(grad.device)
                        state['precond_r'] = torch.zeros(precond_dim, precond_dim).to(grad.device)
                        state['inverse_precond'] = torch.eye(precond_dim, precond_dim).to(grad.device)
                        state['step'] = 0
                    state['momentum_buffer'].lerp_(grad2, 1 - momentum)
                    state['precond_r'].lerp_(torch.mm(grad2.t(), grad2), 1 - beta2)
                    state['precond_l'].lerp_(torch.sum(grad2 * grad2, dim = 1), 1 - beta2)
                    if state['step'] % update_freq == 0:
                        inverse_precond_tmp = self._matrix_power(state['precond_r'] / state['precond_r'].norm(), eps = r_damping, N = self.matalg_steps)
                        if torch.isnan(inverse_precond_tmp).any() or torch.isinf(inverse_precond_tmp).any():
                            print(f'[WARNING] Step {state["step"]}: NaN/Inf detected in parameter "{name}". Skipping inverse_precond update.')
                        else:
                            state['inverse_precond'].copy_(inverse_precond_tmp)
                            # We can only do the bias reduction in the inverse precond
                            state['inverse_precond'].mul_(1 - beta2 ** (state['step'] + 1))
                        del inverse_precond_tmp
                    state['step'] += 1
                    update = state['momentum_buffer'] @ state['inverse_precond']
                    if self.update_normalization:
                        update.div_(update.norm())
                    update = state['precond_l'].mul(state['precond_l'].norm()).add(l_damping).pow(-0.5).unsqueeze(1) * update
                    update.mul_(max(1, p.data.size(0) / p.grad.size(1)) ** 0.5 / (1 - momentum ** state['step']) ** 0.5)
                    update = update.t() if grad.size(0) < grad.size(1) else update
                # elif grad.ndim == 3:
                #     # This is unfinished 
                #     pass
                #     assert self.n_heads != 1, f"Head number import incorrectly"
                #     precond_dim, diag_dim = grad.size(-2), grad.size(-1) if grad.size(-2) < grad.size(-1) else grad.size(-1), grad.size(-2)
                #     if len(state) == 0:
                #         state['momentum_buffer'] = torch.zeros_like(grad, memory_format = torch.preserve_format)
                #         state['precond_diag'] = torch.zeros(grad.size(0), diag_dim).to(grad.device)
                #         state['precond'] = torch.zeros(grad.size(0), dim, dim).to(grad.device)
                #         state['inverse_precond'] = torch.zeros(dim, dim).to(grad.device)
                #         state['step'] = 0
                else:
                    raise ValueError('Missing Training Param')
                    # state['momentum_buffer'].lerp_(grad, 1 - beta2)
                    # h, d, n = grad.size()
                    # l = torch.einsum('hij, hkj -> h', grad, grad)
                    # state['L'].mul_(beta2).add_(l.div_(l.sum()).unsqueeze(1), alpha = 1 - beta2)
                    # state['R_0'].lerp_(torch.einsum('hij, hkj -> ik', grad, grad), 1 - beta2)
                    # state['R_1'].lerp_(torch.einsum('hji, hjk -> ik', grad, grad), 1 - beta2)
                    # if state['step'] % update_freq == 0:
                    #     state['inverse_R_0'].copy_(_matrix_power(state['R_0'], -0.5, eps))
                    #     state['inverse_R_1'].copy_(_matrix_power(state['R_1'], -0.5, eps))
                    # lk = state['L'].pow(-0.5)
                    # threshold = torch.topk(lk.view(-1), lk.size(0) // self.eta, largest = False).values
                    # try:
                    #     lk = torch.clip(lk, max = threshold[-1])
                    # except:
                    #     lk = torch.clip(lk, max = 100)
                    # update = lk * grad.view(h, -1)
                    # update = update.view(-1,n) @ state['inverse_R_1']
                    # update = rearrange(update, '(h d) n -> h n d', h = h).contiguous()
                    # update = state['inverse_R_0'].t() @ update.view(-1, d).t()
                    # update = rearrange(update, 'd (h n)-> (h d) n', h = h)
                p.data.add_(update, alpha = -group['lr'])
                if wd > 0:
                    p.data.mul_(1 - wd * lr) 


    # @torch.no_grad()
    # def StateWarmup(self):
    #     for group in self.param_groups:
    #         for p in group['params']:
    #             state = self.state[p]
    #             grad = p.grad
    #             if grad.ndim == 1:
    #                 if len(state) == 0:
    #                     state['momentum_buffer'] = torch.zeros_like(grad, memory_format = torch.preserve_format)
    #                     state['precond_diag'] = torch.zeros_like(grad, memory_format = torch.preserve_format)
    #                     state['precond'] = 0.0
    #                     state['step'] = 0
    #                 state['momentum_buffer'].lerp_(grad, 1 - group['momentum'])
    #                 norm = torch.sum(grad * grad).item()
    #                 state['precond_diag'].mul_(group['beta2']).addcmul_(grad, grad.conj(), value = (1 - group['beta2']) / norm)
    #                 state['precond'] = group['beta2'] * state['precond'] + (1 - group['beta2']) * norm
    #                 state['step'] += 1
    #             elif grad.ndim == 2:
    #                 grad2 = grad.t() if grad.size(0) < grad.size(1) else grad
    #                 diag_dim, precond_dim = grad2.size(0), grad2.size(1)
    #                 if len(state) == 0:
    #                     state['momentum_buffer'] = torch.zeros_like(grad2, memory_format = torch.preserve_format)
    #                     state['precond_diag'] = torch.zeros(diag_dim).to(grad.device)
    #                     state['precond'] = torch.zeros(precond_dim, precond_dim).to(grad.device)
    #                     state['inverse_precond'] = torch.eye(precond_dim).to(grad.device)
    #                     state['step'] = 0
    #                 state['momentum_buffer'].lerp_(grad2, 1 - group['beta2'])
    #                 precond_temp = torch.mm(grad2.t(), grad2)
    #                 diag_temp = torch.mm(grad2, grad2.t()).diag() / grad2.norm() ** 2
    #                 state['precond'].lerp_(precond_temp, 1 - group['beta2'])
    #                 state['precond_diag'].lerp_(diag_temp, 1 - group['beta2'])
    #                 state['step'] += 1