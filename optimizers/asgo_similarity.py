import torch
from optimizers.utils import *
from config import *
from einops import rearrange
from optimizers.utils.utils import *
from optimizers.utils.matrix_decom import _matrix_inverse_root_newtonschulz, _matrix_inverse_root_newton, zeropower_via_newtonschulz5, _matrix_inverse_root_svd
import pdb
import math
from importlib import import_module
import logging

def cosine_similarity(A, B):
    return torch.trace(torch.mm(A.T, B)).item() / (A.norm().item() * B.norm().item())


    
class asgo_Similarity(torch.optim.Optimizer):
    #  function initializes the optimizer with the model's parameters and some hyperparameters from args.
    def __init__(self, params, names, cfg):
        square_inverse_lib = import_module('optimizers.utils.matrix_decom')
        self._matrix_power = getattr(square_inverse_lib, cfg.optimizer.inv_method)
        self.matalg_steps = cfg.optimizer.matalg_steps
        self.doubledoublemomentum = cfg.optimizer.doublemomentum
        defaults = {'beta2': cfg.optimizer.beta2, 'lr': cfg.optimizer.learning_rate, 'eps': cfg.optimizer.damping, 
                    'momentum': cfg.optimizer.beta1, 'update_freq': cfg.optimizer.update_freq, 'weight_decay': cfg.optimizer.weight_decay}
        self.similarity_layer = ['transformer.h.0.attn.to_q.weight', 'transformer.h.0.attn.to_k.weight',
                                 'transformer.h.1.attn.to_v.weight', 'transformer.h.1.attn.c_proj.weight',
                                 'transformer.h.2.mlp.c_fc.weight', 'transformer.h.2.mlp.c_proj.weight',
                                 'transformer.h.4.attn.to_q.weight', 'transformer.h.4.attn.to_k.weight',
                                 'transformer.h.5.attn.to_v.weight', 'transformer.h.5.attn.c_proj.weight',
                                 'transformer.h.6.mlp.c_fc.weight', 'transformer.h.6.mlp.c_proj.weight',
                                 'transformer.h.9.attn.to_q.weight', 'transformer.h.9.attn.to_k.weight',
                                 'transformer.h.10.attn.to_v.weight', 'transformer.h.10.attn.c_proj.weight',
                                 'transformer.h.11.mlp.c_fc.weight', 'transformer.h.11.mlp.c_proj.weight',]
        optim_groups = []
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

    @torch.no_grad()
    def step(self, closure = None):
        Similarity_dict = {"SVD":[], "SVD with damping": [],
                           "Couple Newton":[], "Newton Schultz": []}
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
                    # if len(state) == 0:
                    #     state['momentum_buffer'] = torch.zeros_like(grad)
                    #     state['step'] = 0
                    #     state['v'] = torch.zeros_like(grad)
                    # state['momentum_buffer'].lerp_(grad, 0.1)
                    # state['v'].lerp_(grad * grad, 0.01)
                    # state['step'] += 1
                    # update = state['momentum_buffer'] / state['v'].add(eps).sqrt()
                elif grad.ndim == 2:
                    if len(state) == 0:
                        dim = grad.size(0) if grad.size(0) < grad.size(1) else grad.size(1)
                        state['momentum_buffer'] = torch.zeros_like(grad, memory_format=torch.preserve_format)
                        state['precond'] = torch.zeros(dim, dim).to(grad.device)
                        state['inverse_precond'] = torch.zeros(dim, dim).to(grad.device)
                        state['step'] = 0
                    # buf = state['momentum_buffer']
                    # buf.lerp_(grad, 1 - momentum)
                    state['momentum_buffer'].lerp_(grad, 1 - momentum)
                    if self.doubledoublemomentum:
                        precond_tmp = torch.mm(state['momentum_buffer'], state['momentum_buffer'].t()) if grad.size(0) < grad.size(1) else torch.mm(state['momentum_buffer'].t(), state['momentum_buffer']) 
                    else:
                        precond_tmp = torch.mm(grad, grad.t()) if grad.size(0) < grad.size(1) else torch.mm(grad.t(), grad) 
                        raise ValueError
                    state['precond'].lerp_(precond_tmp, 1 - beta2)
                    if any(logging_name in name for logging_name in self.similarity_layer):
                        print('Similarity Plot Start!')
                        if torch.allclose(state['precond'], precond_tmp):
                            print('beta2 = 0, precond should be MM^T')
                        I = torch.eye(len(state['precond']), device = state['precond'].device)
                        svd_0 = _matrix_inverse_root_svd(state['precond'], 0)
                        svd_damping = _matrix_inverse_root_svd(state['precond'] + 1e-12 * I, 0)
                        Couple_newton = _matrix_inverse_root_newton(state['precond'], epsilon = 1e-12)
                        Newton_schultz = _matrix_inverse_root_newtonschulz(state['precond'],1e-12, N = 50)
                        u, s, vh = torch.linalg.svd(state['momentum_buffer'], full_matrices = False)
                        muon_true = u @ vh
                        # svd wihout damping
                        update_svd_0 = svd_0 @ state['momentum_buffer'] if grad.size(0) < grad.size(1) else state['momentum_buffer'] @ svd_0
                        coinse_similarity_svd0 = cosine_similarity(update_svd_0, muon_true)
                        Similarity_dict["SVD"].append(coinse_similarity_svd0)
                        # svd with 1e-6 damping
                        update_svd_damp = svd_damping @ state['momentum_buffer'] if grad.size(0) < grad.size(1) else state['momentum_buffer'] @ svd_damping
                        coinse_similarity_svddamp = cosine_similarity(update_svd_damp, muon_true)
                        Similarity_dict['SVD with damping'].append(coinse_similarity_svddamp)
                        # Couple Newton
                        update_CN= Couple_newton @ state['momentum_buffer'] if grad.size(0) < grad.size(1) else state['momentum_buffer'] @ Couple_newton
                        coinse_similarity_CN = cosine_similarity(update_CN, muon_true)
                        Similarity_dict['Couple Newton'].append(coinse_similarity_CN)
                        # Newton Schultz
                        update_NS= Newton_schultz @ state['momentum_buffer'] if grad.size(0) < grad.size(1) else state['momentum_buffer'] @ Newton_schultz
                        coinse_similarity_NS = cosine_similarity(update_NS, muon_true)
                        Similarity_dict['Newton Schultz'].append(coinse_similarity_NS)
                    # update x d_out / d_in
                    alpha = max(1, grad.size(-2) / grad.size(-1))**0.5
                    update = alpha * zeropower_via_newtonschulz5(state['momentum_buffer'], steps = 5)
                    # if self.step_i % 16 == 0:
                    #     delta = muon_update - update
                        # self.logger.info(f'At step {self.step_i}, when param is {name}, difference is {delta[0:9, 0:9]}')
                        # self.logger.info(f'At step {self.step_i}, when param is {name}, the relative error between two updates is {delta.norm() / muon_update.norm()}')
                    state['step'] += 1
                elif grad.ndim == 3:
                    # Tensor Case is Unfinished
                    print('Now it is in ndim = 3 case')
                    if len(state) == 0:
                        dim = grad.size(-2) if grad.size(-2) < grad.size(-1) else grad.size(-1)
                        state['momentum_buffer'] = torch.zeros_like(grad, memory_format=torch.preserve_format)
                        state['precond'] = torch.zeros(grad.size(0), dim, dim).to(grad.device)
                        # I = eps * torch.eye(grad.size(-1), device = grad.device)
                        state['inverse_precond'] = torch.zeros_like(state['precond'], memory_format=torch.preserve_format)
                        state['step'] = 0
                    state['precond'].lerp_(torch.einsum('k n i,k n j -> kij', grad, grad), 1 - beta2)
                    if state['step'] % update_freq == 0:
                        for head in range(grad.size(0)):
                            state['inverse_precond'][head,:,:] = self._matrix_power(state['precond'][head, :, :], 0, self.matalg_steps)
                        state['inverse_precond'].mul_(math.sqrt(1 - beta2 ** (state['step'] + 1)))
                    alpha = max(1, (p.data.size(-2) / p.data.size(-1)))**0.5
                    update = torch.einsum('kni,kij->knj', state['inverse_precond'], state['momentum_buffer']) if grad.size(-2) < grad.size(-1) else torch.einsum('kni,kij->knj', state['momentum_buffer'], state['inverse_precond']) 
                    update = rearrange(alpha * update, 'h n d -> n (h d)')
                    state['step'] += 1
                else:
                    raise ValueError('Missing Training Param')
                alpha = 1 / (1 - momentum ** state['step'])
                if wd > 0:
                    p.mul_(1 - group['lr'] * wd)
                p.add_(update, alpha=-group['lr'] * alpha)
        return Similarity_dict

        
    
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
                        state['inverse_precond'] = torch.zeros(dim, dim).to(grad.device)
                        state['step'] = 0
                    state['momentum_buffer'].lerp_(grad, 1 - group['momentum'])
                    if self.doubledoublemomentum:
                        precond_tmp = torch.mm(state['momentum_buffer'], state['momentum_buffer'].t()) if grad.size(0) < grad.size(1) else torch.mm(state['momentum_buffer'].t(), state['momentum_buffer']) 
                    else:
                        precond_tmp = torch.mm(grad, grad.t()) if grad.size(0) < grad.size(1) else torch.mm(grad.t(), grad) 
                    state['precond'].lerp_(precond_tmp, 1 - group['beta2'])
                    del precond_tmp
                    state['step'] += 1
    @torch.no_grad()
    def InvsersePrecond_Init(self):
        for group in self.param_groups:
            for p in group['params']:
                state = self.state[p]
                grad = p.grad
                if grad.ndim == 2:
                    state['inverse_precond'].copy_(self._matrix_power(state['precond'], 0, self.matalg_steps))
                    state['inverse_precond'].mul_(math.sqrt(1 - group['beta2'] ** state['step']))
                

# class AdaShampoo(torch.optim.Optimizer):
#     #  function initializes the optimizer with the model's parameters and some hyperparameters from args.
#     def __init__(self, model, args):
#         params, param_names = get_paramwise_params(model)
#         # Set the parameter name list
#         if args.qk_layer == 1:
#             print('QK layer is activated')
#             self.wqk_names = {"to_q", "to_k"}
#             self.mlp_names = {'mlp', 'to_out', 'to_v'}
#         else:
#             print('No qk layer')
#             self.wqk_names = {}
#             self.mlp_names = {'mlp', 'to_out', 'to_v',"to_q", "to_k"}
#         self._1dparam_names = {"norm", "bias", "cls"}
#         # self.ln_names = {'norm'}
#         # self.other_names = {'bias'}
#         self.inout_names = {'input', 'output', 'pos_embed'}
#         self.n_heads = vars(args).get('n_heads', 1)
#         self.eta = args.eta
#         count_wqk = 0
#         count_io = 0
#         count_mlp = 0
#         count_1dparam = 0
#         optim_groups = []
#         for name, param in zip(param_names, params):
#             state = {
#                 'name': name,
#                 'params': param,
#                 'weight_decay': 0.0 if ('norm' in name or 'bias' in name) else args.weight_decay,
#             }
#             if any(_1dparam in name for _1dparam in self._1dparam_names):
#                 count_1dparam += 1
#             elif any(qk_name in name for qk_name in self.wqk_names):
#                 count_wqk += 1
#             elif any(mlp_name in name for mlp_name in self.mlp_names):
#                 count_mlp += 1
#             elif any(inout_name in name for inout_name in self.inout_names):
#                 count_io += 1
#             else:
#                 raise ValueError(f'Found {name} not in any category')
#             optim_groups.append(state)
#         print(f'Found {count_wqk} Querys and Keys.')
#         print(f'Found {count_1dparam} one dimension param.')
#         print(f'Found {count_mlp} MLPs.')
#         print(f'Found {count_io} Inputs and Outputs.')
#         defaults = {'beta2': args.beta2, 'lr': args.init_lr * args.warmup_ratio, 'eps': args.damping, 'momentum': args.beta1, 'update_freq': args.lr_freq}
#         super().__init__(optim_groups, defaults)
#         self.step_i = 0
    
#     def step(self, closure = None):
#         for group in self.param_groups:
#             # print('group loop begins')
#             name = group['name']
#             eps = group['eps']
#             momentum = group['momentum']
#             lr = group['lr']
#             update_freq = group['update_freq']
#             beta2 = group['beta2']
#             wd = group['weight_decay']
#             for p in group['params']:
#                 # print('params loop begins')
#                 state = self.state[p]
#                 if torch.isnan(p.grad.data).any() or torch.isinf(p.grad.data).any():
#                     raise ValueError(f"Gradient for {name} contains NaN or Inf")
#                 if any(_1dparam in name for _1dparam in self._1dparam_names):
#                     # print('dealing with 1d params')
#                     grad = p.grad.data
#                     if momentum > 0:
#                         state["m"].lerp_(grad, 1 - momentum)
#                         state['v'].mul_(beta2).addcmul_(grad, grad.conj(), value=1 - beta2)
#                         state['step'] += 1
#                     # m_correctness = 1 - momentum ** state['step'] 
#                     # If we accumulate the 'm' and 'v', then we don't need to do bias correction
#                     vk = state['v'].sqrt().add_(eps)
#                     p.data.addcdiv_(state['m'], vk, value=-group['lr'])
#                     if wd > 0:
#                         p.data.mul_(1 - wd * lr)
#                 elif any(qk_name in name for qk_name in self.wqk_names):
#                     assert self.n_heads != 1, f"Head number import incorrectly"
#                     # assert grad.size(1) == grad.numel() // self.n_heads, f"Reshaped grad incorrectly"
#                     if momentum > 0:
#                         state['momentum_buffer'].mul_(momentum).add_(p.grad.data.view(self.n_heads, -1))
#                     grad = rearrange(p.grad.data, '(h d) n -> h d n', h = self.n_heads)
#                     h, d, n = grad.size()
#                     l = torch.einsum('hij, hkj -> h', grad, grad)
#                     state['L'].mul_(beta2).add_(l.div_(l.sum()).unsqueeze(1), alpha = 1 - beta2)
#                     state['R_0'].lerp_(torch.einsum('hij, hkj -> ik', grad, grad), 1 - beta2)
#                     state['R_1'].lerp_(torch.einsum('hji, hjk -> ik', grad, grad), 1 - beta2)
#                     if state['step'] % update_freq == 0:
#                         state['inverse_R_0'].copy_(_matrix_power(state['R_0'], -0.5, eps))
#                         state['inverse_R_1'].copy_(_matrix_power(state['R_1'], -0.5, eps))
#                     lk = state['L'].pow(-0.5)
#                     threshold = torch.topk(lk.view(-1), lk.size(0) // self.eta, largest = False).values
#                     try:
#                         lk = torch.clip(lk, max = threshold[-1])
#                     except:
#                         lk = torch.clip(lk, max = 100)
#                     update = lk * grad.view(h, -1)
#                     update = update.view(-1,n) @ state['inverse_R_1']
#                     update = rearrange(update, '(h d) n -> h n d', h = h).contiguous()
#                     update = state['inverse_R_0'].t() @ update.view(-1, d).t()
#                     update = rearrange(update, 'd (h n)-> (h d) n', h = h)
#                     p.data.add_(update, alpha = -group['lr'])
#                     if wd > 0:
#                         p.data.mul_(1 - wd * lr)    
#                 else:
#                     grad = p.grad.data
#                     num_block = grad.size(0)
#                     dim = grad.size(1)
#                     if momentum > 0:
#                         state['momentum_buffer'].mul_(momentum).add_(grad)
#                     # state['R'].shape = (d*n x d*n)
#                     norm_correctness = torch.sum((grad @ grad.t()) ** 2).item()
#                     state['L'].mul_(beta2).add_(torch.sum((grad @ grad.t()) ** 2, dim = 1, keepdim = True).div_(norm_correctness), alpha = 1 - beta2)
#                     state['R'].lerp_(grad.t() @ grad, 1 - beta2)
#                     state['step'] += 1
#                     if state['step'] % update_freq == 0:
#                         state['inverse_R'].copy_(_matrix_power(state['R'], -0.5, eps))
#                     # update.shape = (h x d*n) x (d*n x d*n) = (h x d*n)
#                     update = grad @ state['inverse_R']
#                     lk = state['L'].pow(-0.5)
#                     threshold = torch.topk(lk.view(-1), lk.size(0) // self.eta, largest = False).values
#                     try:
#                         lk = torch.clip(lk, max = threshold[-1])
#                     except:
#                         lk = torch.clip(lk, max = 100)
#                     update = lk * update
#                     p.data.add_(update, alpha=-group['lr'])
#                     if wd > 0:
#                         p.data.mul_(1 - wd * lr)

#     def accumulate(self):
#         step = self.step_i
#         for group in self.param_groups:
#             name = group['name']
#             for p in group['params']:
#                 state = self.state[p]
#                 if any(_1dparam in name for _1dparam in self._1dparam_names):
#                     if len(state) == 0:
#                         state["m"] = torch.zeros_like(p.data, memory_format=torch.preserve_format)
#                         state['v'] = torch.zeros_like(p.data, memory_format=torch.preserve_format)
#                         state['step'] = 0
#                     state['m'].add_(p.grad.data)
#                     state['v'].addcmul_(p.grad.data, p.grad.data.conj(), value=1)
#                 elif any(qk_name in name for qk_name in self.wqk_names):
#                     assert self.n_heads != None, f"Head number import incorrectly"
#                     # assert grad.size(1) == grad.numel() / self.n_heads, f"Reshaped grad incorrectly"
#                     if len(state) == 0:
#                         grad = p.grad.data
#                         d = grad.size(0) // self.n_heads
#                         n = grad.size(1)
#                         state['momentum_buffer'] = grad.new(self.n_heads, d * n).fill_(0)
#                         state['L'] = grad.new(self.n_heads, 1).fill_(0)
#                         state['R_0'] = grad.new(d, d).fill_(0)
#                         state['R_1'] = grad.new(n, n).fill_(0)
#                         state['inverse_R_0'] = grad.new(d, d).fill_(0)
#                         state['inverse_R_1'] = grad.new(n, n).fill_(0)
#                         state['step'] = 0
#                     state['momentum_buffer'].add_(p.grad.data.view(self.n_heads, -1))
#                     grad = rearrange(p.grad.data, '(h d) n -> h d n', h = self.n_heads)
#                     state['R_0'].add_(torch.einsum('hij, hkj -> ik', grad, grad))
#                     state['R_1'].add_(torch.einsum('hji, hjk -> ik', grad, grad))
#                     l = torch.einsum('hij, hkj -> h', grad, grad)
#                     state['L'].add_(l.div_(l.sum()).unsqueeze(1))
#                 else:
#                     grad = p.grad.data
#                     num_block = grad.size(0)
#                     dim = grad.size(1)
#                     if len(state) == 0:
#                         state["momentum_buffer"] = grad.new(num_block, dim).fill_(0)
#                         state['L'] = grad.new(num_block, 1).fill_(0)
#                         state['R'] = grad.new(dim, dim).fill_(0)
#                         state['inverse_R'] = grad.new(dim, dim).fill_(0)
#                         state['step'] = 0
#                     state['momentum_buffer'].add_(grad)
#                     state['R'].add_(grad.t() @ grad)
#                     norm_correctness = torch.sum((grad @ grad.t()) ** 2).item()
#                     state['L'].add_(torch.sum((grad @ grad.t()) ** 2, dim = 1, keepdim = True).div_(norm_correctness))
#         self.step_i += 1
#         return

#     def normalize(self):
#         for group in self.param_groups:
#             name = group['name']
#             for p in group['params']:
#                 state = self.state[p]
#                 if any(_1dparam in name for _1dparam in self._1dparam_names):
#                     state['m'].div_(self.step_i)
#                     state['v'].div_(self.step_i)
#                 elif any(qk_name in name for qk_name in self.wqk_names):
#                     state['momentum_buffer'].div_(self.step_i)
#                     state['R_0'].div_(self.step_i)
#                     state['R_1'].div_(self.step_i)
#                     state['L'].div_(self.step_i)
#                 else:
#                     state['momentum_buffer'].div_(self.step_i)
#                     state['R'].div_(self.step_i)
#                     state['L'].div_(self.step_i)
#         return
