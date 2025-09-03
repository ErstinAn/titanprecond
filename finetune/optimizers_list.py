import torch
from optimizers.utils import *
import pdb
import math
from importlib import import_module
import logging

def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int) -> torch.Tensor:
    """
    Newton-Schulz iteration to compute the zeroth power / orthogonalization of G. We opt to use a
    quintic iteration whose coefficients are selected to maximize the slope at zero. For the purpose
    of minimizing steps, it turns out to be empirically effective to keep increasing the slope at
    zero even beyond the point where the iteration no longer converges all the way to one everywhere
    on the interval. This iteration therefore does not produce UV^T but rather something like US'V^T
    where S' is diagonal with S_{ii}' ~ Uniform(0.5, 1.5), which turns out not to hurt model
    performance at all relative to UV^T, where USV^T = G is the SVD.
    """
    assert G.ndim >= 2 # batched Muon implementation by @scottjmaddox, and put into practice in the record by @YouJiacheng
    a, b, c = (3.4445, -4.7750,  2.0315)
    # (2,-1.5,0.5)
    # X = G.bfloat16()
    X = G
    if G.size(-2) > G.size(-1):
        X = X.mT

    # Ensure spectral norm is at most 1
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    # Perform the NS iterations
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * A @ A # quintic computation strategy adapted from suggestion by @jxbz, @leloykun, and @YouJiacheng
        X = a * X + B @ X
    
    if G.size(-2) > G.size(-1):
        X = X.mT
    return X

def _matrix_inverse_root_newtonschulz(G, eps, N = 5, param = (2,-1.5,0.5)):
    # (3.4445, -4.7750, 2.0315)
    assert G.ndim > 1
    dim = G.size(-1)
    a, b, c = param
    I = torch.eye(dim).to(G.device) if G.ndim == 2 else torch.eye(G.size(-1)).expand(len(G),dim,dim).to(G.device)
    # normalize = torch.linalg.matrix_norm(G, ord=2)
    normalize = G.norm() if G.ndim == 2 else G.norm(dim = (-2,-1)).view(len(G),1,1)
    Y = (G + eps * I) / (normalize + eps)
    Z = I
    for i in range(N):
        ZY = Z @ Y
        B = b * ZY + c * ZY @ ZY
        Y = a * Y + Y @ B
        Z = a * Z + B @ Z
        
    return Z / torch.sqrt(normalize)

def _matrix_inverse_root_newton(
    A,
    epsilon=1e-8,
    N=50,
    tolerance = 1e-6,
    root=2,
    ):
    # tolerance  tolerance = 0.03
    """Compute matrix inverse root using coupled inverse Newton iteration.

        alpha <- -1 / p
        X <- 1/c * I
        M <- 1/c^p * A
        repeat until convergence
            M' <- (1 - alpha) * I + alpha * M
            X <- X * M'
            M <- M'^p * M

    where c = (2 |A|_F / (p + 1))^{1/p}. This ensures that |A|_2 <= |A|_F < (p + 1) c^p, which guarantees convergence.
    We will instead use z = (p + 1) / (2 * |A|_F).

    NOTE: Exponent multiplier not compatible with coupled inverse Newton iteration!

    Args:
        A (Tensor): Matrix of interest.
        root (int): Root of interest. Any natural number.
        epsilon (float): Adds epsilon * I to matrix before taking matrix root. (Default: 0.0)
        max_iterations (int): Maximum number of iterations. (Default: 1000)
        tolerance (float): Tolerance. (Default: 1e-6)

    Returns:
        A_root (Tensor): Inverse square root of matrix.
        M (Tensor): Coupled matrix.
        termination_flag (NewtonConvergenceFlag): Specifies convergence.
        iteration (int): Number of iterations.
        error (Tensor): Final error between M and I.

    """

    # initialize iteration, dimension, and alpha
    iteration = 0
    dim = A.shape[0]
    alpha = -1 / root
    identity = torch.eye(dim, dtype=A.dtype, device=A.device)

    # add regularization
    A_ridge = A.add(identity, alpha=epsilon)

    # initialize matrices
    A_nrm = A_ridge.norm()
    z = (root + 1) / (2 * A_nrm)
    X = z ** (-alpha) * identity
    M = z * A_ridge
    error = (M - identity).norm() / M.norm()

    # main for loop
    while error > tolerance and iteration < N:
        iteration += 1
        M_p = M.mul(alpha).add_(identity, alpha=(1 - alpha))
        X = X @ M_p
        M = torch.linalg.matrix_power(M_p, root) @ M
        error = (M - identity).norm() / M.norm()

    return X

def _matrix_inverse_root_svd(G: torch.Tensor, eps=0, N = None) -> torch.Tensor:
    u, s, vh = torch.linalg.svd(G, full_matrices = False)
    s_clip = torch.clamp(s, min = eps)
    # s_shifted = s - min(s.min().item(), 0) + eps
    return (u @ s_clip.pow_(-0.5).diag() @ vh)

class DASGO(torch.optim.Optimizer):
    #  function initializes the optimizer with the model's parameters and some hyperparameters from args.
    def __init__(self, model, lr):
        # Set the parameter name list
        defaults = {'beta2': 0.99, 'lr': lr, 'eps': 1e-6, 
                    'momentum': 0.9, 'weight_decay': 1e-5}
        super().__init__(model.parameters(), defaults)

    
    def step(self, closure = None):
        for group in self.param_groups:
            eps = group['eps']
            momentum = group['momentum']
            lr = group['lr']
            beta2 = group['beta2']
            wd = group['weight_decay']
            for p in group['params']:
                state = self.state[p]
                grad = p.grad.data
                if grad.ndim == 1:
                    if len(state) == 0:
                        state["momentum_buffer"] = torch.zeros_like(grad, memory_format=torch.preserve_format)
                        state['precond'] = 0.0
                        state['step'] = 0
                    state['momentum_buffer'].lerp_(grad, 1 - momentum)
                    state['precond'] = state['precond'] * beta2 + (1 - beta2) * torch.sum(grad * grad).item()
                    state['step'] += 1
                    update = math.pow(state['precond'], -0.5) * state['momentum_buffer']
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
                adjustment = math.sqrt(1 - beta2 ** state['step']) / (1 - momentum ** state['step'])
                p.data.add_(update, alpha=-group['lr'] * adjustment)
                if wd > 0:
                    p.data.mul_(1 - wd * lr)
    
class ASGO(torch.optim.Optimizer):
    #  function initializes the optimizer with the model's parameters and some hyperparameters from args.
    def __init__(self, model, lr):
        defaults = {'beta2': 0.9, 'lr': lr, 'eps': 1e-6, 
                    'momentum': 0.9, 'update_freq': 1, 'weight_decay': 1e-5}    
        super().__init__(model.parameters(), defaults)
    @torch.no_grad()
    def step(self, closure = None):
        for group in self.param_groups:
            eps = group['eps']
            momentum = group['momentum']
            update_freq = group['update_freq']
            beta2 = group['beta2']
            wd = group['weight_decay']
            for p in group['params']:
                state = self.state[p]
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
                    inverse_temp = _matrix_inverse_root_newton(state['precond'], epsilon=1e-6, N = 30)
                    # inverse_temp = _matrix_inverse_root_svd(state['precond'], eps=0, N = 30)
                    state['inverse_precond'].copy_(math.sqrt(1 - beta2 ** (state['step'] + 1)) * inverse_temp)
                    # update x d_out / d_in
                    alpha = max(1, grad.size(-2) / grad.size(-1))**0.5
                    assert torch.allclose(state['inverse_precond'], torch.zeros_like(state['inverse_precond'], device = grad.device)) == False, f'Inverse precond is all zeros'
                    update = state['inverse_precond'] @ state['momentum_buffer'] if grad.size(0) < grad.size(1) else state['momentum_buffer'] @ state['inverse_precond']
                    update = alpha * update
                    state['step'] += 1
                else:
                    raise ValueError('Missing Training Param')
                alpha = 1 / (1 - momentum ** state['step'])
                if wd > 0:
                    p.mul_(1 - group['lr'] * wd)
                p.add_(update, alpha=-group['lr'] * alpha)

class AdamW(torch.optim.Optimizer):
    def __init__(self, model, lr):
        defaults = dict(lr = lr, weight_decay= 1e-5, 
                        damping = 1e-6, momentum = 0.9, beta2 = 0.99)
        super().__init__(model.parameters(), defaults)
    @torch.no_grad()
    def step(self, closure = None):
        for group in self.param_groups:
            weight_decay = group['weight_decay']
            lr = group['lr']
            beta1 = group['momentum']
            beta2 = group['beta2']
            eps = group['damping']
            for p in group['params']:
                if p.grad is None:
                    continue
                g_p = p.grad.data                    
                state = self.state[p]
                if len(state) == 0:
                    state['m'] = torch.zeros_like(p.data)
                    state['v'] = torch.zeros_like(p.data)
                    state['step'] = 0
                state['m'].mul_(beta1).add_(g_p, alpha = 1 - beta1)
                state["v"].mul_(beta2).addcmul_(g_p, g_p.conj(), value=1 - beta2)
                state['step'] += 1
                bias_correction_1 = 1 - beta1 ** state["step"]
                bias_correction_2 = math.sqrt(1 - beta2 ** state["step"])
                h = (state["v"].sqrt() / bias_correction_2).add_(eps)
                stepsize = lr / bias_correction_1
                p.data.addcdiv_(state["m"], h, value=-stepsize)
                if weight_decay > 0.0:
                    p.data.mul_(1 - lr * group["weight_decay"])
        return

class Muon(torch.optim.Optimizer):
    """
    Muon - MomentUm Orthogonalized by Newton-schulz

    https://kellerjordan.github.io/posts/muon/

    Muon internally runs standard SGD-momentum, and then performs an orthogonalization post-
    processing step, in which each 2D parameter's update is replaced with the nearest orthogonal
    matrix. To efficiently orthogonalize each update, we use a Newton-Schulz iteration, which has
    the advantage that it can be stably run in bfloat16 on the GPU.

    Some warnings:
    - This optimizer should not be used for the embedding layer, the final fully connected layer,
    or any {0,1}-D parameters; those should all be optimized by a standard method (e.g., AdamW).
    - To use it with 4D convolutional filters, it works well to just flatten their last 3 dimensions.

    Arguments:
        lr: The learning rate used by the internal SGD.
        momentum: The momentum used by the internal SGD.
        nesterov: Whether to use Nesterov-style momentum in the internal SGD. (recommended)
        ns_steps: The number of Newton-Schulz iteration steps to use.
    """
    def __init__(self, model, lr):
        defaults = dict(lr=lr, weight_decay=1e-5, 
        momentum=0.9, beta2=0.99, damping=1e-6)
        super().__init__(model.parameters(), defaults)

    @torch.no_grad()
    def step(self, closure = None):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad
                # Get state for this parameter
                state = self.state[p]
                if len(state) == 0:
                    state['momentum_buffer'] = torch.zeros_like(grad)
                    state['step'] = 0
                    if p.ndim == 1:
                        state['v'] = torch.zeros_like(grad)
                
                # Apply momentum
                buf = state['momentum_buffer']
                buf.lerp_(grad, 1 - group['momentum'])
                
                # Skip the Nesterov momentum here to make the comparison fair
                # if group['nesterov']:
                #     update = grad.lerp(buf, group['momentum'])
                # else:
                #     update = buf.clone()
                
                # Apply orthogonalization only for parameters with ndim >= 2
                if p.ndim == 1:
                    # For 1D parameters, use the momentum update directly
                    # No orthogonalization, no special scaling
                    state['v'].lerp_(grad * grad, 1 - group['beta2'])
                    state['step'] += 1
                    scale = math.sqrt(1 - group['beta2'] ** state['step']) / (1 - group['momentum'] ** state['step'])
                    update = state['momentum_buffer'] / state['v'].add(group['damping']).sqrt()
                elif p.ndim >= 2:
                    # Reshape 4D convolutional filters
                    if buf.ndim == 4:
                        buf = buf.view(len(buf), -1)
                        
                    # Apply Newton-Schulz orthogonalization
                    # u, _, vh = torch.linalg.svd(buf, full_matrices = False)
                    # update = u @ vh
                    update = zeropower_via_newtonschulz5(buf, steps = 5)
                    
                    # Reshape back if needed
                    if p.ndim == 4:
                        update = update.view(p.shape)
                    state['step'] += 1
                    # Apply the scaled update
                    scale = (max(1, p.size(-2) / p.size(-1)) ** 0.5) / (1 - group['momentum'] ** state['step'])
                else:
                    raise ValueError('Missing Training Param')
                    
                
                # Apply weight decay
                if group['weight_decay'] > 0:
                    p.mul_(1 - group['lr'] * group['weight_decay'])
                
                # Apply the update
                p.add_(update, alpha=-group['lr'] * scale)

        return       