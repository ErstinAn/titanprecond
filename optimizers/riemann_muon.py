import torch
import math
from config import *
import math
from einops import rearrange
from itertools import repeat  

# PolarExpress follows https://arxiv.org/abs/2505.16932
def zeropower_via_PolarExpress(G: torch.Tensor , steps: int) -> torch.Tensor: 
    assert G.ndim >= 2 
    coeffs_list = [
    (8.28721201814563, -23.595886519098837, 17.300387312530933), 
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601), 
    (3.9486908534822946 , -2.908902115962949, 0.5518191394370137), 
    (3.3184196573706015 , -2.488488024314874, 0.51004894012372), 
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673), 
    (1.891301407787398, -1.2679958271945868, 0.37680408948524835), 
    (1.8750014808534479 , -1.2500016453999487, 0.3750001645474248), 
    (1.875, -1.25, 0.375), # subsequent coeffs equal this numerically 
    ]  
    # safety factor for numerical stability (but exclude last polynomial) 
    coeffs_list = [(a / 1.01, b / 1.01**3, c / 1.01**5) for (a, b, c) in coeffs_list [:-1]] + [coeffs_list [-1]]
    # X = G.float()
    X = G.bfloat16() # for speed 
    if G.size(-2) > G.size(-1): 
        X = X.mT # this reduces FLOPs 
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01) 
    hs = coeffs_list[:steps] + list(repeat(coeffs_list[-1], steps - len(coeffs_list))) 
    for a, b, c in hs: 
        A = X @ X.mT 
        B=b*A+c*A@A 
        X = a * X + B @ X # X <- aX + bXˆ3 + cXˆ5 
    if G.size(-2) > G.size(-1): X = X.mT 
    return X.float()  

# Computing Matrix clip by https://kexue.fm/archives/11059
def _matrix_clip(M):
    M_sign = zeropower_via_PolarExpress(M, steps = 10)
    M1_sign = zeropower_via_PolarExpress(M.t() @ M + torch.eye(M.size(-1), device=M.device), steps = 10)
    M2_sign = zeropower_via_PolarExpress(M.t() @ M - torch.eye(M.size(-1), device=M.device), steps = 10)
    return 0.5 * ((M_sign + M) @ M1_sign + (M_sign - M) @ M2_sign)

class riemann_muon(torch.optim.Optimizer):
    """riemann Muon optimizer.
    Implementation of Algorithm 4 in the draft

    Some warnings:
    - This optimizer should not be used for the embedding layer, the final fully connected layer,
    or any {0,1}-D parameters; those should all be optimized by a standard method (e.g., AdamW).
    - To use it with 4D convolutional filters, it works well to just flatten their last 3 dimensions.

    Arguments:
        lr: The learning rate used by the internal SGD.
        momentum: The momentum used by the internal SGD.
        retraction: The retraction method: msign or landing.
        landing_lambda: The lambda for the landing term.
        projection: The projection method: mclip or msign.

        
        
    """
    def __init__(self, params, names, cfg):
        defaults = dict(lr=cfg.optimizer.learning_rate, weight_decay=cfg.optimizer.weight_decay, 
        momentum=cfg.optimizer.beta1, landing_lambda=cfg.optimizer.landing_lambda)
        self.retraction = cfg.optimizer.retraction
        self.projection = cfg.optimizer.projection
        # This is to enable the RMS alignment trick in the paper: https://arxiv.org/abs/2502.16982
        self.alignment = cfg.optimizer.alignment
        optim_groups = []
        for name, param in zip(names, params):
            state = {
                'name': name,
                'params': param,
            }
            optim_groups.append(state)
        super().__init__(optim_groups, defaults)

    @torch.no_grad()
    def step(self, closure = None):
        for group in self.param_groups:
            name = group['name']
            landing_lambda = group['landing_lambda']
            for p in group['params']:
                if p.grad is None:
                    continue
                # Transpose if m < n, make sure that grad and weight are tall matrix
                grad = p.grad.t() if p.grad.size(0) < p.grad.size(1) else p.grad
                weight = p.data.t() if p.data.size(0) < p.data.size(1) else p.data
                # Get state for this parameter
                state = self.state[p]
                if len(state) == 0:
                    state['momentum_buffer'] = torch.zeros_like(grad)
                    state['update'] = torch.zeros_like(weight)  # For monitor the update norm
                    state['step'] = 0
                # Apply momentum
                buf = state['momentum_buffer']
                buf.lerp_(grad, 1 - group['momentum'])
                state['step'] += 1
                # Skip the Nesterov momentum here to make the comparison fair
                # if group['nesterov']:
                #     update = grad.lerp(buf, group['momentum'])
                # else:
                #     update = buf.clone()
                
                # Apply orthogonalization only for parameters with ndim >= 2 and check the dimension
                assert p.ndim >= 2, "This optimizer now only works for parameters with ndim >= 2"
                assert weight.size(0) >= weight.size(1), "This optimizer works for parameters with m >= n"
                # Compute the Riemannian gradient on Stiefel manifold
                update = (torch.eye(weight.size(0), device=p.data.device) - weight @ weight.t()) @ buf + 0.5 * weight @ (weight.t() @ buf - buf.t() @ weight)
                # Projection on the spectral ball
                if self.projection == 'mclip':
                    update = _matrix_clip(update)
                elif self.projection == 'msign':
                    update = zeropower_via_PolarExpress(update, steps = 10)
                else:
                    raise ValueError(f"Unknown projection method: {self.projection}")
                
                scale = (max(1, p.size(-2) / p.size(-1)) ** 0.5) / (1 - group['momentum'] ** state['step'])
                update.mul_(scale)
                update.mul_(0.2 * math.sqrt(max(p.size(-2), p.size(-1))))
                
                # Retraction step: msign or landing
                if self.retraction == 'landing':
                    update = update + landing_lambda * weight @ (weight.t() @ weight - torch.eye(weight.size(1), device=weight.device))
                    # Reshape back if needed
                    # if p.ndim == 4:
                    #     update = update.view(p.shape)
                    # bias correction
                    # scale = 1 / (1 - group['momentum'] ** state['step'])
                    # Apply weight decay
                    if group['weight_decay'] > 0:
                        p.mul_(1 - group['lr'] * group['weight_decay'])
                    state['update'].copy_(update)
                    # if self.alignment:
                    #     update.mul_((0.2 * math.sqrt(grad.size(0) * grad.size(1))) / (torch.linalg.matrix_norm(update, ord='fro').item()))
                    # Reshape the update if needed
                    update = update.t() if p.grad.size(0) < p.grad.size(1) else update
                    # Apply the update
                    p.add_(update, alpha=-group['lr'])
                elif self.retraction == 'msign':
                    # if p.ndim == 4:
                    #     update = update.view(p.shape)
                    # Apply weight decay
                    if group['weight_decay'] > 0:
                        p.mul_(1 - group['lr'] * group['weight_decay'])
                    state['update'].copy_(update)
                    # Reshape the update if needed
                    update = update.t() if p.grad.size(0) < p.grad.size(1) else update
                    # Apply the update
                    if self.alignment:
                        update.mul_((0.2 * math.sqrt(grad.size(0) * grad.size(1))) / (torch.linalg.matrix_norm(update, ord='fro').item()))
                    p.add_(update, alpha=-group['lr'])
                    # retraction back to the manifold
                    p.data.copy_(zeropower_via_PolarExpress(p.data, steps = 10))     

        return