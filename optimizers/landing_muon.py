import torch
import math
from config import *
import math
from einops import rearrange
from itertools import repeat  

# PolarExpress follows https://arxiv.org/abs/2505.16932
def zeropower_via_PolarExpress(G: torch.Tensor , steps=10) -> torch.Tensor: 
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
    return X

def mclip(X, min_value, max_value):
    m, n = X.size()
    Identity = torch.eye(n, device=X.device, dtype=X.dtype)
    ms = zeropower_via_PolarExpress(X)
    return 0.5 * (min_value*ms - X) @ zeropower_via_PolarExpress(- min_value**2 * Identity - X.T @ X) - \
    0.5 * (max_value*ms - X) @ zeropower_via_PolarExpress(max_value**2 * Identity - X.T @ X)


class landing_muon(torch.optim.Optimizer):
    """landing Muon optimizer.
    Implementation of Algorithm 6 in the draft

    Some warnings:
    - This optimizer should not be used for the embedding layer, the final fully connected layer,
    or any {0,1}-D parameters; those should all be optimized by SCALE optimizer.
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
        momentum=cfg.optimizer.beta1, lam=cfg.optimizer.landing_lambda)
        optim_groups = []
        for name, param in zip(names, params):
            state = {
                'name': name,
                'params': param,
            }
            optim_groups.append(state)  
        self.retraction = cfg.optimizer.retraction
        self.use_rgrad = cfg.optimizer.use_rgrad
        self.skip_qk = cfg.optimizer.skip_qk
        super().__init__(optim_groups, defaults)

    @torch.no_grad()
    def step(self, closure = None):
        for group in self.param_groups:
            lam = group['lam']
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
                    state['update'] = torch.zeros_like(grad)  # For monitor the update norm
                    state['step'] = 0
                
                # Apply momentum
                buf = state['momentum_buffer']
                buf.lerp_(grad, 1 - group['momentum'])
                state['step'] += 1
                
                # Apply orthogonalization only for parameters with ndim >= 2 and check the dimension
                assert p.ndim >= 2, "This optimizer now only works for parameters with ndim >= 2"
                assert weight.size(0) >= weight.size(1), "This optimizer works for parameters with m >= n"
                # Muon update
                if self.use_rgrad:
                    update = (torch.eye(weight.size(0), device=p.data.device) - weight @ weight.t()) @ buf + 0.5 * weight @ (weight.t() @ buf - buf.t() @ weight)
                    update = zeropower_via_PolarExpress(update, steps = 10)
                else:
                    update = zeropower_via_PolarExpress(buf, steps = 10)
                state['update'].copy_(update)
                # Get the scale from spectral condition \sqrt(d_out / d_in)
                scale = (p.size(-2) / p.size(-1)) ** 0.5 / (1 - group['momentum'] ** state['step'])
                # Do the update for Muon step
                if group['weight_decay'] > 0:
                    p.mul_(1 - group['lr'] * group['weight_decay'])
                update = update.t() if p.grad.size(0) < p.grad.size(1) else update
                p.add_(update, alpha=-group['lr'] * scale)
                if self.skip_qk and ('c_q' in group['name'] or 'c_k' in group['name']):
                    continue  # Skip the retraction for Query and Key
                # Retraction step: msign or landing other than Query and Key
                if self.retraction == 'landing':
                    scale = p.size(-2) / p.size(-1)
                    landing_update = weight @ (weight.t() @ weight - scale * torch.eye(weight.size(1), device=weight.device))
                    landing_update = landing_update.t() if p.grad.size(0) < p.grad.size(1) else landing_update
                    # Apply the update
                    p.add_(landing_update, alpha=-lam * group['lr'])
                elif self.retraction == 'msign':
                    scale = math.sqrt(p.size(-2) / p.size(-1))
                    # retraction back to the manifold
                    p.data.copy_(scale * zeropower_via_PolarExpress(p.data, steps = 10))
                elif self.retraction == 'mclip':
                    scale = math.sqrt(p.size(-2) / p.size(-1))
                    p.data.copy_(mclip(p.data, -scale, scale))
                else:
                    raise ValueError(f"Unknown retraction method: {self.retraction}")

        return