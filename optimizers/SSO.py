import torch
import math
from config import *
from optimizers.utils.matrix_decom import zeropower_via_PolarExpress
from einops import rearrange
from itertools import repeat

@torch.compile(mode="reduce-overhead")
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
    X = G.float() # Don't convert to bfloat16 here, as we need precision for the iterative method. We can convert to bfloat16 inside the loop if needed for speed.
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

def power_iteration(W, steps=1):
    """
    Computes the top singular value and vectors (sigma, u, v) using Power Iteration.
    Approximates SVD top component: W \approx sigma * u @ v.T
    """
    # Initialize u if not provided (usually we reuse state, but here simple start)
    m, n = W.shape
    u = torch.randn(m, 1, device=W.device, dtype=W.dtype)
    u = u / u.norm()
    
    v = None
    for _ in range(steps):
        v = W.t() @ u
        v = v / v.norm()
        u = W @ v
        u = u / u.norm()
        
    # Calculate sigma: u.T @ W @ v
    sigma = (u.t() @ W @ v).item()
    return sigma, u, v

def h_func(M, Theta, lmbda, buffer):
    # buffer = M + lambda * Theta
    buffer.copy_(M).add_(Theta, alpha=lmbda)
    # 计算 msign
    sign_matrix = zeropower_via_PolarExpress(buffer, steps=10)
    # 计算内积 (element-wise 乘法求和，等价于 tr(Theta^T @ sign_matrix))
    return torch.sum(Theta * sign_matrix)


def find_bisection_bounds(func, M, Theta, buffer, start=0.0, init_step=1e-1, max_iters=20):
    h_start = func(M, Theta, start, buffer).item()
    if h_start == 0.0:
        return start, start
    
    direction = -1.0 if h_start > 0 else 1.0
    step = init_step
    lambda_prev = start
    h_prev = h_start
    
    for _ in range(max_iters):
        lambda_curr = start + direction * step
        h_curr = func(M, Theta, lambda_curr, buffer).item()
        
        if h_curr == 0.0:
            return lambda_curr, lambda_curr
            
        if (h_prev < 0 and h_curr > 0) or (h_prev > 0 and h_curr < 0):
            return min(lambda_prev, lambda_curr), max(lambda_prev, lambda_curr)
                
        step *= 2.0
        lambda_prev = lambda_curr
        h_prev = h_curr
        
    raise RuntimeError("Failed to bracket the root.")

def solve_bisection(func, M, Theta, lower, upper, buffer, tol=2e-4, max_iters=20):
    for i in range(max_iters):
        mid = (lower + upper) / 2.0
        h_mid = func(M, Theta, mid, buffer).item()
        
        if abs(h_mid) < tol:
            return mid, h_mid
            
        if h_mid > 0:
            upper = mid
        else:
            lower = mid
    # print(f"Warning: Bisection method did not converge within {max_iters} iterations. Final h_mid={h_mid:.6f}")
            
    return (lower + upper) / 2.0, h_mid


class SSO(torch.optim.Optimizer):
    """
    Spectral Sphere Optimizer (SSO)
    
    Paper: "Controlled LLM Training on Spectral Sphere" (ArXiv 2601.08393)
    
    SSO constrains both weights and updates to the spectral sphere, ensuring 
    steepest descent within the tangent space of the manifold.
    
    Key Hyperparameters based on paper Section 6:
        - c (radius_scale): Controls the spectral radius R = c * sqrt(dout/din). Default ~2.0.
        - solver_tol: Tolerance for the Lagrange multiplier root finder. Paper uses 2e-4.
        - solver_iter: Max iterations for root finding (Bracketing + Bisection). Paper uses 20.
    """
    def __init__(self, params, names, cfg):
        defaults = dict(
            lr=cfg.optimizer.learning_rate, 
            momentum=cfg.optimizer.beta1,
            weight_decay=cfg.optimizer.weight_decay,
            # SSO Specific Hyperparameters
            radius_scale=getattr(cfg.optimizer, 'radius_scale', 2.0), # 'c' in paper
            solver_tol=getattr(cfg.optimizer, 'solver_tol', 2e-4),
            solver_max_iter=getattr(cfg.optimizer, 'solver_iter', 10),
            constraint_type=getattr(cfg.optimizer, 'constraint_type', 'spec') # For future extensibility
        )
        
        optim_groups = []
        for name, param in zip(names, params):
            state = {
                'name': name,
                'params': param,
            }
            optim_groups.append(state)
        super().__init__(optim_groups, defaults)
        assert cfg.optimizer.constraint_type in ['spec', 'frob'], "Currently only 'spec' constraint is implemented. 'fro' can be added in future."
        # QK split configuration (for GQA support)
        self.q_names = {"c_q"} if getattr(cfg.optimizer, 'qkv_split', False) else {}
        self.kv_names = {"c_k", "c_v"} if getattr(cfg.optimizer, 'qkv_split', False) else {}
        self.n_head = cfg.model.n_head
        self.n_kv_head = cfg.model.n_kv_head

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            # Hyperparameters for this group
            lr = group['lr']
            momentum = group['momentum']
            c = group['radius_scale']
            tol = group['solver_tol']
            max_iter = group['solver_max_iter']
            c_type = group['constraint_type']
            
            for p in group['params']:
                if p.grad is None:
                    continue

                # --- 1. Preprocessing (Handle Shape) ---
                # NOTE: nn.Linear weight shape is (out_features, in_features)
                # For c_q: (n_head * head_dim, n_embd) -> we split FIRST dim by n_head
                # For c_k/v: (n_kv_head * head_dim, n_embd) -> we split FIRST dim by n_kv_head
                is_reshaped = False
                if any(qname in group['name'] for qname in self.q_names) and p.ndim >= 2:
                    grad = rearrange(p.grad, '(h d) n -> h d n', h=self.n_head)
                    param_data = rearrange(p.data, '(h d) n -> h d n', h=self.n_head)
                    is_reshaped = True
                    reshape_heads = self.n_head
                elif any(kvname in group['name'] for kvname in self.kv_names) and p.ndim >= 2:
                    grad = rearrange(p.grad, '(h d) n -> h d n', h=self.n_kv_head)
                    param_data = rearrange(p.data, '(h d) n -> h d n', h=self.n_kv_head)
                    is_reshaped = True
                    reshape_heads = self.n_kv_head
                else:
                    grad = p.grad
                    param_data = p.data

                # We only apply SSO to 2D or 3D matrices (or batched 2D):
                assert param_data.ndim in [2, 3], f"SSO only supports 2D or 3D parameters, got shape {param_data.shape}"
                
                # --- 2. Momentum State ---
                state = self.state[p]
                if len(state) == 0:
                    state['momentum_buffer'] = torch.zeros_like(grad)
                    state['step'] = 0
                    state['similarity'] = torch.tensor(0.0) # for monitoring cosine similarity between Theta and update
                    state['h_func'] = torch.tensor(0.0)
                
                buf = state['momentum_buffer']
                buf.lerp_(grad, 1 - momentum) # M_t = beta * M_{t-1} + (1-beta) * G_t
                

                # --- 3. Spectral Geometry & Retraction ---
                # Calculate Radius R = c * sqrt(dout / din) based on constraint type
                d_out, d_in = param_data.shape[-2], param_data.shape[-1]
                R = c * math.sqrt(d_out / d_in) if c_type == 'spec' else c * math.sqrt(d_out)

                # Define Tangent Projector components based on constraint type
                if c_type == 'spec':
                    sigma, u, v = power_iteration(param_data, steps=5)
                    Theta = u @ v.transpose(-2, -1)
                else:
                    Theta = param_data
                
                # --- 4. Subproblem Solver (Root Finding) ---
                buffer = torch.empty_like(buf)
                lower, high = find_bisection_bounds(h_func, buf, Theta, buffer, start=0.0, init_step=1e-1, max_iters=5)
                lamda_star, value = solve_bisection(h_func, buf, Theta, lower, high, buffer, tol=tol, max_iters=max_iter)
                state['h_func'] = value # for monitoring
                
                # --- 5. Final Update ---
                # Phi = msign(M_tilde + lambda* Theta)
                update = zeropower_via_PolarExpress(buf + lamda_star * Theta, steps=10)
                state['similarity'] = torch.sum(Theta * update) / (Theta.norm() * update.norm() + 1e-8) # cosine similarity for monitoring
                del Theta, buffer # free memory
                if c_type == 'frob':
                    frob_norm = update.norm(p='fro', dim=None, keepdim=True)
                    update.div_(frob_norm + 1e-8)
                # Update Rule: W_{t+1} = W_t - eta * R * Phi
                if group['weight_decay'] > 0:
                    param_data.mul_(1 - lr * group['weight_decay'])
                param_data.add_(update, alpha=-lr * R)

                # retraction to the constraint 
                if 'spec' in c_type:
                    current_val, _, _ = power_iteration(param_data, state['u'], steps=5)
                else:
                    current_val = param_data.norm(p='fro', dim=None, keepdim=True)
                
                scale_factor = R / (current_val + 1e-8)
                param_data.mul_(scale_factor)

                # --- 6. Post-processing (Reshape back) ---
                if is_reshaped:
                    # rearrange back: h d n -> (h d) n
                    p.data.copy_(rearrange(param_data, 'h d n -> (h d) n', h=reshape_heads))
                else:
                    p.data.copy_(param_data)
                    
                state['step'] += 1

        return