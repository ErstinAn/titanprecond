import torch
import math
from config import *
from optimizers.utils.matrix_decom import zeropower_via_newtonschulz5
from einops import rearrange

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

class SSO(torch.optim.Optimizer):
    """
    Spectral Sphere Optimizer (SSO)
    
    Paper: "Controlled LLM Training on Spectral Sphere" (ArXiv 2601.08393)
    
    SSO constrains both weights and updates to the spectral sphere, ensuring 
    steepest descent within the tangent space of the manifold.
    
    Key Hyperparameters based on paper Section 6:
        - c (radius_scale): Controls the spectral radius R = c * sqrt(dout/din). Default ~2.0.
        - ns_steps: Newton-Schulz iterations for msign approximation. Paper uses 8.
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
            ns_steps=getattr(cfg.optimizer, 'ns_steps', 8),           # 8 steps for high precision msign
            solver_tol=getattr(cfg.optimizer, 'solver_tol', 2e-4),
            solver_max_iter=getattr(cfg.optimizer, 'solver_iter', 20)
        )
        
        optim_groups = []
        for name, param in zip(names, params):
            state = {
                'name': name,
                'params': param,
            }
            optim_groups.append(state)
        super().__init__(optim_groups, defaults)

        # QK split configuration (for GQA support)
        self.q_names = {"c_q"} if getattr(cfg.optimizer, 'qk_split', False) else {}
        self.kv_names = {"c_k", "c_v"} if getattr(cfg.optimizer, 'qk_split', False) else {}
        self.n_head = cfg.model.n_head
        self.n_kv_head = cfg.model.n_kv_head

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            # Hyperparameters for this group
            lr = group['lr']
            momentum = group['momentum']
            c = group['radius_scale']
            ns_steps = group['ns_steps']
            tol = group['solver_tol']
            max_iter = group['solver_max_iter']
            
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

                # We only apply SSO to 2D matrices (or batched 2D). 
                # For 1D vectors (biases, norms), fallback to standard SGD/Momentum is implied 
                # or handled by a separate optimizer. Here we skip or basic update.
                if param_data.ndim < 2:
                    # Fallback for 1D params (optional, simplistic momentum)
                    if 'momentum_buffer' not in self.state[p]:
                        self.state[p]['momentum_buffer'] = torch.zeros_like(grad)
                    buf = self.state[p]['momentum_buffer']
                    buf.mul_(momentum).add_(grad)
                    p.data.add_(buf, alpha=-lr)
                    continue

                # Handle 4D (Conv) -> 2D if necessary (flatten first dim vs rest)
                original_shape = param_data.shape
                if param_data.ndim > 2:
                    # For QK split (3D: h, n, d), we treat 'h' as batch dimension or flatten?
                    # Paper Section 4.3 says atomic modules. 
                    # If 3D (h, n, d), we treat it as h independent matrices.
                    # Muon implementation usually loops or batched computation.
                    # NewtonSchulz supports batched 3D tensors.
                    pass 
                
                # --- 2. Momentum State ---
                state = self.state[p]
                if len(state) == 0:
                    state['momentum_buffer'] = torch.zeros_like(grad)
                    state['step'] = 0
                
                buf = state['momentum_buffer']
                buf.lerp_(grad, 1 - momentum) # M_t = beta * M_{t-1} + (1-beta) * G_t
                
                # Normalize Momentum (Algorithm 1, Line 5: M_tilde = M / ||M||_F)
                # This helps numerical stability for the solver
                m_norm = buf.norm(p=2, dim=(-2, -1), keepdim=True)
                m_tilde = buf / (m_norm + 1e-8)

                # --- 3. Spectral Geometry & Retraction ---
                # Calculate Radius R = c * sqrt(dout / din) [Slide 22]
                # Shape is (..., d_out, d_in)
                d_out, d_in = param_data.shape[-2], param_data.shape[-1]
                R = c * math.sqrt(d_out / d_in)

                # Power Iteration to get top singular components (sigma, u, v) [Slide 20, Line 6]
                # We use the current weight W_t for geometry
                sigma, u, v = power_iteration(param_data, steps=1) # 1 step is usually enough if warm-started or for approx
                
                # Retraction (Algorithm 1, Line 8)
                # Project weights back to the spectral sphere of radius R
                # W_t <- W_t * (R / sigma)
                # Note: We apply this directly to the parameter data
                scale_factor = R / (sigma + 1e-8)
                param_data.mul_(scale_factor)

                # Define Tangent Projector components: Theta = u @ v.T
                # We don't construct Theta explicitly (O(N^2)), we keep u and v (O(N))
                
                # --- 4. Steepest Descent Lagrange Solver (Root Finding) ---
                # We need to find lambda* such that h(lambda) = <Theta, msign(M_tilde + lambda * Theta)> = 0
                # h(lambda) = u.T @ msign(M_tilde + lambda * u @ v.T) @ v  (Scalar per matrix)
                
                # Helper to compute msign using Newton-Schulz
                def get_phi(lam_val):
                    # X = M_tilde + lam * Theta
                    # Theta is rank-1: u @ v.T. 
                    # Broadcasting lambda across batch dimension if h > 1
                    term = (u @ v.transpose(-2, -1)) * lam_val
                    X = m_tilde + term
                    return zeropower_via_newtonschulz5(X, steps=ns_steps) # Use 8 steps as per paper

                # Helper to compute h(lambda)
                def h_func(lam_val):
                    Phi = get_phi(lam_val)
                    # Trace(Theta.T @ Phi) = Trace(v @ u.T @ Phi) = u.T @ Phi @ v
                    # Efficient computation:
                    # Phi @ v: (..., m, n) @ (..., n, 1) -> (..., m, 1)
                    # u.T @ result: (..., 1, m) @ (..., m, 1) -> (..., 1, 1)
                    val = (u.transpose(-2, -1) @ Phi @ v).squeeze(-1).squeeze(-1)
                    return val # Returns tensor of shape (batch/heads,)

                # --- Bracketing & Bisection ---
                # Initial Bracket [a, b]. Root is usually close to 0.
                # Paper Appendix A.2: lambda is bounded by [-2||G||_*, 2||G||_*]. 
                # Since M_tilde is normalized, bound is approx [-2, 2] or smaller.
                
                # Note: This implementation assumes batch processing for heads. 
                # We perform bisection element-wise for the batch/heads.
                
                # Initialization
                lambdas = torch.zeros(d_out if d_out == 1 else param_data.shape[:-2], device=p.device) # Placeholder shape logic
                # For simplicity in this template, let's assume standard bisection loop 
                # processing all heads in parallel using tensor operations.
                
                low = torch.tensor(-1.0, device=p.device).broadcast_to(h_func(0).shape)
                high = torch.tensor(1.0, device=p.device).broadcast_to(low.shape)
                
                # Exponential Bracketing (Simplified for code brevity, assuming root in [-1, 1] usually works 
                # due to normalization, but rigorous impl would expand if signs don't match)
                # In paper: "start from 0 and exponentially expand"
                
                # Bisection Search
                for _ in range(max_iter):
                    mid = (low + high) / 2
                    h_val = h_func(mid.view([-1, 1, 1] if mid.ndim>0 else [])) # reshaping for broadcast
                    
                    # If h(mid) > 0, root is to the left (assuming monotonicity), so high = mid
                    # Note: h(lambda) is monotonically non-decreasing.
                    # if h > 0: high = mid; else: low = mid
                    mask = (h_val > 0)
                    high = torch.where(mask, mid, high)
                    low = torch.where(~mask, mid, low)
                    
                    if (high - low).abs().max() < tol:
                        break
                
                lambda_star = (low + high) / 2
                
                # --- 5. Final Update Calculation ---
                # Phi = msign(M_tilde + lambda* Theta)
                Phi = get_phi(lambda_star.view([-1, 1, 1] if lambda_star.ndim>0 else []))
                
                # Update Rule: W_{t+1} = W_t - eta * R * Phi
                # param_data is already W_t (retracted)
                update_step = Phi.mul(R * lr)
                param_data.sub_(update_step)

                # --- 6. Post-processing (Reshape back) ---
                if is_reshaped:
                    # rearrange back: h d n -> (h d) n
                    p.data.copy_(rearrange(param_data, 'h d n -> (h d) n', h=reshape_heads))
                else:
                    p.data.copy_(param_data)
                    
                state['step'] += 1

        return