import torch
import math
from config import *
import math

class adamw(torch.optim.Optimizer):
    def __init__(self, parameters, names, cfg):
        defaults = dict(lr = cfg.optimizer.learning_rate, weight_decay= cfg.optimizer.weight_decay, 
                        damping = cfg.optimizer.damping, momentum = cfg.optimizer.beta1, beta2 = cfg.optimizer.beta2)
        super().__init__(parameters, defaults)
        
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