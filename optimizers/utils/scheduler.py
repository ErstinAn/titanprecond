import torch.optim as optim
import torch

class WarmupScheduler(optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, warmup_steps, init_lr, ratio = 0.01, last_epoch = -1):
        """
        Args: 
            Optimizer: PyTorch optimizer object
            warmup_steps: Number of warmup steps
            init_ratio: Initial ratio of the learning rate
            last_step: Last epoch
        """

        self.warmup_steps = warmup_steps
        self.init_lr = init_lr * ratio
        self.lr = init_lr
        super().__init__(optimizer, last_epoch = last_epoch)

    def get_lr(self):
        if self.last_epoch <= self.warmup_steps:
            lr = self.init_lr + (self.lr - self.init_lr) * (self.last_epoch / self.warmup_steps)
        else:
            lr = self.lr
            
        # Simply multiply all learning rates by ratio
        return [lr for _ in self.optimizer.param_groups]

    def get_last_lr(self):
        return self._last_lr


class CustomOneCycleLR(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, max_lr, total_steps, pct_start=0.3,
                 div_factor=25., final_div_factor=1e4,
                 cycle_momentum=True, base_momentum=0.85, max_momentum=0.95):
        # Learning rate parameters
        self.max_lr = max_lr
        self.total_steps = total_steps
        self.pct_start = pct_start
        self.div_factor = div_factor
        self.final_div_factor = final_div_factor
        self.step_size_up = int(total_steps * pct_start)
        self.step_size_down = total_steps - self.step_size_up
        
        # Momentum parameters
        self.cycle_momentum = cycle_momentum
        self.base_momentum = base_momentum
        self.max_momentum = max_momentum
        
        # Initialize momentum values if cycling momentum
        if self.cycle_momentum:
            if 'momentum' not in optimizer.defaults and 'betas' not in optimizer.defaults:
                raise ValueError('Optimizer must support momentum with `momentum` option'
                               ' or `betas` option')
            self.use_beta1 = 'betas' in optimizer.defaults
            
        super().__init__(optimizer)

    def get_lr(self):
        import math  # 使用math.pi代替torch.pi
        
        # Calculate where in the cycle we are
        if self.last_epoch <= self.step_size_up:
            # We're in the ramp-up phase
            r = float(self.last_epoch) / float(self.step_size_up)
            # Use cosine function for smooth increase
            cos_out = (1 + math.cos(math.pi + r * math.pi)) / 2
            ratio = 1/self.div_factor + (1 - 1/self.div_factor) * cos_out
        else:
            # We're in the ramp-down phase
            r = float(self.last_epoch - self.step_size_up) / float(self.step_size_down)
            # Use cosine function for smooth decrease
            cos_out = (1 + math.cos(r * math.pi)) / 2
            ratio = cos_out * (1 - 1/(self.div_factor * self.final_div_factor))

        return [base_lr * ratio for base_lr in self.base_lrs]

    def step(self, epoch=None):
        # Update learning rate
        super().step(epoch)
        
        # Update momentum if cycling
        if self.cycle_momentum:
            import math
            
            if self.last_epoch <= self.step_size_up:
                r = float(self.last_epoch) / float(self.step_size_up)
                cos_out = (1 + math.cos(math.pi + r * math.pi)) / 2
                momentum = self.max_momentum - (self.max_momentum - self.base_momentum) * cos_out
            else:
                r = float(self.last_epoch - self.step_size_up) / float(self.step_size_down)
                cos_out = (1 + math.cos(r * math.pi)) / 2
                momentum = self.base_momentum + (self.max_momentum - self.base_momentum) * cos_out
                
            # Update momentum in optimizer
            for pg in self.optimizer.param_groups:
                if self.use_beta1:
                    # For Adam-like optimizers
                    pg['betas'] = (momentum, pg['betas'][1])
                else:
                    # For SGD-like optimizers
                    pg['momentum'] = momentum

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# 
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

class ScheduleFreeWrapper:
    r"""
        Wrap any optimizer to make it Schedule-Free. 
        
        This version uses a memory-efficient swap operation but may be slower than the reference version. In most cases
        the performance difference is negligible.
        For the best possible performance and memory-usage, Schedule-Free needs 
        to be directly integrated with the base optimizer.

        When using this version, you can disable the base optimizer's 
        momentum, as it's no longer necessary when using our wrapper's 
        momentum (although you can use both types of momentum if you want).


        Example usage:
        ```
        base_optimizer = torch.optim.RMSprop(model.parameters(), lr=0.0025)
        optimizer = ScheduleFreeWrapper(
            base_optimizer, momentum=0.9, weight_decay_at_y=0.1)
        ```

        If you set weight decay on the base optimizer, it computes weight decay
        at $z$. We offer the option to compute weight decay at $y$, via the 
        `weight_decay_at_y` parameter, which seems to give better results in 
        our experiments. This approach to decay only works correctly if the base
        optimizer uses group["lr"] as the current learning rate. 

        base (torch.optim.Optimizer): 
            PyTorch optimizer object
        momentum (float): Apply momentum on the outer optimizer (default 0.9)
        weight_decay_at_y (float): 
            Weight decay calculated at the y point. Set weight decay on the 
            inner optimizer to instead calculate at z (default: 0).
        r (float): Use polynomial weighting in the average 
            with power r (default 0).
        weight_lr_power (float): During warmup, the weights in the average will
            be equal to lr raised to this power. Set to 0 for no weighting
            (default 2.0).
    """
    def __init__(self, 
                 base : torch.optim.Optimizer, 
                 weight_decay_at_y : float = 0.0,
                 momentum : float = 0.9,
                 weight_lr_power : float = 2,
                 r : float = 0):

        self.base = base
        self.weight_decay_at_y = weight_decay_at_y
        self.weight_lr_power = weight_lr_power
        self.r = r
        self.momentum = momentum
        self.train_mode = False


    def add_param_group(self, param_group):
        return self.base.add_param_group(param_group)

    def load_state_dict(self, state_dict):
        return self.base.load_state_dict(state_dict)

    def state_dict(self):
        return self.base.state_dict()
        
    def zero_grad(self, set_to_none=True):
        return self.base.zero_grad(set_to_none)

    @property
    def param_groups(self):
        return self.base.param_groups

    @property
    def state(self):
        return self.base.state

    @torch.no_grad()
    def eval(self):
        if self.train_mode:
            for group in self.param_groups:
                for p in group['params']:
                    state = self.state[p]
                    if 'z' in state:
                        # Set p to x
                        p.lerp_(end=state['z'], weight=1-1/self.momentum)
        self.train_mode = False

    @torch.no_grad()
    def train(self):
        if not self.train_mode:
            for group in self.param_groups:
                for p in group['params']:
                    state = self.state[p]
                    if 'z' in state:
                        # Set p to y
                        p.lerp_(end=state['z'], weight=1-self.momentum)
        self.train_mode = True

    @staticmethod
    def swap(x, y):
        # If this crashes use ScheduleFreeWrapperReference instead
        x.view(torch.uint8).bitwise_xor_(y.view(torch.uint8))
        y.view(torch.uint8).bitwise_xor_(x.view(torch.uint8))
        x.view(torch.uint8).bitwise_xor_(y.view(torch.uint8))

    @torch.no_grad()
    def step(self, closure=None):
        if not self.train_mode:
            raise Exception("Optimizer was not in train mode when step is called. "
                            "Please insert .train() and .eval() calls on the "
                            "optimizer. See documentation for details.")

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            for p in group['params']:
                if p.grad is None:
                    continue
                state = self.state[p]

                if 'z' not in state:
                    state['z'] = torch.clone(p, memory_format=torch.preserve_format)

                z = state['z']

                # Apply weight_decay_at_y
                if self.weight_decay_at_y != 0.0:
                    z.sub_(p, alpha=lr*self.weight_decay_at_y)    
                    p.sub_(p, alpha=lr*self.weight_decay_at_y*(1-self.momentum))

                # Unextrapolate p converting from y -> x
                p.lerp_(end=z, weight=1-1/self.momentum)

                # Swap x into z buffer temporarily
                self.swap(z, p)

                # Now state['z'] is x and p is z.

        #######
        # Apply step to z
        self.base.step()

        ######
        for group in self.param_groups:
            weight_lr_power = self.weight_lr_power
            r = self.r
            k = group.get('k', 0)
            d = group.get('d', 1.0)
            lr = group['lr']*d
            lr_max = group['lr_max'] = max(lr, group.get('lr_max', 0))
            
            weight = ((k+1)**r) * (lr_max**weight_lr_power)
            weight_sum = group['weight_sum'] = group.get('weight_sum', 0.0) + weight

            ckp1 = weight/weight_sum

            for p in group['params']:
                if p.grad is None:
                    continue
                
                state = self.state[p]
                z = state['z']

                # Swap x back out of z buffer, leaving p as x
                self.swap(z, p)

                # Update x
                p.lerp_(end=z, weight=ckp1)

                # Now set p to y
                p.lerp_(end=state['z'], weight=1-self.momentum)

            group['k'] = k+1

        return loss