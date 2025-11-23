"""
This training script can be run both on a single gpu in debug mode,
and also in a larger training run with distributed data parallel (ddp).

To run on a single GPU, example:
$ python train.py --batch_size=32 --compile=False

To run with DDP on 4 gpus on 1 node, example:
$ torchrun --standalone --nproc_per_node=4 train.py

To run with DDP on 4 gpus across 2 nodes, example:
- Run on the first (master) node with example IP 123.456.123.456:
$ torchrun --nproc_per_node=8 --nnodes=2 --node_rank=0 --master_addr=123.456.123.456 --master_port=1234 train.py
- Run on the worker node:
$ torchrun --nproc_per_node=8 --nnodes=2 --node_rank=1 --master_addr=123.456.123.456 --master_port=1234 train.py
(If your cluster does not have Infiniband interconnect prepend NCCL_IB_DISABLE=1)
"""


import torch
import copy

def gpt2_num_params(
    n_layer: int,
    n_head: int,
    n_embd: int,
    block_size: int,
    *,
    vocab_size: int = 50304,
    tie_embeddings: bool = True,      # GPT-2 ties token embedding with LM head
    linear_bias: bool = True,         # biases in all Linear layers (QKV, attn out, MLP)
    ln_bias: bool = True,             # LayerNorm has weight + bias (GPT-2 style)
    lm_head_bias: bool = False        # output head bias (GPT-2 typically False)
) -> int:
    """
    Parameter count for a GPT-2 style model (decoder-only Transformer).
    Matches the common GPT-2 / Hugging Face GPT2 conventions by default.

    Assumptions:
      - Attention uses a single Linear for [Q,K,V] of shape (n_embd, 3*n_embd)
      - MLP hidden size = 4 * n_embd
      - Learned token + positional embeddings
      - Final LayerNorm before LM head
      - If tie_embeddings=True, LM head shares weights with token embedding (no extra weight)
    """
    assert n_embd % n_head == 0, "n_embd must be divisible by n_head"

    # === Embeddings ===
    token_emb = vocab_size * n_embd
    pos_emb   = block_size * n_embd

    # === Per block ===
    # LayerNorms (ln_1, ln_2): each has weight (+ optional bias), size n_embd
    ln_per = (1 + int(ln_bias)) * n_embd  # weight always + optional bias
    ln_all = 2 * ln_per

    # Attention
    qkv_w = n_embd * (3 * n_embd)
    qkv_b = (3 * n_embd) if linear_bias else 0
    attn_out_w = n_embd * n_embd
    attn_out_b = n_embd if linear_bias else 0

    # MLP (GeLU in between; no params there)
    mlp_fc1_w = n_embd * (4 * n_embd)
    mlp_fc1_b = (4 * n_embd) if linear_bias else 0
    mlp_fc2_w = (4 * n_embd) * n_embd
    mlp_fc2_b = n_embd if linear_bias else 0

    per_block = (
        ln_all +
        qkv_w + qkv_b +
        attn_out_w + attn_out_b +
        mlp_fc1_w + mlp_fc1_b +
        mlp_fc2_w + mlp_fc2_b
    )

    # === Final LayerNorm ===
    final_ln = (1 + int(ln_bias)) * n_embd

    # === LM head ===
    if tie_embeddings:
        lm_head = (vocab_size if lm_head_bias else 0)  # only bias if enabled
    else:
        lm_head = vocab_size * n_embd + (vocab_size if lm_head_bias else 0)

    total = token_emb + pos_emb + n_layer * per_block + final_ln + lm_head
    return int(total)


import os
import time
import math
from contextlib import nullcontext

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group

from model import GPTConfig, GPT,Block

# -----------------------------------------------------------------------------
# default config values designed to train a gpt2 (124M) on OpenWebText
# I/O
num_GPUs=torch.cuda.device_count()
eval_iters = 200
eval_only = False # if True, script exits right after the first eval
# wandb logging
wandb_log = True # disabled by default
# data
dataset = 'openwebtext'
gradient_accumulation_steps = 8 # used to simulate larger batch sizes
batch_size = 8 # if gradient_accumulation_steps > 1, this is the micro-batch size
block_size = 1024
# model
n_layer = 12
n_head = 12
n_embd = 768
dropout = 0.0 # for pretraining 0 is good, for finetuning try 0.1+
bias = False # do we use bias inside LayerNorm and Linear layers?
# adamw optimizer
learning_rate = 5e-3 # max learning rate
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0 # clip gradients at this value, or disable if == 0.0
# learning rate decay settings
decay_lr = True # whether to decay the learning rate
min_lr = 0.0 # minimum learning rate, should be ~= learning_rate/10 per Chinchilla
# DDP settings
backend = 'nccl' # 'nccl', 'gloo', etc.
# system
device = 'cuda' # examples: 'cpu', 'cuda', 'cuda:0', 'cuda:1' etc., or try 'mps' on macbooks
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16' # 'float32', 'bfloat16', or 'float16', the latter will auto implement a GradScaler
compile = True # use PyTorch 2.0 to compile the model to be faster
optim_type='muon3'#'adam'#shampoo
max_iters = 100000


lr_type='WSD'
bs_type='WSD'
cooldown=0.8
save_checkpoint=False
auto_bs=True
# -----------------------------------------------------------------------------
config_keys = [k for k,v in globals().items() if not k.startswith('_') and isinstance(v, (int, float, bool, str))]
exec(open('configurator.py').read()) # overrides from command line or config file
config = {k: globals()[k] for k in config_keys} # will be useful for logging
# -----------------------------------------------------------------------------
nnodes=int(os.environ.get("SLURM_JOB_NUM_NODES", 1))
total_bs = gradient_accumulation_steps*batch_size*num_GPUs*nnodes
eval_interval = math.ceil(max_iters/200)
log_interval = eval_interval
lr_decay_iters = max_iters # should be ~= max_iters per Chinchilla

def get_bs(it,max_iters,cooldown,total_bs):
    total_tokens=total_bs*max_iters
    denominator=math.sqrt((1+cooldown)*max_iters)
    """
    Compute the batch size for iteration it given WSD
    """
    # WSD: Warmup → constant → linear decay over last 20%
    if it < int(max_iters * cooldown):
        return total_tokens/denominator*math.sqrt(1/(max_iters+cooldown*max_iters-2*it))
    return total_tokens/denominator*math.sqrt(1/(max_iters -cooldown*max_iters))


def get_grad_accum_seq(max_iters,bs_type):
    seq=np.zeros(max_iters+1)
    T=max_iters
    if bs_type=='WSD':
        for it in range(len(seq)):
            if it < int(T * cooldown):
                seq[it]=np.sqrt(1/(T+cooldown*T-2*it))
            else:
                seq[it]=np.sqrt(1/(T -cooldown*T))
    elif bs_type=='cosine':
        t=np.arange(len(seq))
        denom = np.pi*(T - t) - T*np.sin(np.pi*t/T)
        denom = np.clip(denom, 1e-12, None)  # ensure positive
        seq = np.sqrt(np.pi/2)*(1+np.cos(np.pi*t/T))/np.sqrt(denom)
    elif bs_type=='cyclic':
        num_cycles = 5.0 # up and down for 5 times
        cycle_length = T / num_cycles
        min_factor, max_factor = 1.0, 4.0
        for it in range(len(seq)):
            # position within current cycle [0, 1)
            cycle_pos = (it % cycle_length) / cycle_length
            if cycle_pos < 0.5:
                # ramp up first half-cycle
                seq[it] = min_factor + 2 * cycle_pos * (max_factor - min_factor)
            else:
                # ramp down second half-cycle
                seq[it] = min_factor + 2 * (1.0 - cycle_pos) * (max_factor - min_factor)
    return np.maximum(np.ceil(seq/np.sum(seq)*gradient_accumulation_steps*max_iters),1).astype(np.int64)
            
grad_accum_seq = get_grad_accum_seq(max_iters, bs_type)

# various inits, derived attributes, I/O setup
ddp = int(os.environ.get('RANK', -1)) != -1 # is this a ddp run?
if ddp:
    init_process_group(backend=backend)
    ddp_rank = int(os.environ['RANK'])
    ddp_local_rank = int(os.environ['LOCAL_RANK'])
    ddp_world_size = int(os.environ['WORLD_SIZE'])
    device = f'cuda:{ddp_local_rank}'
    torch.cuda.set_device(device)
    master_process = ddp_rank == 0 # this process will do logging, checkpointing etc.
    seed_offset = ddp_rank # each process gets a different seed
    # world_size number of processes will be training simultaneously, so we can scale
    # down the desired gradient accumulation iterations per process proportionally
    #assert gradient_accumulation_steps % ddp_world_size == 0
    #gradient_accumulation_steps //= ddp_world_size
else:
    # if not ddp, we are running on a single gpu, and one process
    master_process = True
    seed_offset = 0
    ddp_world_size = 1
tokens_per_iter = gradient_accumulation_steps * ddp_world_size * batch_size * block_size
print(f"tokens per iteration will be: {tokens_per_iter:,}")

if master_process:
    os.makedirs('checkpointsBS', exist_ok=True)
torch.manual_seed(1337 + seed_offset)
torch.backends.cuda.matmul.allow_tf32 = True # allow tf32 on matmul
torch.backends.cudnn.allow_tf32 = True # allow tf32 on cudnn
device_type = 'cuda' if 'cuda' in device else 'cpu' # for later use in torch.autocast
# note: float16 data type will automatically use a GradScaler
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# poor man's data loader
data_dir = os.path.join('data', dataset)
def get_batch(split):
    # We recreate np.memmap every batch to avoid a memory leak, as per
    # https://stackoverflow.com/questions/45132940/numpy-memmap-memory-usage-want-to-iterate-once/61472122#61472122
    if split == 'train':
        data = np.memmap(os.path.join(data_dir, 'train.bin'), dtype=np.uint16, mode='r')
    else:
        data = np.memmap(os.path.join(data_dir, 'val.bin'), dtype=np.uint16, mode='r')
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix])
    if device_type == 'cuda':
        # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y

# model init
model_args = dict(n_layer=n_layer, n_head=n_head, n_embd=n_embd, block_size=block_size,
                  bias=bias, vocab_size=50304, dropout=dropout,weight_tying=False) # start with model_args from command line

print("defaulting to vocab_size of GPT-2 to 50304 (50257 rounded up for efficiency)")

num_params=gpt2_num_params(model_args['n_layer'],model_args['n_head'],model_args['n_embd'],model_args['block_size'])
wandb_run_name = f'{n_layer},{n_head},{n_embd}_{optim_type}-step{max_iters}-{bs_type}:B{total_bs}-{lr_type}:lr{learning_rate}-seq{block_size}-N{num_params/1e6:.1f}M-BS{auto_bs}'

# init these up here, can override if init_from='resume' (i.e. from a checkpoint)
iter_num = 0
best_val_loss = 1e9
wandb_id = None
checkpoint_path='checkpointsBS/'+wandb_run_name+'.pt'
if not os.path.isfile(checkpoint_path):
    # init a new model from scratch
    print("Initializing a new model from scratch")
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
    
else:        
    print(f"Loading checkpoint '{checkpoint_path}'")
    checkpoint = torch.load(checkpoint_path, map_location='cpu',weights_only=False)
    checkpoint_model_args = checkpoint['model_args']
    # force these config attributes to be equal otherwise we can't even resume training
    # the rest of the attributes (e.g. dropout) can stay as desired from command line
    for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
        model_args[k] = checkpoint_model_args[k]
    # create the model
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
    state_dict = checkpoint['model_state_dict']
    # fix the keys of the state dictionary :(
    # honestly no idea how checkpoints sometimes get this prefix, have to debug more
    unwanted_prefix = '_orig_mod.'
    for k,v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
    iter_num = checkpoint['iter_num']
    best_val_loss = checkpoint['best_val_loss']
    wandb_id = checkpoint['wandb_id']
        

# crop down the model block size if desired, using model surgery
if block_size < model.config.block_size:
    model.crop_block_size(block_size)
    model_args['block_size'] = block_size # so that the checkpoint will have the right value
model.to(device)

# initialize a GradScaler. If enabled=False scaler is a no-op
scaler = torch.cuda.amp.GradScaler(enabled=(dtype == 'float16'))

# optimizer
optimizer = model.configure_optimizers(optim_type,weight_decay, learning_rate, (beta1, beta2), device_type)


if os.path.isfile(checkpoint_path):
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

checkpoint = None # free up memory

# compile the model
if compile:
    print("compiling the model... (takes a ~minute)")
    unoptimized_model = model
    model = torch.compile(model) # requires PyTorch 2.0

# wrap model into DDP container
if ddp:
    model = DDP(model, device_ids=[ddp_local_rank])

# helps estimate an arbitrarily accurate loss over either split using many batches
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            with ctx:
                logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


def get_lr(it, lr_scheduler_type='WSD'):
    """
    Compute the learning rate for iteration it given a scheduler type.
    Supported types:
      - 'constant'
      - 'linear'
      - 'cosine'
      - 'cyclic'       # now 10 cycles
      - 'WSD'
    """
    # CONSTANT: always the base LR
    if lr_scheduler_type == 'constant':
        return learning_rate

    # For schedulers that use a 2% warmup
    if lr_scheduler_type in ('linear',
                             'cosine',
                             'WSD'):
        warmup_iters = int(max_iters * 0.02)

    # LINEAR DECAY WITH WARMUP
    if lr_scheduler_type == 'linear':
        if it < warmup_iters:
            return learning_rate * (it + 1) / (warmup_iters + 1)
        if it >= max_iters:
            return min_lr
        decay_ratio = (it - warmup_iters) / (max_iters - warmup_iters)
        return min_lr + (1.0 - decay_ratio) * (learning_rate - min_lr)

    # COSINE DECAY WITH WARMUP
    if lr_scheduler_type == 'cosine':
        if it < warmup_iters:
            return learning_rate * (it + 1) / (warmup_iters + 1)
        if it >= max_iters:
            return min_lr
        decay_ratio = (it - warmup_iters) / (max_iters - warmup_iters)
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return min_lr + coeff * (learning_rate - min_lr)

    # WSD: Warmup → constant → linear decay over last 20%
    if lr_scheduler_type == 'WSD':
        decay_start = int(max_iters * cooldown)
        if it < warmup_iters:
            return learning_rate * (it + 1) / (warmup_iters + 1)
        if it < decay_start:
            return learning_rate
        if it >= max_iters:
            return min_lr
        decay_ratio = (it - decay_start) / (max_iters - decay_start)
        return min_lr + (1.0 - decay_ratio) * (learning_rate - min_lr)

    # CYCLIC: 10 triangular cycles between min_lr and learning_rate
    if lr_scheduler_type == 'cyclic':
        num_cycles = 5.0
        cycle_length = max_iters / num_cycles
        # position within current cycle [0, 1)
        cycle_pos = (it % cycle_length) / cycle_length
        if cycle_pos < 0.5:
            # ramp up first half-cycle
            return min_lr + 2 * cycle_pos * (learning_rate - min_lr)
        else:
            # ramp down second half-cycle
            return min_lr + 2 * (1.0 - cycle_pos) * (learning_rate - min_lr)

    raise ValueError(f"Unknown lr_scheduler_type: {lr_scheduler_type}")


def B_from_etas(max_iters,total_bs):
    total_tokens=total_bs*max_iters
    etas=[get_lr(it) for it in range(max_iters)]
    etas = np.array(etas, dtype=float)
    suffix_sum = np.cumsum(etas[::-1])[::-1]  # suffix_sum[t] = sum_{s=t}^T eta_s
    Q = np.sqrt(1.0 / suffix_sum)       # Compute Q_t for t=1..T-1
    return etas*Q/sum(etas*Q)*total_tokens
B_sequence = B_from_etas(max_iters, total_bs)

# logging
if wandb_log and master_process:
    import wandb
    wandb.init(project='nanogptBSscaling', name=wandb_run_name,
               config=config, id=wandb_id, resume="allow")
    artifact = wandb.Artifact('train_script', type='code')
    # artifact.add_file('train_depth_simplified_final.py')
    wandb.log_artifact(artifact)

# training loop
X, Y = get_batch('train') # fetch the very first batch
t0 = time.time()
local_iter_num = 0 # number of iterations in the lifetime of this process
running_mfu = -1.0

while True:    
    # forward backward update, with optional gradient accumulation to simulate larger batch size
    # and using the GradScaler if data type is float16
    if auto_bs==True:
        #gradient_accumulation_steps = math.ceil(get_bs(iter_num,max_iters,cooldown,total_bs)/(batch_size*num_GPUs*nnodes))
        gradient_accumulation_steps = grad_accum_seq[iter_num]
    for micro_step in range(gradient_accumulation_steps):
        if ddp: 
            # in DDP training we only need to sync gradients at the last micro step.
            # the official way to do this is with model.no_sync() context manager, but
            # I really dislike that this bloats the code and forces us to repeat code
            # looking at the source of that context manager, it just toggles this variable
            model.require_backward_grad_sync = (micro_step == gradient_accumulation_steps - 1)
        with ctx:
            logits, loss = model(X, Y)
            loss = loss / gradient_accumulation_steps # scale the loss to account for gradient accumulation
        # immediately async prefetch next batch while model is doing the forward pass on the GPU
        X, Y = get_batch('train')
        # backward pass, with gradient scaling if training in fp16
        scaler.scale(loss).backward()

    # determine and set the learning rate for this iteration
    lr = get_lr(iter_num, lr_type) if decay_lr else learning_rate
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    # evaluate the loss on train/val sets and write checkpoints
    if iter_num % eval_interval == 0 and master_process:
        grad_norm2=0
        param_norm2=0
        for n,p in model.module.named_parameters():
            if p.requires_grad:
                grad_norm2 += (torch.norm(p.grad.data)**2).item()
            else:
                print(n)
            param_norm2 += (torch.norm(p.data)**2).item()

        losses = estimate_loss()
        print(f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}, grad accum {gradient_accumulation_steps}")
        
        num_params=gpt2_num_params(model_args['n_layer'],model_args['n_head'],model_args['n_embd'],model_args['block_size'])
        if wandb_log:
            wandb.log({
                "iter": iter_num,
                "train/loss": losses['train'],
                "val/loss": losses['val'],
                "lr": lr,
                "mfu": running_mfu*100, # convert to percentage
                'grad norm':math.sqrt(grad_norm2),
                'param norm':math.sqrt(param_norm2),
                "bs": gradient_accumulation_steps*batch_size*num_GPUs*nnodes,
            }, step=iter_num)

        # saving checkpoint
        checkpoint = {
            'model_state_dict': model.module.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'iter_num': iter_num,
            'wandb_id': wandb.run.id,
            'config': config,
            'best_val_loss': best_val_loss,
            'model_args': model_args,
        }
        def atomic_torch_save(obj, final_path: str):
            directory = os.path.dirname(final_path) or "."
            tmp_path = f"{final_path}.tmp"
        
            # write to temp file
            with open(tmp_path, "wb") as f:
                torch.save(obj, f)
                f.flush()
                os.fsync(f.fileno())
        
            # rename + fsync directory
            dir_fd = os.open(directory, os.O_DIRECTORY)
            os.replace(tmp_path, final_path)   # atomic swap
            os.fsync(dir_fd)                   # persist rename
            os.close(dir_fd)                   # close the fd
        if save_checkpoint==True:
            atomic_torch_save(checkpoint, checkpoint_path)
        #torch.save(checkpoint, checkpoint_path)
        if losses['val'] < best_val_loss:
            best_val_loss = losses['val']
    if iter_num == 0 and eval_only:
        break

    # clip the gradient
    if grad_clip != 0.0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    # step the optimizer and scaler if training in fp16
    scaler.step(optimizer)
    scaler.update()
    # flush the gradients as soon as we can, no need for this memory anymore
    optimizer.zero_grad(set_to_none=True)

    # timing and logging
    t1 = time.time()
    dt = t1 - t0
    t0 = t1
    if iter_num % log_interval == 0 and master_process:
        # get loss as float. note: this is a CPU-GPU sync point
        # scale up to undo the division above, approximating the true total loss (exact would have been a sum)
        lossf = loss.item() * gradient_accumulation_steps
        if local_iter_num >= 5: # let the training loop settle a bit
            mfu = model.module.estimate_mfu(batch_size * gradient_accumulation_steps, dt)
            running_mfu = mfu if running_mfu == -1.0 else 0.9*running_mfu + 0.1*mfu
        print(f"iter {iter_num}: loss {lossf:.4f}, time {dt*1000:.2f}ms, mfu {running_mfu*100:.2f}%")
    iter_num += 1
    local_iter_num += 1

    # termination conditions
    if iter_num > max_iters:
        break