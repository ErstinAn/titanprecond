"""
GPT model (rewrite, a lot simpler)
Notable features:
- rotary embeddings (and no positional embeddings)
- QK norm
- untied weights for token embedding and lm_head
- SwiGLU activation in MLP
- norm after token embedding
- no learnable params in rmsnorm
- no bias in linear layers
- Multi-Query Attention (MQA) support for more efficient inference
"""

import math
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def norm(x):
    # Purely functional rmsnorm with no learnable params
    return F.rms_norm(x, (x.size(-1),))


def apply_rotary_emb(x, cos, sin):
    assert x.ndim == 4  # multihead attention
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:] # split up last time into two halves
    y1 = x1 * cos + x2 * sin # rotate pairs of dims
    y2 = x1 * (-sin) + x2 * cos
    out = torch.cat([y1, y2], 3) # re-assemble
    out = out.to(x.dtype) # ensure input/output dtypes match
    return out


def repeat_kv(x, n_rep):
    """torch.repeat_interleave(x, dim=1, repeats=n_rep)"""
    if n_rep == 1:
        return x
    bs, n_kv_heads, slen, head_dim = x.shape
    return (
        x[:, :, None, :, :]
        .expand(bs, n_kv_heads, n_rep, slen, head_dim)
        .reshape(bs, n_kv_heads * n_rep, slen, head_dim)
    )


def _diagnose_sdpa(q, k, v, check_fn, report_fn, prefix, head_dim):
    """Lightweight SDPA diagnosis: sample one batch element + one head to avoid B*H*T*T memory."""
    check_fn(q, f"{prefix} | SDPA input Q")
    check_fn(k, f"{prefix} | SDPA input K")
    check_fn(v, f"{prefix} | SDPA input V")
    # Sample first batch element, first head for score analysis
    q_sample = q[0, 0].float()  # (T, D)
    k_sample = k[0, 0].float()  # (T, D)
    scores = q_sample @ k_sample.T / math.sqrt(head_dim)
    s_nan = torch.isnan(scores).any().item()
    s_inf = torch.isinf(scores).any().item()
    valid_mask = ~(torch.isnan(scores) | torch.isinf(scores))
    if valid_mask.any():
        s_min = scores[valid_mask].min().item()
        s_max = scores[valid_mask].max().item()
        report_fn(f"    [SDPA] scores NaN: {s_nan}, Inf: {s_inf}, score range: [{s_min:.2e}, {s_max:.2e}]")
    else:
        report_fn(f"    [SDPA] scores NaN: {s_nan}, Inf: {s_inf}, ALL scores NaN/Inf")
    if s_inf:
        report_fn(f"    [SDPA] --> Overflow in attention scores")
    report_fn(f"    [SDPA] Q abs max: {q[0,0].float().abs().max().item():.3e}, "
              f"K abs max: {k[0,0].float().abs().max().item():.3e}")


class CausalSelfAttention(nn.Module):
    _nan_check_fn = None
    _nan_report_fn = None

    def __init__(self, config, layer_idx):
        super().__init__()
        self._nan_diag_prefix = ""
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        self.QK_norm = config.QK_norm
        assert self.n_embd % self.n_head == 0
        assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0
        self.c_q = nn.Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_Aproj = nn.Linear(self.n_embd, self.n_embd, bias=False)

    def forward(self, x, cos_sin, kv_cache):
        B, T, C = x.size()

        # Project the input to get queries, keys, and values
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)

        # Apply Rotary Embeddings to queries and keys to get relative positional encoding
        cos, sin = cos_sin
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin) # QK rotary embedding
        chk = self._nan_check_fn
        if chk is not None:
            chk(q, f"{self._nan_diag_prefix} | apply_rotary_emb(q)")
            chk(k, f"{self._nan_diag_prefix} | apply_rotary_emb(k)")
        if self.QK_norm:
            q, k = norm(q), norm(k) # QK norm
            if chk is not None:
                chk(q, f"{self._nan_diag_prefix} | QK_norm(q)")
                chk(k, f"{self._nan_diag_prefix} | QK_norm(k)")
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2) # make head be batch dim, i.e. (B, T, H, D) -> (B, H, T, D)

        # Apply KV cache: insert current k,v into cache, get the full view so far
        if kv_cache is not None:
            k, v = kv_cache.insert_kv(self.layer_idx, k, v)
        Tq = q.size(2) # number of queries in this forward pass
        Tk = k.size(2) # number of keys/values in total (in the cache + current forward pass)

        # Apply MQA: replicate the key/value heads for each query head
        nrep = self.n_head // self.n_kv_head
        k, v = repeat_kv(k, nrep), repeat_kv(v, nrep)

        # Attention: queries attend to keys/values autoregressively. A few cases to handle:
        if kv_cache is None or Tq == Tk:
            # During training (no KV cache), attend as usual with causal attention
            # And even if there is KV cache, we can still use this simple version when Tq == Tk
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif Tq == 1:
            # During inference but with a single query in this forward pass:
            # The query has to attend to all the keys/values in the cache
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        else:
            # During inference AND we have a chunk of queries in this forward pass:
            # First, each query attends to all the cached keys/values (i.e. full prefix)
            attn_mask = torch.zeros((Tq, Tk), dtype=torch.bool, device=q.device) # True = keep, False = mask
            prefix_len = Tk - Tq
            if prefix_len > 0: # can't be negative but could be zero
                attn_mask[:, :prefix_len] = True
            # Then, causal attention within this chunk
            attn_mask[:, prefix_len:] = torch.tril(torch.ones((Tq, Tq), dtype=torch.bool, device=q.device))
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)

        # Check SDPA output for NaN/Inf
        if chk is not None and chk(y, f"{self._nan_diag_prefix} | F.scaled_dot_product_attention output"):
            _diagnose_sdpa(q, k, v, chk, self._nan_report_fn, self._nan_diag_prefix, self.head_dim)

        # Re-assemble the heads side by side and project back to residual stream
        y = y.transpose(1, 2).contiguous().view(B, T, -1)
        y = self.c_Aproj(y)
        return y


class MLP(nn.Module):
    _nan_check_fn = None

    def __init__(self, config):
        super().__init__()
        self._nan_diag_prefix = ""
        # SwiGLU: uses two projections to hidden dimension, one for gate and one for values
        hidden_dim = round((8 * config.n_embd) / 3)  # SwiGLU hidden dim
        self.c_fc = nn.Linear(config.n_embd, hidden_dim, bias=False)  # gate projection
        self.c_fc2 = nn.Linear(config.n_embd, hidden_dim, bias=False)  # up projection
        self.c_Mproj = nn.Linear(hidden_dim, config.n_embd, bias=False)  # down projection
        self.silu = nn.SiLU()  # SiLU activation as module for hook registration

    def forward(self, x):
        # SwiGLU: SiLU(gate) * up
        gate = self.silu(self.c_fc(x))  # apply SiLU (Swish) activation to gate
        up = self.c_fc2(x)  # no activation on up projection
        x = gate * up  # element-wise multiplication (gating mechanism)
        chk = self._nan_check_fn
        if chk is not None:
            chk(x, f"{self._nan_diag_prefix} | gate * up (SwiGLU)")
        x = self.c_Mproj(x)  # project back down to model dimension
        return x


class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)
        self.normalize_layer = config.normalize_layer
        if self.normalize_layer in ("pre-norm", "post-norm"):
            self.attn_norm = nn.RMSNorm(config.n_embd, eps=1e-6)
            self.mlp_norm = nn.RMSNorm(config.n_embd, eps=1e-6)

    def forward(self, x, cos_sin, kv_cache):
        if self.normalize_layer == "pre-norm":
            x = x + self.attn(self.attn_norm(x), cos_sin, kv_cache)
            x = x + self.mlp(self.mlp_norm(x))
        elif self.normalize_layer == "post-norm":
            x = self.attn_norm(x + self.attn(x, cos_sin, kv_cache))
            x = self.mlp_norm(x + self.mlp(x))
        else:  # "no-norm"
            x = x + self.attn(x, cos_sin, kv_cache)
            x = x + self.mlp(x)
        return x


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        # self.transformer = nn.ModuleDict({
        #     "wte": nn.Embedding(config.vocab_size, config.n_embd, max_norm=1.0, norm_type=2.0), # token embedding with norm constraint
        #     "h": nn.ModuleList([Block(config, layer_idx) for layer_idx in range(config.n_layers)]),
        # })
        assert config.normalize_layer in ("pre-norm", "post-norm", "no-norm"), f"Unsupported normalize_layer: {config.normalize_layer}"
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(config.vocab_size, config.n_embd), # token embedding with norm constraint
            "h": nn.ModuleList([Block(config, layer_idx) for layer_idx in range(config.n_layers)]),
        })
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.norm = nn.RMSNorm(config.n_embd, eps=1e-6) if config.normalize_layer == "pre-norm" else None
        if config.weight_tie:
            self.lm_head.weight = self.transformer.wte.weight  # weight tying
        # To support meta device initialization, we init the rotary embeddings here, but it's fake
        # As for rotary_seq_len, these rotary embeddings are pretty small/cheap in memory,
        # so let's just over-compute them, but assert fail if we ever reach that amount.
        # In the future we can dynamically grow the cache, for now it's fine.
        self.rotary_seq_len = config.block_size * 10 # 10X over-compute should be enough, TODO make nicer?
        head_dim = config.n_embd // config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False) # persistent=False means it's not saved to the checkpoint
        self.register_buffer("sin", sin, persistent=False)
        # Cast the embeddings from fp32 to bf16: optim can tolerate it and it saves memory: both in the model and the activations
        # self.transformer.wte.to(dtype=torch.bfloat16)

    def init_weights(self, constraint_type=None, radius_scale=None, qkv_split=False):
        self.apply(self._init_weights)

        # Apply constraint-based retraction if constraint_type is specified
        if constraint_type is not None:
            if radius_scale is None:
                radius_scale = 2.0  # default value
            for name, module in self.named_modules():
                if 'lm_head' not in name:
                    self._init_weights_constraint_retraction(module, name, constraint_type, radius_scale, qkv_split)

        # init the rotary embeddings
        head_dim = self.config.n_embd // self.config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.cos, self.sin = cos, sin

    def _init_weights(self, module):
        if isinstance(module, nn.Linear) and 'lm_head' not in module._get_name().lower():
        # if isinstance(module, nn.Linear):
            # https://arxiv.org/pdf/2310.17813
            fan_out = module.weight.size(0)
            fan_in = module.weight.size(1)
            # std = 1.0 / math.sqrt(fan_in)
            std = 1.0 / math.sqrt(fan_in) * min(1.0, math.sqrt(fan_out / fan_in))
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding) or 'lm_head' in module._get_name().lower():
        # elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _power_iteration_batched(self, W, steps=20):
        """Compute largest singular value using power iteration. Supports 2D and 3D tensors."""
        is_3d = W.ndim == 3
        if not is_3d:
            W = W.unsqueeze(0)

        b, m, n = W.shape
        v = torch.randn(b, n, 1, device=W.device, dtype=W.dtype)
        v = v / (v.norm(dim=1, keepdim=True) + 1e-8)

        for _ in range(steps):
            u = torch.bmm(W, v)
            u = u / (u.norm(dim=1, keepdim=True) + 1e-8)
            v = torch.bmm(W.transpose(1, 2), u)
            v = v / (v.norm(dim=1, keepdim=True) + 1e-8)

        sigma = torch.bmm(torch.bmm(u.transpose(1, 2), W), v).squeeze(-1).squeeze(-1)

        if not is_3d:
            sigma = sigma.squeeze(0)
        return sigma

    def _init_weights_constraint_retraction(self, module, name, constraint_type, radius_scale, qkv_split=False):
        """Apply retraction to satisfy the specified constraint.

        Args:
            module: The module to apply retraction to
            name: The name of the module (used to identify Q/K/V layers)
            constraint_type: One of 'spectral', 'frobenius', 'output_oblique', 'input_oblique'
            radius_scale: Scale factor c for the radius R
            qkv_split: If True, apply constraint per-head for Q/K/V layers

        Constraint targets:
            - spectral: spectral norm = R = c * sqrt(d_out / d_in)
            - frobenius: Frobenius norm = R = c * sqrt(d_out)
            - output_oblique: each row L2 norm = R = c * sqrt(d_in)
            - input_oblique: each column L2 norm = R = c * sqrt(d_out)
        """
        if not isinstance(module, nn.Linear):
            return

        with torch.no_grad():
            weight = module.weight.data
            c = radius_scale

            # === QKV Split Logic ===
            is_reshaped = False
            if qkv_split:
                if 'c_q' in name:
                    weight_view = rearrange(weight, '(h d) n -> h d n', h=self.config.n_head)
                    is_reshaped = True
                elif 'c_k' in name or 'c_v' in name:
                    weight_view = rearrange(weight, '(h d) n -> h d n', h=self.config.n_kv_head)
                    is_reshaped = True
                else:
                    weight_view = weight
            else:
                weight_view = weight

            # === Apply constraint retraction ===
            if is_reshaped:
                # 3D tensor: (n_heads, head_dim, n_embd)
                d_out, d_in = weight_view.shape[-2], weight_view.shape[-1]
            else:
                d_out, d_in = weight_view.shape
            if 'kaiyue' in constraint_type:
                return
            elif constraint_type == 'spec':
                # Retract to spectral norm = R = c * sqrt(d_out / d_in)
                R = c * math.sqrt(d_out / d_in)
                sigma = self._power_iteration_batched(weight_view, steps=20)
                if is_reshaped:
                    weight_view.mul_(R / (sigma.view(-1, 1, 1) + 1e-8))
                else:
                    weight_view.mul_(R / (sigma + 1e-8))

            elif constraint_type == 'frob':
                # Retract to Frobenius norm = R = c * sqrt(d_out)
                R = c * math.sqrt(d_out) * min(math.sqrt(d_out / d_in), 1.0)
                if is_reshaped:
                    fro_norm = weight_view.norm(p='fro', dim=(-2, -1), keepdim=True)
                else:
                    fro_norm = weight_view.norm(p='fro')
                weight_view.mul_(R / (fro_norm + 1e-8))
            
            # === Output Oblique Constraint ===
            elif constraint_type == 'oobl':
                # Each row (output neuron) has L2 norm = R = c * sqrt(d_in)
                R = c * min(math.sqrt(d_out / d_in), 1.0)
                row_norms = weight_view.norm(p=2, dim=-1, keepdim=True)
                weight_view.mul_(R / (row_norms + 1e-8))

            elif constraint_type == 'iobl':
                # Each column (input neuron) has L2 norm = R = c * sqrt(d_out)
                R = c * math.sqrt(d_out/d_in) * min(math.sqrt(d_out / d_in), 1.0)
                col_norms = weight_view.norm(p=2, dim=-2, keepdim=True)
                weight_view.mul_(R / (col_norms + 1e-8))
            else:
                raise ValueError(f"Unsupported constraint type: {constraint_type}")

            # === Copy back if reshaped ===
            if is_reshaped:
                weight.copy_(rearrange(weight_view, 'h d n -> (h d) n'))


    # TODO: bump base theta more, e.g. 100K is more common more recently
    def _precompute_rotary_embeddings(self, seq_len, head_dim, base=10000, device=None):
        # autodetect the device from model embeddings
        if device is None:
            device = self.transformer.wte.weight.device
        # stride the channels
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        # stride the time steps
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        # calculate the rotation frequencies at each (time, channel) pair
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        cos, sin = cos.bfloat16(), sin.bfloat16() # keep them in bfloat16
        cos, sin = cos[None, :, None, :], sin[None, :, None, :] # add batch and head dims for later broadcasting
        return cos, sin

    def get_device(self):
        return self.transformer.wte.weight.device

    def estimate_flops(self):
        """ Return the estimated FLOPs per token for the model. Ref: https://arxiv.org/abs/2204.02311 """
        nparams = sum(p.numel() for p in self.parameters())
        nparams_embedding = self.transformer.wte.weight.numel()
        l, h, q, t = self.config.n_layers, self.config.n_head, self.config.n_embd // self.config.n_head, self.config.block_size
        num_flops_per_token = 6 * (nparams - nparams_embedding) + 12 * l * h * q * t
        return num_flops_per_token

    def get_parameter_groups(self, unembedding_lr=0.004, embedding_lr=0.2, matrix_lr=0.02, weight_decay=0.0):
        model_dim = self.config.n_embd
        # Separate out all parameters into 3 groups (matrix, embedding, lm_head)
        names = []
        matrix_params = []
        RMSNorm_params = []
        embedding_params = []   # Embedding
        lm_head_params = []     # LM Head
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            
            if 'wte' in name:
                embedding_params.append(param)
            
            # 2. LM head parameters (if not weight tied)
            elif 'lm_head' in name:
                lm_head_params.append(param)
            
            # 3. Grab all RMSNorm parameters (and possibly Bias)
            # The criterion here is: as long as it is 1-dimensional, it is considered Norm or Bias
            elif param.ndim == 1:
                RMSNorm_params.append(param)
            
            # 4. The remaining 2D+ matrix parameters (Attention Projections, MLP weights)
            elif param.ndim >= 2:
                names.append(name)
                matrix_params.append(param)
        # for name, param in self.transformer.h.named_parameters():
        #     if param.requires_grad:
        #         if param.ndim == 1:
        #             RMSNorm_params.append(param)
        #         elif param.ndim >= 2:
        #             names.append(name)
        #             matrix_params.append(param)
        # # matrix_params = list(self.transformer.h.parameters())
        # embedding_params = list(self.transformer.wte.parameters())
        if self.config.weight_tie:
            lm_head_params = None
            assert len(list(self.parameters())) == len(matrix_params) + len(embedding_params) + len(RMSNorm_params)
        else:
            lm_head_params = list(self.lm_head.parameters())
            assert len(list(self.parameters())) == len(matrix_params) + len(embedding_params) + len(lm_head_params) + len(RMSNorm_params)
        
        return matrix_params, names, RMSNorm_params, embedding_params, lm_head_params

    def forward(self, idx, targets=None, kv_cache=None, loss_reduction='mean'):
        B, T = idx.size()

        # Grab the rotary embeddings for the current sequence length (they are of shape (1, seq_len, 1, head_dim))
        assert T <= self.cos.size(1), f"Sequence length grew beyond the rotary embeddings cache: {T} > {self.cos.size(1)}"
        assert idx.device == self.cos.device, f"Rotary embeddings and idx are on different devices: {idx.device} != {self.cos.device}"
        assert self.cos.dtype == torch.bfloat16, "Rotary embeddings must be in bfloat16"
        # if kv cache exists, we need to offset the rotary embeddings to the current position in the cache
        T0 = 0 if kv_cache is None else kv_cache.get_pos()
        cos_sin = self.cos[:, T0:T0+T], self.sin[:, T0:T0+T] # truncate cache to current sequence length

        # Forward the trunk of the Transformer
        x = self.transformer.wte(idx)
        if self.config.normalize_layer == "pre-norm":
            x = self.norm(x)
        for block in self.transformer.h:
            x = block(x, cos_sin, kv_cache)
        if self.config.normalize_layer == "pre-norm":
            x = self.norm(x)

        # Forward the lm_head (compute logits)
        softcap = 15.0 # default softcap value, can be tuned
        if targets is not None:
            # training mode: compute and return the loss
            # TODO: experiment with Liger Kernels / chunked cross-entropy etc.
            logits = self.lm_head(x)
            logits = softcap * torch.tanh(logits / softcap) # logits softcap
            logits = logits.float() # use tf32/fp32 for logits
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1, reduction=loss_reduction)
            return loss
        else:
            # inference mode: compute and return the logits
            logits = self.lm_head(x)
            logits = softcap * torch.tanh(logits / softcap) # logits softcap
            return logits

    @torch.inference_mode()
    def generate(self, tokens, max_tokens, temperature=1.0, top_k=None, seed=42):
        """
        Naive autoregressive streaming inference.
        To make it super simple, let's assume:
        - batch size is 1
        - ids and the yielded tokens are simple Python lists and ints
        """
        assert isinstance(tokens, list)
        device = self.get_device()
        rng = None
        if temperature > 0:
            rng = torch.Generator(device=device)
            rng.manual_seed(seed)
        ids = torch.tensor([tokens], dtype=torch.long, device=device) # add batch dim
        for _ in range(max_tokens):
            logits = self.forward(ids) # (B, T, vocab_size)
            logits = logits[:, -1, :] # (B, vocab_size)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            if temperature > 0:
                logits = logits / temperature
                probs = F.softmax(logits, dim=-1)
                next_ids = torch.multinomial(probs, num_samples=1, generator=rng)
            else:
                next_ids = torch.argmax(logits, dim=-1, keepdim=True)
            ids = torch.cat((ids, next_ids), dim=1)
            token = next_ids.item()
            yield token