import torch
from torch import nn

from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from collections import OrderedDict

# helpers

def pair(t):
    return t if isinstance(t, tuple) else (t, t)

# classes

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout = 0.):
        super().__init__()
        self.net = nn.Sequential(OrderedDict([
            ('LayerNorm', nn.LayerNorm(dim)),
            ('mlp1', nn.Linear(dim, hidden_dim)),
            ('gelu', nn.GELU()),
            ('dropout', nn.Dropout(dropout)),
            ('mlp2', nn.Linear(hidden_dim, dim)),
            ('dropout', nn.Dropout(dropout))
        ]))

    def forward(self, x):
        return self.net(x)

class Attention(nn.Module):
    def __init__(self, dim, heads = 8, dim_head = 64, dropout = 0.):
        super().__init__()
        inner_dim = dim_head *  heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.LayerNorm = nn.LayerNorm(dim)

        self.attend = nn.Softmax(dim = -1)
        self.dropout = nn.Dropout(dropout)

        # self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        x = self.LayerNorm(x)

        # qkv = self.to_qkv(x).chunk(3, dim = -1)
        # q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = self.heads), qkv)
        q = self.to_q(x)
        k = self.to_k(x)
        v = self.to_v(x)

        q = rearrange(q, 'b n (h d) -> b h n d', h=self.heads)
        k = rearrange(k, 'b n (h d) -> b h n d', h=self.heads)
        v = rearrange(v, 'b n (h d) -> b h n d', h=self.heads)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.attend(dots)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)

class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout = 0.):
        super().__init__()
        self.LayerNorm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleDict({
                'attn': Attention(dim, heads = heads, dim_head = dim_head, dropout = dropout),
                'ff': FeedForward(dim, mlp_dim, dropout = dropout)
            }))

    def forward(self, x):
        for layer in self.layers:
            attn = layer['attn']
            ff = layer['ff']
            x = attn(x) + x
            x = ff(x) + x

        return self.LayerNorm(x)

class ViT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        dim = cfg.model.dim
        image_height, image_width = pair(cfg.model.image_size)
        patch_height, patch_width = pair(cfg.model.patch_size)

        assert image_height % patch_height == 0 and image_width % patch_width == 0, 'Image dimensions must be divisible by the patch size.'

        num_patches = (image_height // patch_height) * (image_width // patch_width)
        patch_dim = cfg.model.channels * patch_height * patch_width
        
        assert cfg.model.pool in {'cls', 'mean'}, 'pool type must be either cls (cls token) or mean (mean pooling)'

        self.to_patch_embedding = nn.Sequential(OrderedDict([
            ('Rearrange', Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1 = patch_height, p2 = patch_width)),
            ('LayerNorm', nn.LayerNorm(patch_dim)),
            ('input_layer', nn.Linear(patch_dim, dim)),
            ('LayerNorm', nn.LayerNorm(dim)),
        ]))

        self.pos_embedding = nn.Parameter(torch.randn(num_patches + 1, dim))
        self.cls_token = nn.Parameter(torch.randn(1, dim))
        self.dropout = nn.Dropout(cfg.model.emb_dropout)

        self.transformer = Transformer(dim, cfg.model.depth, cfg.model.heads, cfg.model.dim_head, cfg.model.mlp_dim, cfg.model.dropout)

        self.pool = cfg.model.pool
        self.to_latent = nn.Identity()

        self.output_layer = nn.Linear(dim, cfg.model.num_classes)

    def forward(self, img):
        x = self.to_patch_embedding(img)
        b, n, _ = x.shape

        cls_tokens = repeat(self.cls_token, '1 d -> b 1 d', b = b)
        x = torch.cat((cls_tokens, x), dim=1)
        x += repeat(self. pos_embedding, 'n d -> b n d', b = b)
        x = self.dropout(x)

        x = self.transformer(x)

        x = x.mean(dim = 1) if self.pool == 'mean' else x[:, 0]

        x = self.to_latent(x)
        return self.output_layer(x)