"""Tiny pre-norm ViT (patch 4, ~4.8M params) with a swappable normalization.

dim 256, depth 6, 8 heads, MLP ratio 4 on 32x32 images -> 64 patches + CLS.
`norm` is any kind accepted by dyt.make_norm; final_norm / place work as in gpt.py.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from dyt import make_norm


@dataclass
class ViTConfig:
    img_size: int = 32
    patch: int = 4
    n_classes: int = 10
    dim: int = 256
    depth: int = 6
    heads: int = 8
    mlp_ratio: int = 4
    dropout: float = 0.0
    norm: str = "ln"
    alpha0: float = 0.5
    final_norm: bool = True
    place: str = "both"


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.qkv = nn.Linear(c.dim, 3 * c.dim)
        self.proj = nn.Linear(c.dim, c.dim)
        self.heads = c.heads
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.drop(self.proj(y.transpose(1, 2).reshape(B, T, C)))


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.fc1 = nn.Linear(c.dim, c.mlp_ratio * c.dim)
        self.fc2 = nn.Linear(c.mlp_ratio * c.dim, c.dim)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x):
        return self.drop(self.fc2(F.gelu(self.fc1(x))))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        ka = c.norm if c.place in ("both", "attn") else "ln"
        km = c.norm if c.place in ("both", "mlp") else "ln"
        self.ln_1 = make_norm(ka, c.dim, c.alpha0)
        self.attn = Attention(c)
        self.ln_2 = make_norm(km, c.dim, c.alpha0)
        self.mlp = MLP(c)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class ViT(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        n_patches = (c.img_size // c.patch) ** 2
        self.patch_embed = nn.Conv2d(3, c.dim, c.patch, c.patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, c.dim))
        self.pos = nn.Parameter(torch.zeros(1, n_patches + 1, c.dim))
        self.drop = nn.Dropout(c.dropout)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.depth)])
        self.ln_f = make_norm(c.norm if c.final_norm else "none", c.dim, c.alpha0)
        self.head = nn.Linear(c.dim, c.n_classes)
        self.apply(self._init)
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, img):
        x = self.patch_embed(img).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(x.size(0), -1, -1), x], dim=1) + self.pos
        x = self.drop(x)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln_f(x)[:, 0])
