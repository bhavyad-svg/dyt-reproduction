"""Dynamic Tanh (DyT) and the removal-ladder variants.

DyT(x) = gamma * tanh(alpha * x) + beta        (Zhu et al., CVPR 2025, Eq. 3)

Every variant in Table 1 of the proposal is one `kind` string accepted by
`make_norm`. The model code never needs to know which one it got.
"""
import math
import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    """LayerNorm with optional bias (nanoGPT style)."""

    def __init__(self, dim, bias=True, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim)) if bias else None
        self.eps = eps

    def forward(self, x):
        return nn.functional.layer_norm(x, self.weight.shape, self.weight, self.bias, self.eps)


class DyT(nn.Module):
    """Dynamic Tanh and its ablations.

    squash : 'tanh' | 'hardtanh' | 'erf' | 'identity'
    learn_alpha : False -> alpha frozen at alpha0 (R1b)
    use_alpha   : False -> alpha removed entirely, i.e. tanh(x) (R1)
    affine      : False -> gamma and beta removed (R2)
    shift       : True  -> erf(alpha*x + s) with learnable scalar s (R3e, Derf)
    """

    def __init__(self, dim, alpha0=0.5, squash="tanh", use_alpha=True,
                 learn_alpha=True, affine=True, shift=False):
        super().__init__()
        self.squash, self.use_alpha, self.shift = squash, use_alpha, shift
        if use_alpha:
            self.alpha = nn.Parameter(torch.tensor(float(alpha0)), requires_grad=learn_alpha)
        if shift:
            self.s = nn.Parameter(torch.zeros(1))
        if affine:
            self.weight = nn.Parameter(torch.ones(dim))
            self.bias = nn.Parameter(torch.zeros(dim))
        else:
            self.weight = self.bias = None

    def forward(self, x):
        z = x * self.alpha if self.use_alpha else x
        if self.shift:
            z = z + self.s
        if self.squash == "tanh":
            y = torch.tanh(z)
        elif self.squash == "hardtanh":
            y = nn.functional.hardtanh(z)
        elif self.squash == "erf":
            y = torch.erf(z)
        elif self.squash == "identity":
            y = z
        else:
            raise ValueError(self.squash)
        if self.weight is not None:
            y = y * self.weight + self.bias
        return y


class Identity(nn.Module):
    """R7 / R4: no normalization at all."""

    def forward(self, x):
        return x


# kind -> kwargs for DyT
_DYT_KINDS = {
    "dyt":  dict(),
    "r1":   dict(use_alpha=False),
    "r1b":  dict(learn_alpha=False),
    "r2":   dict(affine=False),
    "r3":   dict(squash="hardtanh"),
    "r3e":  dict(squash="erf", shift=True),
    "r3i":  dict(squash="identity"),
}


def make_norm(kind, dim, alpha0=0.5, bias=True):
    """kind: 'ln' | 'none' | any key of _DYT_KINDS."""
    if kind == "ln":
        return LayerNorm(dim, bias=bias)
    if kind == "none":
        return Identity()
    if kind in _DYT_KINDS:
        return DyT(dim, alpha0=alpha0, **_DYT_KINDS[kind])
    raise ValueError(f"unknown norm kind {kind!r}")


ALL_KINDS = ["ln", "none"] + list(_DYT_KINDS)
