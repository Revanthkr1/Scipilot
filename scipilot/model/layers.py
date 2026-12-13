"""Building blocks for model v0: Fourier features, physics attention, cross attention, MLP."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Fourier(nn.Module):
    """x (..., c) -> (..., c + 2*c*n_freq): raw values plus sin/cos at 2^k * pi."""

    def __init__(self, n_in: int, n_freq: int = 8):
        super().__init__()
        self.register_buffer("freq", (2.0 ** torch.arange(n_freq)) * math.pi, persistent=False)
        self.n_out = n_in * (1 + 2 * n_freq)

    def forward(self, x):
        a = x[..., None] * self.freq                                  # (..., c, f)
        return torch.cat([x, torch.sin(a).flatten(-2), torch.cos(a).flatten(-2)], -1)


def mlp(n_in: int, n_hidden: int, n_out: int, layers: int = 2) -> nn.Sequential:
    mods, d = [], n_in
    for _ in range(layers - 1):
        mods += [nn.Linear(d, n_hidden), nn.GELU()]
        d = n_hidden
    mods.append(nn.Linear(d, n_out))
    return nn.Sequential(*mods)


class PhysicsAttention(nn.Module):
    """Transolver physics attention (Wu et al., 2024).

    Each token is softly assigned to S slices (learned, per head); slice tokens are the
    weighted means of their members; attention runs among the S slice tokens; the result is
    spread back with the same weights. Cost O(P*S) instead of O(P^2), so it scales to meshes
    with hundreds of thousands of points. Input (B, P, D).
    """

    def __init__(self, d: int, heads: int = 8, slices: int = 64):
        super().__init__()
        if d % heads:
            raise ValueError("width must divide by heads")
        self.h, self.dh = heads, d // heads
        self.in_x, self.in_fx, self.out = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.to_slice = nn.Linear(self.dh, slices)
        self.temp = nn.Parameter(torch.full((1, heads, 1, 1), 0.5))
        self.q, self.k, self.v = (nn.Linear(self.dh, self.dh, bias=False) for _ in range(3))

    def forward(self, x, mask=None):
        B, P, D = x.shape
        fx = self.in_fx(x).view(B, P, self.h, self.dh).transpose(1, 2)        # B h P dh
        xm = self.in_x(x).view(B, P, self.h, self.dh).transpose(1, 2)
        w = torch.softmax(self.to_slice(xm) / self.temp.clamp(min=0.05), dim=-1)   # B h P S
        if mask is not None:
            w = w * mask[:, None, :, None]
        norm = w.sum(2, keepdim=True).transpose(-1, -2)                          # B h S 1
        z = torch.einsum("bhps,bhpd->bhsd", w, fx) / (norm + 1e-5)
        z = F.scaled_dot_product_attention(self.q(z), self.k(z), self.v(z))
        y = torch.einsum("bhps,bhsd->bhpd", w, z)
        return self.out(y.transpose(1, 2).reshape(B, P, D))


class CrossAttention(nn.Module):
    """Queries (B, P, D) attend to a context (B, C, D); optional key mask (B, C) True = keep."""

    def __init__(self, d: int, heads: int = 8):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))

    def forward(self, x, ctx, key_mask=None):
        B, P, D = x.shape
        C = ctx.shape[1]
        q = self.q(x).view(B, P, self.h, self.dh).transpose(1, 2)
        k = self.k(ctx).view(B, C, self.h, self.dh).transpose(1, 2)
        v = self.v(ctx).view(B, C, self.h, self.dh).transpose(1, 2)
        m = None if key_mask is None else key_mask[:, None, None, :]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
        return self.o(y.transpose(1, 2).reshape(B, P, D))


class TrunkBlock(nn.Module):
    def __init__(self, d: int, heads: int, slices: int, mlp_ratio: int):
        super().__init__()
        self.n1, self.n2, self.n3, self.nc = (nn.LayerNorm(d) for _ in range(4))
        self.phys = PhysicsAttention(d, heads, slices)
        self.cross = CrossAttention(d, heads)
        self.ff = mlp(d, d * mlp_ratio, d)

    def forward(self, x, ctx, mask=None, ctx_mask=None):
        x = x + self.phys(self.n1(x), mask)
        x = x + self.cross(self.n2(x), self.nc(ctx), ctx_mask)
        return x + self.ff(self.n3(x))


class LocalAttention(nn.Module):
    """Each query attends to its own k gathered keys, with a relative-position term.

    q (M, D), kv (M, k, D), rel (M, k, 3) = (query - key position) / scale.
    """

    def __init__(self, d: int, heads: int = 8):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.rel = mlp(3, 64, d)

    def forward(self, q, kv, rel):
        M, k, D = kv.shape
        kv = kv + self.rel(rel)
        qh = self.q(q).view(M, 1, self.h, self.dh).transpose(1, 2)              # M h 1 dh
        kh = self.k(kv).view(M, k, self.h, self.dh).transpose(1, 2)             # M h k dh
        vh = self.v(kv).view(M, k, self.h, self.dh).transpose(1, 2)
        y = F.scaled_dot_product_attention(qh, kh, vh)                           # M h 1 dh
        return self.o(y.reshape(M, D))
