"""SciPilot crash model v0: patch tokens -> physics-attention trunk -> rigid-motion + field heads.

Prediction for a node x at time t:   u(x, t) = r(t) + d(x, t)
  r(t)    rigid-body displacement (rigid-motion head; the part the MeshGraphNet never learned)
  d(x, t) deformation relative to the rigid body (field decoder; any point, any time)

One design is encoded once (trunk, time-independent); the heads are queried at any number of
points and times. Inputs are in normalised units (see `normalise`), outputs too; `to_mm`
converts back with the target scales stored in the model.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn

from scipilot.model.geometry import MeshGeometry
from scipilot.model.layers import Fourier, LocalAttention, TrunkBlock, mlp

TOKEN_TYPES = {"part": 0, "joint": 1, "rigid": 2, "load": 3, "retrieved": 4}


def scatter_mean(x, index, n):
    """Mean of rows of x grouped by index (n groups); empty groups are zero."""
    out = torch.zeros(n, x.shape[1], device=x.device, dtype=x.dtype).index_add_(0, index, x)
    cnt = torch.zeros(n, device=x.device, dtype=x.dtype).index_add_(0, index, torch.ones_like(index, dtype=x.dtype))
    return out / cnt.clamp(min=1)[:, None]


@dataclass
class ModelConfig:
    width: int = 256
    depth: int = 8
    heads: int = 8
    slices: int = 64
    mlp_ratio: int = 6
    n_freq: int = 8
    node_feat_dim: int = 1          # per-node static case features (e.g. shell thickness)
    global_dim: int = 16            # load / design vector, zero-padded
    max_parts: int = 64
    dec_layers: int = 3
    dec_hidden: int = 768
    rigid_hidden: int = 512
    n_ref_times: int = 10           # retrieved histories resampled to this many times
    n_ret_params: int = 8           # design-difference vector, zero-padded


class GeometryTensors:
    """MeshGeometry as torch tensors on a device (built once per mesh)."""

    def __init__(self, g: MeshGeometry, device):
        t = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=device)  # noqa: E731
        self.scale = g.scale
        xn = (g.coords - g.center) / g.scale
        self.coords = t(xn)
        self.node_part = t(g.node_part, torch.long)
        self.patch_of = t(g.patch_of, torch.long)
        self.centroid = t((g.patch_centroid - g.center) / g.scale)
        self.patch_part = t(g.patch_part, torch.long)
        self.knn = t(g.knn_patches, torch.long)
        self.joints = t(g.joints, torch.long)
        self.rigid = [t(m, torch.long) for m in g.rigid_groups]
        self.rigid_mass = t(g.rigid_mass)
        self.n_parts = g.n_parts
        self.valid = self.patch_of >= 0
        self.P = len(g.patch_centroid)


class CrashModelV0(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or ModelConfig()
        D = cfg.width
        self.pe3 = Fourier(3, cfg.n_freq)
        self.pe1 = Fourier(1, cfg.n_freq)
        self.part_emb = nn.Embedding(cfg.max_parts, 16)
        self.type_emb = nn.Embedding(len(TOKEN_TYPES), D)
        n_node_in = self.pe3.n_out + cfg.node_feat_dim + 16 + 3
        self.node_enc = mlp(n_node_in, D, D, layers=3)
        self.patch_out = nn.Linear(2 * D, D)
        self.patch_pos = nn.Linear(self.pe3.n_out, D)
        self.part_tok = nn.Linear(self.pe3.n_out + 16, D)
        self.joint_tok = mlp(self.pe3.n_out + 1, D, D)
        self.rigid_tok = mlp(self.pe3.n_out + 2, D, D)
        self.load_tok = mlp(cfg.global_dim, D, D)
        n_ret = cfg.n_ref_times * 3 + cfg.n_ret_params + 1
        self.ret_patch = mlp(self.pe3.n_out + n_ret, D, D)
        self.ret_rigid = mlp(n_ret, D, D)
        self.blocks = nn.ModuleList(TrunkBlock(D, cfg.heads, cfg.slices, cfg.mlp_ratio) for _ in range(cfg.depth))
        self.trunk_norm = nn.LayerNorm(D)
        # rigid-motion head: pooled design + load + rigid token + time -> displacement (3)
        self.rigid_head = mlp(4 * D + self.pe1.n_out, cfg.rigid_hidden, 3, layers=4)
        # field decoder
        self.query_enc = mlp(self.pe3.n_out + cfg.node_feat_dim + 16, D, D)
        self.local = nn.ModuleList(LocalAttention(D, cfg.heads) for _ in range(cfg.dec_layers))
        self.local_ff = nn.ModuleList(mlp(D, 2 * D, D) for _ in range(cfg.dec_layers))
        self.local_n1 = nn.ModuleList(nn.LayerNorm(D) for _ in range(cfg.dec_layers))
        self.local_n2 = nn.ModuleList(nn.LayerNorm(D) for _ in range(cfg.dec_layers))
        self.time_film = mlp(self.pe1.n_out + D, D, 2 * D)
        self.field_head = mlp(D, cfg.dec_hidden, 3, layers=3)
        self.register_buffer("d_scale", torch.ones(3))    # mm per normalised unit (deformation)
        self.register_buffer("r_scale", torch.ones(3))    # mm per normalised unit (rigid motion)

    # ------------------------------------------------------------------ encoding
    def retrieval_tokens(self, g: GeometryTensors, ret: dict):
        """ret (normalised tensors): patch_hist (k, P, n, 3), rigid (k, n, 3), delta (k, n_ret_params), dist (k,).
        -> per-patch tokens (k*P, D) and one rigid-history token per neighbour (k, D)."""
        k, P = ret["patch_hist"].shape[:2]
        side = torch.cat([ret["delta"], ret["dist"][:, None]], -1)                     # k, n_ret_params + 1
        pt = torch.cat([self.pe3(g.centroid).expand(k, -1, -1), ret["patch_hist"].flatten(2),
                        side[:, None, :].expand(-1, P, -1)], -1)
        rt = torch.cat([ret["rigid"].flatten(1), side], -1)
        return self.ret_patch(pt).reshape(k * P, -1), self.ret_rigid(rt)

    def encode(self, g: GeometryTensors, node_feat, global_feat, extra_ctx=None, ret=None):
        """One design -> (patch tokens (1, P, D), context (1, C, D), pooled (D,), load (D,), rigid (R, D), ret_vec (D,))."""
        D = self.cfg.width
        v = g.valid
        pidx = g.patch_of[v]
        rel = (g.coords[v] - g.centroid[pidx]) * 8.0                       # local offsets, ~unit size
        h = self.node_enc(torch.cat([self.pe3(g.coords[v]), node_feat[v],
                                     self.part_emb(g.node_part[v]), rel], -1))
        P = g.P
        idx = pidx[:, None].expand(-1, D)
        mean = scatter_mean(h, pidx, P)
        mx = torch.zeros(P, D, device=h.device, dtype=h.dtype).scatter_reduce_(0, idx, h, "amax", include_self=False)
        x = self.patch_out(torch.cat([mean, mx], -1)) + self.patch_pos(self.pe3(g.centroid))

        tokens = []
        # parts: mean of their patch tokens + position + identity
        pm = scatter_mean(x, g.patch_part, g.n_parts)
        pc = scatter_mean(g.centroid, g.patch_part, g.n_parts)
        part_ids = torch.arange(g.n_parts, device=x.device)
        tokens.append(pm + self.part_tok(torch.cat([self.pe3(pc), self.part_emb(part_ids)], -1))
                      + self.type_emb.weight[TOKEN_TYPES["part"]])
        if len(g.joints):
            a, b = g.coords[g.joints[:, 0]], g.coords[g.joints[:, 1]]
            length = (a - b).norm(dim=-1, keepdim=True) * 100.0
            tokens.append(self.joint_tok(torch.cat([self.pe3((a + b) / 2), length], -1))
                          + self.type_emb.weight[TOKEN_TYPES["joint"]])
        rigid = []
        for m, mass in zip(g.rigid, g.rigid_mass):
            cog = g.coords[m].mean(0)
            feat = torch.stack([torch.log1p(mass), torch.log1p(torch.tensor(float(len(m)), device=x.device))])
            rigid.append(self.rigid_tok(torch.cat([self.pe3(cog), feat], -1)))
        rigid = torch.stack(rigid) if rigid else torch.zeros(0, D, device=x.device)
        if len(rigid):
            tokens.append(rigid + self.type_emb.weight[TOKEN_TYPES["rigid"]])
        load = self.load_tok(global_feat)
        tokens.append(load[None] + self.type_emb.weight[TOKEN_TYPES["load"]])
        ret_vec = torch.zeros(D, device=x.device, dtype=x.dtype)
        if ret is not None:
            rp, rr = self.retrieval_tokens(g, ret)
            tokens.append(torch.cat([rp, rr], 0) + self.type_emb.weight[TOKEN_TYPES["retrieved"]])
            ret_vec = rr.mean(0)
        if extra_ctx is not None:
            tokens.append(extra_ctx + self.type_emb.weight[TOKEN_TYPES["retrieved"]])
        ctx = torch.cat(tokens, 0)[None]

        x = x[None]
        for blk in self.blocks:
            x = blk(x, ctx)
        x = self.trunk_norm(x)
        return x, ctx, x[0].mean(0), load, rigid, ret_vec

    # ------------------------------------------------------------------ heads
    def rigid_motion(self, pooled, load, rigid, t, v0=None, ret_vec=None):
        """(R, F, 3) normalised rigid displacement of each rigid group at times t (F,) in [0, 1].

        With v0:    r(t) = v0 * t + t^2 * head(t): free flight at the known initial velocity plus a learned
        correction for how the crash slows the body. Exact at t = 0 (zero) and correct in slope.
        v0: (3,) initial velocity in normalised units per unit of t (mm/ms * t_max / r_scale).
        Without v0: r(t) = t * head(t).
        Kaggle 13 Dec: without the free-flight term the rigid error was 2-3 mm and largest at 10 ms.
        """
        if len(rigid) == 0:
            return torch.zeros(0, len(t), 3, device=t.device)
        F_ = len(t)
        pt = self.pe1(t[:, None])                                             # F, n
        if ret_vec is None:
            ret_vec = torch.zeros_like(pooled)
        z = torch.cat([pooled.expand(F_, -1), load.expand(F_, -1), ret_vec.expand(F_, -1)], -1)
        out = torch.stack([self.rigid_head(torch.cat([z, r.expand(F_, -1), pt], -1)) for r in rigid])
        if v0 is None:                                   # velocity unknown: learned motion, zero at t = 0
            return out * t[None, :, None]
        return v0[None, None, :] * t[None, :, None] + out * (t ** 2)[None, :, None]

    def field(self, g: GeometryTensors, tokens, node_feat, q_idx, t):
        """(F, Q, 3) normalised deformation relative to the rigid body at nodes q_idx and times t."""
        xq = g.coords[q_idx]
        q = self.query_enc(torch.cat([self.pe3(xq), node_feat[q_idx], self.part_emb(g.node_part[q_idx].clamp(min=0))], -1))
        nb = g.knn[q_idx]                                                     # Q, k
        kv = tokens[0][nb]                                                    # Q, k, D
        rel = (xq[:, None, :] - g.centroid[nb]) * 8.0
        for la, ff, n1, n2 in zip(self.local, self.local_ff, self.local_n1, self.local_n2):
            q = q + la(n1(q), kv, rel)
            q = q + ff(n2(q))
        s, b = self.time_film(torch.cat([self.pe1(t[:, None]), tokens[0].mean(0).expand(len(t), -1)], -1)).chunk(2, -1)
        h = q[None] * (1 + s[:, None]) + b[:, None]                           # F, Q, D
        return self.field_head(h) * t[:, None, None]                          # exactly zero at t = 0

    def forward(self, g: GeometryTensors, node_feat, global_feat, q_idx, t, extra_ctx=None, v0=None, ret=None):
        tokens, ctx, pooled, load, rigid, ret_vec = self.encode(g, node_feat, global_feat, extra_ctx, ret)
        return {"rigid": self.rigid_motion(pooled, load, rigid, t, v0, ret_vec),
                "field": self.field(g, tokens, node_feat, q_idx, t)}

    def retrieval_tensors(self, r, device) -> dict:
        """scipilot.model.retrieval.Retrieved (mm) -> normalised tensors for encode()."""
        delta = np.zeros((len(r.ids), self.cfg.n_ret_params), np.float32)
        delta[:, :r.delta.shape[1]] = r.delta
        f = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=device)  # noqa: E731
        return {"patch_hist": f(r.patch_hist) / self.d_scale, "rigid": f(r.rigid) / self.r_scale,
                "delta": f(delta), "dist": f(r.distances)}

    def v0_normalised(self, v0_mm_per_ms, t_max: float):
        """Initial velocity (mm/ms) -> normalised rigid displacement per unit of normalised time."""
        return torch.as_tensor(v0_mm_per_ms, dtype=torch.float32, device=self.r_scale.device) * t_max / self.r_scale

    def to_mm(self, out: dict, q_nodes_in_rigid=None) -> torch.Tensor:
        """(F, Q, 3) displacement in mm = rigid motion of group 0 + deformation."""
        d = out["field"] * self.d_scale
        if out["rigid"].shape[0]:
            d = d + (out["rigid"][0] * self.r_scale)[:, None, :]
        return d

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def config_dict(self) -> dict:
        return asdict(self.cfg)
