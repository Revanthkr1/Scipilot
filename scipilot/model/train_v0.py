"""Targets, sampling, loss, evaluation and a small training loop for model v0.

Targets per case (mm):  r(t) = mean displacement of the rigid-body members (group 0)
                        d(x, t) = u(x, t) - r(t)
Both are divided by per-axis scales fitted on the TRAINING cases (stored in the model), so the
loss weighs the 250 mm rigid travel and the 30 mm local crush on comparable footing.

Query sampling (per step, per case): F frames out of the non-zero frames, and Q nodes: half
uniform over valid nodes, half in proportion to the node's largest deformation over time,
so the crush zone (a few % of nodes) is seen often without ignoring the rest.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from scipilot.model.v0 import CrashModelV0, GeometryTensors
from scipilot.validation.field_metrics import case_metrics


@dataclass
class CaseData:
    case_id: str
    U: np.ndarray                 # (T, N, 3) displacement, mm
    times: np.ndarray             # (T,) ms
    node_feat: np.ndarray         # (N, node_feat_dim)
    global_feat: np.ndarray       # (global_dim,)


def split_targets(U: np.ndarray, rigid_members) -> tuple[np.ndarray, np.ndarray]:
    r = U[:, np.asarray(rigid_members)].mean(1) if len(rigid_members) else np.zeros((U.shape[0], 3))
    return r, U - r[:, None, :]


def fit_scales(cases, rigid_members, valid) -> tuple[np.ndarray, np.ndarray]:
    ds, rs = [], []
    for c in cases:
        r, d = split_targets(c.U, rigid_members)
        ds.append(d[1:, valid].reshape(-1, 3))
        rs.append(r[1:])
    d_std = np.concatenate(ds).std(0)
    r_std = np.concatenate(rs).std(0)
    # an axis that barely moves (e.g. z) gets a floor of 1 % of the largest axis, so its
    # near-zero targets are not blown up into noise by a tiny divisor
    return np.maximum(d_std, max(1e-3, 0.01 * d_std.max())), np.maximum(r_std, max(1e-3, 0.01 * r_std.max()))


class Sampler:
    def __init__(self, cases, rigid_members, valid, t_max: float, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.rigid = np.asarray(rigid_members)
        self.valid_idx = np.where(valid)[0]
        self.t_max = t_max
        self.prep = {}
        for c in cases:
            r, d = split_targets(c.U, self.rigid)
            w = np.linalg.norm(d[:, self.valid_idx], axis=-1).max(0)
            self.prep[c.case_id] = (r, d, w / w.sum() if w.sum() > 0 else None)

    def draw(self, c: CaseData, n_query: int, n_frames: int):
        r, d, w = self.prep[c.case_id]
        nz = np.where(c.times > 0)[0]
        fr = np.sort(self.rng.choice(nz, size=min(n_frames, len(nz)), replace=False))
        n_imp = n_query // 2 if w is not None else 0
        q = np.concatenate([self.rng.choice(self.valid_idx, size=n_query - n_imp),
                            self.rng.choice(self.valid_idx, size=n_imp, p=w) if n_imp else np.zeros(0, int)])
        return q, fr, r[fr], d[fr][:, q]


def to_t(a, device, dtype=torch.float32):
    return torch.as_tensor(np.asarray(a), dtype=dtype, device=device)


def step_loss(model: CrashModelV0, G: GeometryTensors, c: CaseData, q, fr, r_true, d_true, device, w_rigid=1.0):
    t = to_t(c.times[fr] / model_t_max(model), device)
    out = model(G, to_t(c.node_feat, device), to_t(c.global_feat, device), to_t(q, device, torch.long), t)
    d_hat = out["field"]
    l_field = ((d_hat - to_t(d_true, device) / model.d_scale) ** 2).mean()
    l_rigid = ((out["rigid"][0] - to_t(r_true, device) / model.r_scale) ** 2).mean() if out["rigid"].shape[0] else 0.0
    return l_field + w_rigid * l_rigid, float(l_field.detach()), float(l_rigid.detach()) if torch.is_tensor(l_rigid) else 0.0


def model_t_max(model) -> float:
    return float(getattr(model, "t_max", 100.0))


@torch.no_grad()
def predict_case(model, G: GeometryTensors, c: CaseData, device, chunk: int = 20000) -> np.ndarray:
    """(T, N, 3) predicted displacement in mm at every valid node and every saved time (t=0 -> 0)."""
    model.eval()
    t = to_t(c.times / model_t_max(model), device)
    tokens, ctx, pooled, load, rigid = model.encode(G, to_t(c.node_feat, device), to_t(c.global_feat, device))
    r = model.rigid_motion(pooled, load, rigid, t)
    out = np.zeros(c.U.shape, np.float32)
    idx = torch.where(G.valid)[0]
    nf = to_t(c.node_feat, device)
    for k in range(0, len(idx), chunk):
        q = idx[k:k + chunk]
        u = model.to_mm({"field": model.field(G, tokens, nf, q, t), "rigid": r})
        out[:, q.cpu().numpy()] = u.float().cpu().numpy()
    return out


def evaluate(model, G, cases, valid, device) -> dict:
    per = {}
    for c in cases:
        p = predict_case(model, G, c, device)
        per[c.case_id] = case_metrics(p, c.U, valid, c.times > 0)
    v = np.array([m["mean_position_error"] for m in per.values()])
    return {"mean_position_error_mm": float(v.mean()), "per_case": per}


def train(model, G, cases, rigid_members, valid, device, *, steps=500, lr=3e-4, warmup=0.05,
          n_query=16000, n_frames=8, amp=True, log_every=50, seed=0, log=print, max_minutes=None):
    """AdamW, linear warm-up then cosine decay; fp16 autocast on CUDA."""
    model.to(device).train()
    torch.manual_seed(seed)
    sampler = Sampler(cases, rigid_members, valid, model_t_max(model), seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    n_warm = max(1, int(warmup * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / n_warm if s < n_warm else 0.5 * (1 + math.cos(math.pi * (s - n_warm) / max(1, steps - n_warm))))
    use_amp = amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    t0, hist = time.time(), []
    rng = np.random.default_rng(seed)
    for s in range(steps):
        c = cases[int(rng.integers(len(cases)))]
        q, fr, r_t, d_t = sampler.draw(c, n_query, n_frames)
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            loss, lf, lr_ = step_loss(model, G, c, q, fr, r_t, d_t, device)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        loss_v = float(loss.detach())
        hist.append((s, loss_v, lf, lr_))
        if log and (s % log_every == 0 or s == steps - 1):
            log(f"step {s:5d} loss {loss_v:.5f} (field {lf:.5f}, rigid {lr_:.5f}) lr {sched.get_last_lr()[0]:.2e} "
                f"{time.time() - t0:.0f}s")
        if max_minutes and time.time() - t0 > 60 * max_minutes:
            log(f"stopping at step {s}: time budget")
            break
    return hist
