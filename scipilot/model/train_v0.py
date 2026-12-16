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
from pathlib import Path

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
    v0: np.ndarray | None = None  # (3,) initial rigid-body velocity, mm/ms (None = unknown)
    ret: object | None = None     # scipilot.model.retrieval.Retrieved, or None (no retrieval)


def split_targets(U: np.ndarray, rigid_members) -> tuple[np.ndarray, np.ndarray]:
    r = U[:, np.asarray(rigid_members)].mean(1) if len(rigid_members) else np.zeros((U.shape[0], 3))
    return r, U - r[:, None, :]


def fit_scales(cases, rigid_members, valid, mode: str = "isotropic") -> tuple[np.ndarray, np.ndarray]:
    """Target scales (mm per normalised unit).

    isotropic (default): ONE scale for all axes and both heads = RMS of the deformation
      components. The loss is then proportional to squared error in mm, the same quantity the
      pass marks measure, and a rigid-motion error (which shifts every node) costs what it costs
      in mm. Found on Kaggle 13 Dec: per-axis scales (x 66, y 14, z 2 mm) made a 0.1 mm z error
      weigh as much as a 3 mm x error, and the 1-run fit stalled at 1.68 mm.
    per_axis: separate std per axis and head (the week-4 first attempt; kept for comparison).
    """
    ds, rs = [], []
    for c in cases:
        r, d = split_targets(c.U, rigid_members)
        ds.append(d[1:, valid].reshape(-1, 3))
        rs.append(r[1:])
    d_all, r_all = np.concatenate(ds), np.concatenate(rs)
    if mode == "isotropic":
        s = max(float(np.sqrt((d_all ** 2).mean())), 1e-3)
        return np.full(3, s), np.full(3, s)
    if mode != "per_axis":
        raise ValueError(f"unknown scale mode {mode!r}")
    d_std, r_std = d_all.std(0), r_all.std(0)
    # an axis that barely moves gets a floor of 1 % of the largest axis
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
    v0 = None if c.v0 is None else model.v0_normalised(c.v0, model_t_max(model))
    ret = None if c.ret is None else model.retrieval_tensors(c.ret, device)
    out = model(G, to_t(c.node_feat, device), to_t(c.global_feat, device), to_t(q, device, torch.long), t, v0=v0, ret=ret)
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
    ret = None if c.ret is None else model.retrieval_tensors(c.ret, device)
    tokens, ctx, pooled, load, rigid, ret_vec = model.encode(G, to_t(c.node_feat, device), to_t(c.global_feat, device),
                                                             ret=ret)
    v0 = None if c.v0 is None else model.v0_normalised(c.v0, model_t_max(model))
    r = model.rigid_motion(pooled, load, rigid, t, v0, ret_vec)
    out = np.zeros(c.U.shape, np.float32)
    idx = torch.where(G.valid)[0]
    nf = to_t(c.node_feat, device)
    for k in range(0, len(idx), chunk):
        q = idx[k:k + chunk]
        u = model.to_mm({"field": model.field(G, tokens, nf, q, t), "rigid": r})
        out[:, q.cpu().numpy()] = u.float().cpu().numpy()
    return out


def evaluate(model, G, cases, valid, device, rigid_members=None) -> dict:
    """Mean node position error (mm) per case, plus where it comes from."""
    per, br = {}, {}
    for c in cases:
        p = predict_case(model, G, c, device)
        per[c.case_id] = case_metrics(p, c.U, valid, c.times > 0)
        fm = c.times > 0
        e = (p - c.U)[fm][:, valid]                                           # T', n, 3
        b = {"per_axis_mean_abs_mm": np.abs(e).mean((0, 1)).round(4).tolist()}
        if rigid_members is not None and len(rigid_members):
            r_t, d_t = split_targets(c.U, rigid_members)
            r_p, _ = split_targets(p, rigid_members)
            re = np.linalg.norm(r_p - r_t, axis=-1)
            b["rigid_mean_error_mm"] = float(re[fm].mean())
            b["rigid_per_frame_mm"] = re[fm].round(3).tolist()
            mag = np.linalg.norm(d_t[:, valid], axis=-1).max(0)              # node's largest deformation
            top = mag >= np.quantile(mag, 0.95)
            en = np.linalg.norm(e, axis=-1)
            b["crush_zone_top5pct_mm"] = float(en[:, top].mean())
            b["rest_mm"] = float(en[:, ~top].mean())
        b["per_frame_mm"] = np.linalg.norm(e, axis=-1).mean(1).round(3).tolist()
        br[c.case_id] = b
    v = np.array([m["mean_position_error"] for m in per.values()])
    return {"mean_position_error_mm": float(v.mean()), "per_case": per, "breakdown": br}


def train(model, G, cases, rigid_members, valid, device, *, steps=500, lr=3e-4, warmup=0.05,
          n_query=16000, n_frames=8, amp=True, log_every=50, seed=0, log=print, max_minutes=None,
          batch_cases=1, w_rigid=1.0, ckpt=None, ckpt_every=250, callback=None, callback_every=1000):
    """AdamW, linear warm-up then cosine decay; fp16 autocast on CUDA.

    w_rigid: weight of the rigid-motion loss relative to the field loss.
    batch_cases: distinct runs per optimiser step (gradients accumulated). With one run per
    step, 8 runs pulled the model back and forth (loss 0.05 <-> 0.69 on Kaggle, 13 Dec).
    ckpt: path of a resumable checkpoint (model, optimiser, scheduler, scaler, step, RNG states).
      If it exists, training continues from it; it is rewritten every ckpt_every steps.
    callback(step, model): called every callback_every steps and at the end (e.g. validation).
    max_minutes: stop cleanly (checkpoint written) when the time budget is used up.
    """
    import warnings
    warnings.filterwarnings("ignore", message="Detected call of `lr_scheduler.step()` before")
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
    start = 0
    if ckpt is not None and Path(ckpt).exists():
        st = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        rng.bit_generator.state, sampler.rng.bit_generator.state = st["rng"], st["sampler_rng"]
        torch.set_rng_state(st["torch_rng"].cpu())       # map_location moved it to the GPU; RNG state must be a CPU ByteTensor
        start, hist = st["step"] + 1, st["hist"]
        if log:
            log(f"resumed from {ckpt} at step {start}")

    def save(step):
        if ckpt is None:
            return
        tmp = Path(str(ckpt) + ".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "step": step, "hist": hist, "rng": rng.bit_generator.state,
                    "sampler_rng": sampler.rng.bit_generator.state, "torch_rng": torch.get_rng_state()}, tmp)
        tmp.replace(ckpt)                                    # atomic: a cut-off never leaves a broken file

    s = start - 1
    for s in range(start, steps):
        opt.zero_grad(set_to_none=True)
        picks = rng.choice(len(cases), size=min(batch_cases, len(cases)), replace=False)
        loss_v, lf, lr_ = 0.0, 0.0, 0.0
        for i in picks:                                      # gradient accumulation over distinct runs
            q, fr, r_t, d_t = sampler.draw(cases[int(i)], n_query, n_frames)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                loss, a_, b_ = step_loss(model, G, cases[int(i)], q, fr, r_t, d_t, device, w_rigid)
            scaler.scale(loss / len(picks)).backward()
            loss_v, lf, lr_ = loss_v + float(loss.detach()) / len(picks), lf + a_ / len(picks), lr_ + b_ / len(picks)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        hist.append((s, loss_v, lf, lr_))
        if log and (s % log_every == 0 or s == steps - 1):
            log(f"step {s:5d} loss {loss_v:.5f} (field {lf:.5f}, rigid {lr_:.5f}) lr {sched.get_last_lr()[0]:.2e} "
                f"{time.time() - t0:.0f}s")
        if ckpt is not None and (s + 1) % ckpt_every == 0:
            save(s)
        if callback is not None and (s + 1) % callback_every == 0 and s != steps - 1:
            callback(s, model)
            model.train()
        if max_minutes and time.time() - t0 > 60 * max_minutes:
            if log:
                log(f"stopping at step {s}: time budget used; rerun the same command to resume")
            save(s)
            return hist
    save(s)
    if callback is not None:
        callback(s, model)
    return hist
