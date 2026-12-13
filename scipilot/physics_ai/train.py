"""Restartable training loop for shared-mesh graph models.

Designed for Kaggle: the session can die at any time, so every epoch writes a full
checkpoint (model, optimiser, LR schedule, AMP scaler, RNG states, best score) and
`fit` resumes from it automatically. A wall-clock budget stops training cleanly
before the session limit. Mixed precision is fp16 + GradScaler, because T4 GPUs
(compute capability 7.5) have no bf16; loss scaling keeps small fp16 gradients from
underflowing to zero.
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from scipilot.physics_ai.data import SharedMeshFrames
from scipilot.physics_ai.meshgraphnet import MODELS, count_parameters
from scipilot.validation.field_metrics import aggregate, case_metrics


@dataclass
class TrainConfig:
    model: str = "scipilot_mgn"
    hidden: int = 128
    steps: int = 15
    layers: int = 2
    aggregation: str = "sum"
    epochs: int = 100
    batch_size: int = 2
    lr: float = 1e-4
    lr_min: float = 1e-6
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    loss: str = "standardised"      # "standardised": equal weight per axis; "mm": weights std_a^2 (matches the mm metric)
    amp: bool = True
    seed: int = 0
    eval_every: int = 5
    max_minutes: float = 600.0
    notes: dict = field(default_factory=dict)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(cfg: TrainConfig, data: SharedMeshFrames) -> torch.nn.Module:
    return MODELS[cfg.model](data.n_node_in, data.n_edge_in, 3, hidden=cfg.hidden, steps=cfg.steps,
                             layers=cfg.layers, aggregation=cfg.aggregation)


RUN_CONTROL = {"max_minutes", "eval_every", "notes"}   # may change between resumed sessions


def _model_config(cfg: dict) -> dict:
    return {k: v for k, v in cfg.items() if k not in RUN_CONTROL}


def masked_mse(pred, target, mask, axis_weight=None):
    err = (pred.float() - target) ** 2
    err = err.mean(dim=-1) if axis_weight is None else (err * axis_weight).sum(dim=-1) / axis_weight.sum()
    return (err * mask).sum() / mask.sum().clamp(min=1)


def axis_weights(cfg: TrainConfig, data: SharedMeshFrames, device):
    """None for the standardised loss; for "mm", std_a^2 so the loss is proportional to squared error in mm."""
    if cfg.loss == "standardised":
        return None
    if cfg.loss == "mm":
        return torch.tensor(np.asarray(data.target_norm.std, float) ** 2, dtype=torch.float32, device=device)
    raise ValueError(f"unknown loss {cfg.loss!r}")


@torch.no_grad()
def predict_runs(model, data: SharedMeshFrames, run_ids, device, amp=True, batch_size=4) -> dict:
    """{run_id: (T, N, 3) mm}; frame t=0 is set to exactly zero (initial condition)."""
    model.eval()
    out = {}
    for r in run_ids:
        pairs = data.samples([r])
        preds = []
        for k in range(0, len(pairs), batch_size):
            chunk = pairs[k:k + batch_size]
            x, e, ei, _, _ = data.batch(chunk, device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp and device.type == "cuda"):
                z = model(x, e, ei)
            preds.append(z.float().cpu().numpy().reshape(len(chunk), data.Nv, 3))
        full = np.zeros((len(data.times), data.N, 3), np.float32)
        full[data.frames] = data.to_mm(np.concatenate(preds))
        out[r] = full
    return out


def evaluate(model, data: SharedMeshFrames, run_ids, device, node_mask, amp=True) -> dict:
    preds = predict_runs(model, data, run_ids, device, amp)
    frame_mask = data.times > 0
    per = {r: case_metrics(p, data.U[data.row[r]], node_mask, frame_mask) for r, p in preds.items()}
    return aggregate(per)


def fit(cfg: TrainConfig, data: SharedMeshFrames, train_ids, val_ids, out_dir, node_mask,
        device=None, log=print) -> dict:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path, best_path, log_path = out_dir / "last.pt", out_dir / "best.pt", out_dir / "log.jsonl"
    use_amp = cfg.amp and device.type == "cuda"

    set_seed(cfg.seed)
    model = build_model(cfg, data).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.lr_min)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    start_epoch, best = 0, float("inf")

    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        if _model_config(ck["config"]) != _model_config(asdict(cfg)):
            raise ValueError(f"{ckpt_path} was written with a different config; use a new out_dir")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        random.setstate(ck["rng"]["python"]); np.random.set_state(ck["rng"]["numpy"])
        torch.set_rng_state(ck["rng"]["torch"])
        start_epoch, best = ck["epoch"] + 1, ck["best"]
        log(f"resumed from epoch {ck['epoch']} (best val {best:.3f} mm)")
    else:
        (out_dir / "config.json").write_text(json.dumps(
            {"config": asdict(cfg), "n_parameters": count_parameters(model),
             "normalisation": data.norm_state(), "train_ids": list(train_ids), "val_ids": list(val_ids)},
            indent=1))
        log(f"new run: {cfg.model}, {count_parameters(model):,} parameters")

    weight = axis_weights(cfg, data, device)
    samples = data.samples(train_ids)
    t_start = time.time()
    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        rng = np.random.default_rng(cfg.seed + epoch)       # reproducible order, independent of resume
        order = rng.permutation(len(samples))
        losses = []
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t_epoch = time.time()
        for k in range(0, len(order), cfg.batch_size):
            x, e, ei, y, mask = data.batch([samples[i] for i in order[k:k + cfg.batch_size]], device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                pred = model(x, e, ei)
            loss = masked_mse(pred, y, mask, weight)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        sched.step()

        rec = {"epoch": epoch, "train_loss": float(np.mean(losses)), "lr": opt.param_groups[0]["lr"],
               "epoch_s": round(time.time() - t_epoch, 1),
               "gpu_peak_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 2) if device.type == "cuda" else 0}
        if (epoch + 1) % cfg.eval_every == 0 or epoch + 1 == cfg.epochs:
            val = evaluate(model, data, val_ids, device, node_mask, use_amp)
            rec["val_mean_position_error"] = val["mean_position_error"]["mean"]
            if rec["val_mean_position_error"] < best:
                best = rec["val_mean_position_error"]
                torch.save({"model": model.state_dict(), "epoch": epoch, "val": val,
                            "config": asdict(cfg)}, best_path)
                rec["new_best"] = True
        with log_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        log(json.dumps(rec))

        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best": best, "config": asdict(cfg),
                    "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                            "torch": torch.get_rng_state()}}, ckpt_path)
        if (time.time() - t_start) / 60 > cfg.max_minutes:
            log(f"time budget of {cfg.max_minutes} min reached after epoch {epoch}; re-run to resume")
            break
    return {"best_val_mean_position_error": best, "out_dir": str(out_dir)}