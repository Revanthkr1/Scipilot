"""Ensemble uncertainty: calibration on validation, coverage and worst-run flagging on test.

Definitions (Gate 2, execution plan):
  spread s(x, t)   = per-node, per-time standard deviation of the members' predictions,
                     taken as the vector norm over x, y, z (mm). Members use ddof = 1.
  error  e(x, t)   = |ensemble mean - truth| (mm, vector norm).
  calibration c    = 90th percentile of e / s over validation nodes and frames (t > 0).
                     Three members underestimate spread; c corrects the scale, fitted on val only.
  coverage         = share of test node-frames with e <= c * s.          Target 0.80-0.95.
  worst-run flags  = of the 10 % test runs with the largest mean error, the share that are
                     among the 20 % of runs with the largest mean spread.  Target >= 0.60.
"""
from __future__ import annotations

import math

import numpy as np


def member_stats(preds: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """[(T, N, 3)] -> mean (T, N, 3), spread (T, N) = norm over axes of the per-axis std (ddof=1)."""
    P = np.stack(preds)
    if len(P) < 2:
        raise ValueError("an ensemble needs at least 2 members")
    return P.mean(0), np.linalg.norm(P.std(0, ddof=1), axis=-1)


def ratios(mean: np.ndarray, spread: np.ndarray, truth: np.ndarray, node_mask, frame_mask) -> np.ndarray:
    e = np.linalg.norm(mean - truth, axis=-1)[np.asarray(frame_mask)][:, np.asarray(node_mask)]
    s = spread[np.asarray(frame_mask)][:, np.asarray(node_mask)]
    return (e / np.maximum(s, 1e-9)).ravel()


def calibrate(val_ratios: list[np.ndarray], level: float = 0.90) -> float:
    return float(np.quantile(np.concatenate(val_ratios), level))


def coverage(test_ratios: list[np.ndarray], c: float) -> float:
    r = np.concatenate(test_ratios)
    return float((r <= c).mean())


def worst_run_flags(run_error: dict, run_spread: dict, worst: float = 0.10, top: float = 0.20) -> dict:
    ids = sorted(run_error)
    n_w, n_t = max(1, math.ceil(worst * len(ids))), max(1, math.ceil(top * len(ids)))
    w = sorted(ids, key=lambda r: -run_error[r])[:n_w]
    t = set(sorted(ids, key=lambda r: -run_spread[r])[:n_t])
    return {"value": sum(r in t for r in w) / n_w, "worst_runs": w, "top_spread_runs": sorted(t),
            "n_runs": len(ids)}
