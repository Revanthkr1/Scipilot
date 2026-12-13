"""Field-prediction metrics for displacement trajectories.

Arrays are (T, N, 3) per case in mm. `node_mask` selects the nodes that count (e.g.
excluding export artifacts); `frame_mask` the frames that count (e.g. excluding t=0,
where displacement is zero by definition and would dilute every error).
"""
from __future__ import annotations

import numpy as np


def case_metrics(pred: np.ndarray, true: np.ndarray, node_mask=None, frame_mask=None) -> dict:
    if pred.shape != true.shape or pred.ndim != 3:
        raise ValueError(f"pred {pred.shape} and true {true.shape} must both be (T, N, k)")
    nm = np.ones(true.shape[1], bool) if node_mask is None else np.asarray(node_mask, bool)
    fm = np.ones(true.shape[0], bool) if frame_mask is None else np.asarray(frame_mask, bool)
    e = (pred - true)[fm][:, nm].astype(np.float64)
    t = true[fm][:, nm].astype(np.float64)
    node_err = np.linalg.norm(e, axis=-1)                         # (T', N') Euclidean position error
    norm_true = np.linalg.norm(t)
    return {
        "rmse": float(np.sqrt(np.mean(e ** 2))),                  # per component
        "mean_position_error": float(node_err.mean()),            # mean Euclidean node error
        "max_position_error": float(node_err.max()),
        "relative_l2": float(np.linalg.norm(e) / norm_true) if norm_true > 0 else float("nan"),
        "position_error_per_frame": node_err.mean(axis=1).tolist(),
    }


def aggregate(per_case: dict[str, dict]) -> dict:
    """Mean and std over cases; per-frame curves averaged frame by frame."""
    keys = ["rmse", "mean_position_error", "max_position_error", "relative_l2"]
    out = {"n_cases": len(per_case)}
    for k in keys:
        v = np.array([m[k] for m in per_case.values()])
        out[k] = {"mean": float(v.mean()), "std": float(v.std()), "max": float(v.max())}
    out["position_error_per_frame"] = np.mean(
        [m["position_error_per_frame"] for m in per_case.values()], axis=0).tolist()
    return out