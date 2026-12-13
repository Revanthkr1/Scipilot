"""Reference predictors that any learned model must beat.

All share fit(params, fields) on TRAINING runs only and predict(params) -> fields,
with fields shaped (R, T, N, k). Parameters are scaled by the training min/max so
that "nearest" means the same thing for a thickness in mm and an offset in mm.
"""
from __future__ import annotations

import numpy as np


class ZeroMotion:
    name = "zero_motion"

    def fit(self, params, fields):
        self.shape = fields.shape[1:]
        return self

    def predict(self, params):
        return np.zeros((len(params), *self.shape), dtype=np.float32)


class MeanField:
    """Average training field at every node and frame; ignores the parameters."""
    name = "mean_field"

    def fit(self, params, fields):
        self.mean = fields.mean(axis=0)
        return self

    def predict(self, params):
        return np.repeat(self.mean[None], len(params), axis=0)


class ParamKNN:
    """Inverse-distance-weighted average of the k nearest training runs in scaled parameter space."""

    def __init__(self, k: int = 4, eps: float = 1e-9):
        self.k, self.eps = k, eps
        self.name = f"param_knn_k{k}"

    def fit(self, params, fields):
        params = np.asarray(params, float)
        self.lo, self.hi = params.min(0), params.max(0)
        span = self.hi - self.lo
        self.span = np.where(span > 0, span, 1.0)   # constant parameters (e.g. fixed velocity) drop out
        self.train_x = (params - self.lo) / self.span
        self.fields = fields
        if self.k > len(params):
            raise ValueError(f"k={self.k} > {len(params)} training runs")
        return self

    def neighbours(self, params):
        x = (np.asarray(params, float) - self.lo) / self.span
        d = np.linalg.norm(x[:, None] - self.train_x[None], axis=-1)        # (Q, R)
        idx = np.argsort(d, axis=1)[:, : self.k]
        return idx, np.take_along_axis(d, idx, axis=1)

    def predict(self, params):
        idx, d = self.neighbours(params)
        w = 1.0 / (d + self.eps)
        w /= w.sum(axis=1, keepdims=True)
        return np.einsum("qk,qk...->q...", w, self.fields[idx]).astype(np.float32)