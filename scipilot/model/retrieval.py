"""Retrieval for model v0: the nearest training runs become extra context.

Real-life picture: an engineer asked about a new bumper first pulls the two most similar
designs from the archive and looks at how they crashed, then reasons about the differences.
kNN does only the first half; model v0 does both.

* neighbours: nearest TRAINING runs in design-parameter space, each parameter divided by its
  spread over the training runs (parameters that never vary are ignored). A run never
  retrieves itself; val/test runs retrieve only from training runs.
* summary of a neighbour: its deformation relative to the rigid body, averaged per patch and
  resampled to n_times fixed times, and its rigid-body motion at the same times (mm).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scipilot.model.geometry import MeshGeometry


class Retriever:
    def __init__(self, train_params: dict, names: list[str]):
        self.ids = sorted(train_params)
        self.names = names
        X = np.array([[train_params[i][n] for n in names] for i in self.ids], float)
        std = X.std(0)
        self.active = std > 1e-12
        self.scale = np.where(self.active, std, 1.0)
        self.X = X / self.scale

    def vector(self, params: dict) -> np.ndarray:
        return np.array([params[n] for n in self.names], float) / self.scale

    def neighbours(self, params: dict, k: int = 2, exclude: str | None = None) -> list[tuple[str, float]]:
        d = np.linalg.norm((self.X - self.vector(params))[:, self.active], axis=1)
        order = [i for i in np.argsort(d, kind="stable") if self.ids[i] != exclude]
        return [(self.ids[i], float(d[i])) for i in order[:k]]


def resample(times: np.ndarray, values: np.ndarray, t_max: float, n_times: int) -> np.ndarray:
    """values (T, ...) at `times` -> (n_times, ...) at t_max * (1..n_times) / n_times."""
    grid = t_max * np.arange(1, n_times + 1) / n_times
    flat = values.reshape(len(times), -1)
    out = np.stack([np.interp(grid, times, flat[:, j]) for j in range(flat.shape[1])], 1)
    return out.reshape((n_times,) + values.shape[1:])


@dataclass
class Summary:
    patch_hist: np.ndarray     # (P, n_times, 3) mean deformation per patch, mm
    rigid: np.ndarray          # (n_times, 3) rigid-body displacement, mm


def summarise(U: np.ndarray, times: np.ndarray, geo: MeshGeometry, t_max: float, n_times: int = 10) -> Summary:
    from scipilot.model.train_v0 import split_targets

    rig = geo.rigid_groups[0] if geo.rigid_groups else np.zeros(0, int)
    r, d = split_targets(U, rig)
    ok = geo.patch_of >= 0
    P = len(geo.patch_centroid)
    sums = np.zeros((len(times), P, 3))
    for a in range(3):
        sums[:, :, a] = np.stack([np.bincount(geo.patch_of[ok], weights=d[t, ok, a], minlength=P)
                                  for t in range(len(times))])
    counts = np.bincount(geo.patch_of[ok], minlength=P).clip(min=1)
    mean = sums / counts[None, :, None]                                    # (T, P, 3)
    return Summary(patch_hist=resample(times, mean, t_max, n_times).transpose(1, 0, 2),
                   rigid=resample(times, r, t_max, n_times))


@dataclass
class Retrieved:
    """What one case sees: k neighbour summaries and their design differences."""
    ids: list
    distances: np.ndarray      # (k,)
    patch_hist: np.ndarray     # (k, P, n_times, 3) mm
    rigid: np.ndarray          # (k, n_times, 3) mm
    delta: np.ndarray          # (k, n_params) neighbour minus case, in scaled units


def retrieve_for(case_id: str, params: dict, retriever: Retriever, summaries: dict, k: int = 2) -> Retrieved:
    nb = retriever.neighbours(params, k, exclude=case_id)
    v = retriever.vector(params)
    return Retrieved(ids=[i for i, _ in nb], distances=np.array([d for _, d in nb]),
                     patch_hist=np.stack([summaries[i].patch_hist for i, _ in nb]),
                     rigid=np.stack([summaries[i].rigid for i, _ in nb]),
                     delta=np.stack([retriever.X[retriever.ids.index(i)] - v for i, _ in nb]))
