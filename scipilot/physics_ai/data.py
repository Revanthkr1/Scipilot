"""Inputs, normalisation and batching for runs that share one mesh graph.

A sample is (run, frame). Node inputs = static geometry/topology columns + per-run
columns + time; the target is the displacement at that frame. Every statistic used
for scaling is fitted on TRAINING runs only and stored, so evaluation never sees
information from validation or test runs.
"""
from __future__ import annotations

import numpy as np
import torch

from scipilot.preprocessing.graph import EDGE_TYPES, directed, edge_features

PART_TYPES = ["crash_box_upper", "crash_box_lower", "BumperBeam_upper", "BumperBeam_mid",
              "BumperBeam_lower", "BumperBeam_front", "BumperBeam_rear"]
# /RWALL/CYL/1 of the generator deck: rigid cylinder, axis along z through (-170, YM),
# diameter 254 mm; the generator sets YM = pole_offset_y.
POLE_X, POLE_RADIUS = -170.0, 127.0


class Standardizer:
    """Per-column (x - mean) / std. Columns with ~zero spread get std = 1 and are reported."""

    def __init__(self, mean, std, constant):
        self.mean, self.std, self.constant = np.asarray(mean), np.asarray(std), list(constant)

    @classmethod
    def fit(cls, x: np.ndarray, axes) -> "Standardizer":
        mean = x.mean(axis=axes, dtype=np.float64)
        std = x.std(axis=axes, dtype=np.float64)
        constant = np.where(std < 1e-9)[0].tolist()
        return cls(mean, np.where(std < 1e-9, 1.0, std), constant)

    def transform(self, x):
        return ((x - self.mean) / self.std).astype(np.float32)

    def inverse(self, z):
        return z * self.std + self.mean

    def to_dict(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist(), "constant": self.constant}

    @classmethod
    def from_dict(cls, d):
        return cls(d["mean"], d["std"], d["constant"])


def node_part_multi_hot(n_nodes: int, cell_offsets, cell_connectivity, cell_part,
                        part_titles: dict[int, str]) -> np.ndarray:
    """(n_nodes, len(PART_TYPES)); a node shared by two part types gets two ones."""
    out = np.zeros((n_nodes, len(PART_TYPES)), dtype=np.float32)
    col = {t: k for k, t in enumerate(PART_TYPES)}
    for c, p in enumerate(cell_part):
        if p < 0:
            continue                                    # artifact cells carry no part
        out[cell_connectivity[cell_offsets[c]:cell_offsets[c + 1]], col[part_titles[int(p)]]] = 1.0
    return out


def pole_features(coords: np.ndarray, pole_y: float) -> np.ndarray:
    """(N, 2): lateral offset to the pole axis and distance to the pole surface (mm), at t=0."""
    dy = coords[:, 1] - pole_y
    surface = np.hypot(coords[:, 0] - POLE_X, dy) - POLE_RADIUS
    return np.stack([dy, surface], axis=1)


def static_edge_inputs(coords: np.ndarray, edges: np.ndarray, edge_type: np.ndarray) -> tuple:
    """Directed edges (both ways) with [rel_x, rel_y, rel_z, length, one-hot type]."""
    d = directed(edges)
    t = np.concatenate([edge_type, edge_type])
    geo = edge_features(coords, d)
    onehot = np.eye(len(EDGE_TYPES), dtype=np.float32)[t]
    return d, geo, onehot


class SharedMeshFrames:
    """All arrays for training/evaluating on runs that share one graph.

    U: (R, T, N, 3) displacement (mm) for the N exported nodes; the graph may have
    extra virtual nodes (Nv >= N) whose targets are absent and masked out.
    """

    def __init__(self, *, U, times, run_ids, train_ids, coords, part_onehot, flags, thickness,
                 pole_y, edges, edge_type, loss_mask):
        self.U, self.times = U, np.asarray(times, float)
        self.run_ids = list(run_ids)
        self.row = {r: i for i, r in enumerate(self.run_ids)}
        self.N, self.Nv = U.shape[2], coords.shape[0]
        self.frames = np.where(self.times > 0)[0]       # t=0 is zero by definition: not a sample
        tr = np.array([self.row[r] for r in train_ids])

        # continuous node columns: coords(3), thickness(1), pole dy & surface distance(2), time(1)
        thick_v = np.zeros((len(self.run_ids), self.Nv), np.float32)
        thick_v[:, : self.N] = thickness
        cont = np.stack([np.concatenate([coords, thick_v[i, :, None], pole_features(coords, pole_y[i])], 1)
                         for i in range(len(self.run_ids))])                     # (R, Nv, 6)
        self.node_norm = Standardizer.fit(cont[tr].reshape(-1, cont.shape[-1]), axes=0)
        self.time_norm = Standardizer.fit(self.times[self.frames][:, None], axes=0)
        self.run_inputs = np.concatenate(
            [self.node_norm.transform(cont), np.broadcast_to(np.concatenate([part_onehot, flags], 1),
                                                             (len(self.run_ids), self.Nv, part_onehot.shape[1] + flags.shape[1]))],
            axis=2).astype(np.float32)                                          # (R, Nv, F-1)

        self.edge_index, geo, onehot = static_edge_inputs(coords, edges, edge_type)
        self.edge_norm = Standardizer.fit(geo, axes=0)
        self.edge_inputs = np.concatenate([self.edge_norm.transform(geo), onehot], 1).astype(np.float32)

        real = loss_mask[: self.N].astype(bool)
        self.target_norm = Standardizer.fit(U[tr][:, self.frames][:, :, real].reshape(-1, 3), axes=0)
        self.loss_mask = loss_mask.astype(np.float32)
        self.n_node_in = self.run_inputs.shape[2] + 1
        self.n_edge_in = self.edge_inputs.shape[1]

    def samples(self, run_ids) -> list[tuple[int, int]]:
        return [(self.row[r], f) for r in run_ids for f in self.frames]

    def batch(self, pairs, device):
        """Disjoint union of len(pairs) copies of the graph: x, e, edge_index, y, mask."""
        B, Nv = len(pairs), self.Nv
        x = np.empty((B, Nv, self.n_node_in), np.float32)
        y = np.zeros((B, Nv, 3), np.float32)
        for b, (r, f) in enumerate(pairs):
            x[b, :, :-1] = self.run_inputs[r]
            x[b, :, -1] = self.time_norm.transform(np.array([[self.times[f]]]))[0, 0]
            y[b, : self.N] = self.target_norm.transform(self.U[r, f])
        ei = torch.as_tensor(self.edge_index)
        offsets = torch.arange(B).repeat_interleave(ei.shape[1]) * Nv
        edge_index = (ei.repeat(1, B) + offsets).to(device)
        e = torch.as_tensor(np.tile(self.edge_inputs, (B, 1))).to(device)
        mask = torch.as_tensor(np.tile(self.loss_mask, B)).to(device)
        return (torch.as_tensor(x.reshape(B * Nv, -1)).to(device), e, edge_index,
                torch.as_tensor(y.reshape(B * Nv, 3)).to(device), mask)

    def to_mm(self, z: np.ndarray) -> np.ndarray:
        """Model output (normalised) -> displacement in mm, exported nodes only."""
        return self.target_norm.inverse(z)[..., : self.N, :]

    def norm_state(self) -> dict:
        return {"node": self.node_norm.to_dict(), "time": self.time_norm.to_dict(),
                "edge": self.edge_norm.to_dict(), "target": self.target_norm.to_dict()}