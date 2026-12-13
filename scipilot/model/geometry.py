"""Mesh-level preprocessing for model v0, computed once per mesh (numpy, no torch).

Real-life picture: before reading a city map you split it into districts that never cross a
river (a part boundary), note the main bridges (spot welds) and the town hall (rigid body).

* patches: ~64 nodes each, inside one part only (farthest-point seeds + nearest-seed
  assignment + a few balancing Lloyd steps). A node with no part (export artifact) gets no
  patch (patch_of = -1) and is never a query point.
* knn_patches: for every node, the k nearest patch centroids of the whole mesh (any part),
  which the field decoder attends to.
* connectors: node pairs (spot welds), and rigid-body member groups.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class MeshGeometry:
    coords: np.ndarray            # (N, 3) reference coordinates (mm)
    node_part: np.ndarray         # (N,) part index 0..K-1, -1 = no part
    patch_of: np.ndarray          # (N,) patch index, -1 = none
    patch_centroid: np.ndarray    # (P, 3)
    patch_part: np.ndarray        # (P,)
    knn_patches: np.ndarray       # (N, k)
    joints: np.ndarray            # (C, 2) node index pairs
    rigid_groups: list = field(default_factory=list)   # list of (M_i,) member index arrays
    rigid_mass: list = field(default_factory=list)     # kg per group
    scale: float = 1.0            # length scale for normalisation (mm)
    center: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @property
    def n_parts(self) -> int:
        return int(self.node_part.max()) + 1


def node_parts_from_cells(n_nodes: int, cells: np.ndarray, cell_part: np.ndarray) -> np.ndarray:
    """Part of each node = most frequent part among the cells using it (-1 if no cell)."""
    cells = np.asarray(cells)
    parts = np.unique(cell_part)
    index = {p: i for i, p in enumerate(parts)}
    counts = np.zeros((n_nodes, len(parts)), np.int32)
    for j in range(cells.shape[1]):
        ok = cells[:, j] >= 0
        np.add.at(counts, (cells[ok, j], np.array([index[p] for p in cell_part[ok]])), 1)
    out = counts.argmax(1).astype(np.int64)
    out[counts.sum(1) == 0] = -1
    return out


def _fps(x: np.ndarray, m: int, start: int = 0) -> np.ndarray:
    chosen = [start]
    d = np.linalg.norm(x - x[start], axis=1)
    for _ in range(1, m):
        i = int(d.argmax())
        chosen.append(i)
        d = np.minimum(d, np.linalg.norm(x - x[i], axis=1))
    return np.array(chosen)


def make_patches(coords: np.ndarray, node_part: np.ndarray, target: int = 64, lloyd_steps: int = 5):
    """Patch index per node (-1 for part -1), centroids and part per patch. Deterministic."""
    from scipy.spatial import cKDTree

    patch_of = np.full(len(coords), -1, np.int64)
    cents, pparts = [], []
    for p in np.unique(node_part[node_part >= 0]):
        idx = np.where(node_part == p)[0]
        x = coords[idx]
        m = max(1, int(round(len(idx) / target)))
        start = int(np.argmin(np.linalg.norm(x - x.mean(0), axis=1)))
        c = x[_fps(x, m, start)]
        for _ in range(lloyd_steps):
            a = cKDTree(c).query(x)[1]
            for j in range(m):
                sel = a == j
                if sel.any():
                    c[j] = x[sel].mean(0)
        a = cKDTree(c).query(x)[1]
        used = np.unique(a)                                  # drop seeds that lost all nodes
        remap = {u: k for k, u in enumerate(used)}
        base = len(cents)
        patch_of[idx] = base + np.array([remap[v] for v in a])
        for u in used:
            cents.append(x[a == u].mean(0))
            pparts.append(p)
    return patch_of, np.array(cents), np.array(pparts, np.int64)


def build_geometry(coords, cells, cell_part, joints=(), rigid_groups=(), rigid_mass=(), *,
                   patch_size: int = 64, k_patches: int = 8, exclude_nodes=()) -> MeshGeometry:
    from scipy.spatial import cKDTree

    coords = np.asarray(coords, np.float64)
    node_part = node_parts_from_cells(len(coords), cells, np.asarray(cell_part))
    node_part[np.asarray(exclude_nodes, np.int64)] = -1
    patch_of, cent, ppart = make_patches(coords, node_part, patch_size)
    k = min(k_patches, len(cent))
    knn = cKDTree(cent).query(coords, k=k)[1].reshape(len(coords), k)
    lo, hi = coords[node_part >= 0].min(0), coords[node_part >= 0].max(0)
    return MeshGeometry(coords=coords, node_part=node_part, patch_of=patch_of, patch_centroid=cent,
                        patch_part=ppart, knn_patches=knn.astype(np.int64),
                        joints=np.asarray(joints, np.int64).reshape(-1, 2),
                        rigid_groups=[np.asarray(g, np.int64) for g in rigid_groups],
                        rigid_mass=[float(m) for m in rigid_mass],
                        scale=float((hi - lo).max() / 2), center=(hi + lo) / 2)
