"""Rigidity check on actual displacements.

A rigid body keeps the distance between any two of its nodes constant. Before a node
set is treated as rigid (e.g. members of a solver /RBODY mapped onto an exported
mesh), measure how much those distances change over time.
"""
from __future__ import annotations

import numpy as np

from scipilot.schemas.crash_case import CrashCase


def rigidity_error(case: CrashCase, nodes: np.ndarray, max_pairs: int = 20000,
                   seed: int = 0) -> float:
    """Max change over time of pairwise distances among `nodes` (mm). 0 = perfectly rigid."""
    x0 = case.mesh.coordinates[nodes]
    x = x0[None] + case.fields["displacement"].values[:, nodes, :]      # (T, n, 3) current positions
    i, j = np.triu_indices(len(nodes), k=1)
    if len(i) > max_pairs:
        pick = np.random.default_rng(seed).choice(len(i), max_pairs, replace=False)
        i, j = i[pick], j[pick]
    dist = np.linalg.norm(x[:, i] - x[:, j], axis=-1)                   # (T, pairs)
    return float(np.abs(dist - dist[0]).max())