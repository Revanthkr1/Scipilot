"""Map a solver input deck onto an exported mesh by coordinates.

Exported files (VTP) often renumber nodes and drop solver metadata. The deck still
has it: node ids, parts, rigid bodies, spot welds. Shell nodes must match exactly
(same coordinates, one-to-one); anything that does not match is reported, never
forced.

Spot-weld ends are separate deck nodes tied to two flanges ~2 mm apart, while shell
nodes are ~10 mm apart, so "nearest node" for each end independently could put both
ends on the same flange. Each weld is therefore mapped to the closest pair of
exported nodes that belong to different parts.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from scipilot.ingestion.radioss_deck import RadiossDeck
from scipilot.schemas.crash_case import Mesh


def map_deck_to_mesh(deck: RadiossDeck, mesh: Mesh, tol: float = 1e-3, k: int = 16) -> dict:
    shell_ids = np.array(sorted({n for _, _, nodes in deck.shells for n in nodes}), dtype=np.int64)
    dist, idx = cKDTree(mesh.coordinates).query(deck.coords_of(shell_ids))
    if np.any(dist > tol):
        raise ValueError(f"{int((dist > tol).sum())} deck shell nodes have no exported node within "
                         f"{tol} mm (max {dist.max():.4f})")
    if len(np.unique(idx)) != len(idx):
        raise ValueError("deck shell nodes do not map one-to-one onto exported nodes")
    node_id = np.full(mesh.n_nodes, -1, dtype=np.int64)       # deck id per exported node, -1 = none
    node_id[idx] = shell_ids
    id_to_index = {int(i): int(j) for i, j in zip(shell_ids, idx)}

    node_parts: list[set] = [set() for _ in range(mesh.n_nodes)]
    for _, part, nodes in deck.shells:
        for n in nodes:
            node_parts[id_to_index[n]].add(part)

    # cells: match on the set of deck node ids (a degenerate quad equals a triangle)
    by_nodes = {frozenset(nodes): (elem, part) for elem, part, nodes in deck.shells}
    off, conn = mesh.cell_offsets, mesh.cell_connectivity
    cell_part = np.full(mesh.n_cells, -1, dtype=np.int64)
    cell_elem = np.full(mesh.n_cells, -1, dtype=np.int64)
    for c in range(mesh.n_cells):
        key = frozenset(node_id[conn[off[c]:off[c + 1]]].tolist())
        if -1 not in key and key in by_nodes:
            cell_elem[c], cell_part[c] = by_nodes[key]

    rigid = []
    for rb in deck.rigid_bodies:
        rigid.append({**{key: rb[key] for key in ("id", "title", "master", "mass")},
                      "master_coords": deck.coords_of([rb["master"]])[0],
                      "members_index": np.array([id_to_index[n] for n in rb["members"]
                                                 if n in id_to_index], dtype=np.int64),
                      "members_not_exported": [n for n in rb["members"] if n not in id_to_index]})

    joints, joint_dist, joint_parts, unresolved = [], [], [], []
    if deck.springs:
        tree = cKDTree(mesh.coordinates[idx])                     # exported shell nodes only
        k = min(k, len(idx))
        for elem, _, a, b in deck.springs:
            pa, pb = deck.coords_of([a, b])
            da, ja = tree.query(pa, k)
            db, jb = tree.query(pb, k)
            ja, jb = idx[ja], idx[jb]
            best = None
            for i in range(k):
                for j in range(k):
                    if node_parts[ja[i]] & node_parts[jb[j]]:
                        continue                                  # same part: not a joint
                    cost = da[i] + db[j]
                    if best is None or cost < best[0]:
                        best = (cost, ja[i], jb[j], da[i], db[j])
            if best is None:
                unresolved.append(elem)
                continue
            joints.append(best[1:3])
            joint_dist.append(best[3:5])
            joint_parts.append((min(node_parts[best[1]]), min(node_parts[best[2]])))

    return {
        "node_deck_id": node_id,
        "unmatched_nodes": np.where(node_id == -1)[0],
        "cell_part": cell_part, "cell_elem": cell_elem,
        "unmatched_cells": np.where(cell_part == -1)[0],
        "rigid_bodies": rigid,
        "joints": np.array(joints, dtype=np.int64).reshape(-1, 2),
        "joint_end_distance": np.array(joint_dist, dtype=np.float64).reshape(-1, 2),
        "joint_parts": np.array(joint_parts, dtype=np.int64).reshape(-1, 2),
        "unresolved_springs": unresolved,
    }