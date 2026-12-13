"""Mesh -> graph for message passing.

Nodes are mesh nodes. Edges are stored once per undirected pair (row 0 < row 1);
message passing uses both directions. Three edge types:

  mesh       sides of structural shell polygons
  rigid      rigid-body master <-> member nodes (a constraint, not material)
  joint      connector elements, e.g. spot welds taken from the solver deck
  proximity  optional fallback: nodes of different parts within a radius, for
             sources whose joints are unknown

Degenerate polygons (a triangle stored as a quad with a repeated node) would create
self-loops, so zero-length sides i == i are dropped. Volume/line cells are refused
rather than guessed: their "edges" are not polygon sides.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from scipilot.schemas.crash_case import Mesh

POLYGON_TYPES = {5: "triangle", 7: "polygon", 9: "quad"}
EDGE_TYPES = {"mesh": 0, "rigid": 1, "joint": 2, "proximity": 3}


def degenerate_cells(mesh: Mesh) -> np.ndarray:
    """Indices of cells that repeat a node (e.g. triangles stored as quads)."""
    off, conn = mesh.cell_offsets, mesh.cell_connectivity
    out = [c for c in range(mesh.n_cells)
           if len(np.unique(conn[off[c]:off[c + 1]])) < off[c + 1] - off[c]]
    return np.array(out, dtype=np.int64)


def cells_with_nodes(mesh: Mesh, nodes) -> np.ndarray:
    """Indices of cells that use any of the given nodes."""
    off, conn = mesh.cell_offsets, mesh.cell_connectivity
    hit = np.isin(conn, np.asarray(list(nodes)))
    owner = np.repeat(np.arange(mesh.n_cells), np.diff(off))
    return np.unique(owner[hit])


def _unique_undirected(pairs: np.ndarray) -> np.ndarray:
    if len(pairs) == 0:
        return np.zeros((2, 0), dtype=np.int64)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    return np.unique(np.sort(pairs, axis=1), axis=0).T.astype(np.int64)


def mesh_edges(mesh: Mesh, cells: np.ndarray | None = None) -> np.ndarray:
    """Unique undirected polygon sides of `cells` (default: all) as (2, E) int64."""
    cells = np.arange(mesh.n_cells) if cells is None else np.asarray(cells, dtype=np.int64)
    unsupported = sorted(set(np.unique(mesh.cell_types[cells]).tolist()) - set(POLYGON_TYPES))
    if unsupported:
        raise NotImplementedError(f"edge extraction only for polygon cells, got VTK types {unsupported}")
    off, conn = mesh.cell_offsets, mesh.cell_connectivity
    sizes = np.diff(off)[cells]
    pairs = [np.zeros((0, 2), dtype=np.int64)]
    for s in np.unique(sizes):  # vectorise per polygon size
        group = cells[sizes == s]
        block = conn[off[group][:, None] + np.arange(s)]          # (m, s)
        pairs.append(np.stack([block, np.roll(block, -1, axis=1)], -1).reshape(-1, 2))
    return _unique_undirected(np.concatenate(pairs))


def directed(edges: np.ndarray) -> np.ndarray:
    """(2, E) undirected -> (2, 2E) with both directions (sender row 0, receiver row 1)."""
    return np.concatenate([edges, edges[::-1]], axis=1)


def edge_features(coords: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """MeshGraphNet-style geometry per directed edge: relative vector and its length."""
    rel = coords[edges[1]] - coords[edges[0]]
    return np.concatenate([rel, np.linalg.norm(rel, axis=1, keepdims=True)], axis=1)


def components(n_nodes: int, edges: np.ndarray) -> tuple[int, np.ndarray]:
    """Connected components of the undirected graph: (count, label per node)."""
    adj = coo_matrix((np.ones(edges.shape[1]), (edges[0], edges[1])), shape=(n_nodes, n_nodes))
    return connected_components(adj, directed=False)


def build_graph(mesh: Mesh, *, exclude_cells=None, joint_pairs=None,
                rigid_groups: list[tuple[int, np.ndarray]] = (), virtual_nodes=None,
                proximity_radius: float | None = None) -> dict:
    """Typed, undirected graph of a shell mesh.

    exclude_cells: cells that are not structural shells (e.g. export artifacts); they
        contribute no edges and are False in the structural cell mask.
    joint_pairs: (k, 2) node pairs joined by connectors (spot welds) -> "joint" edges.
    virtual_nodes: (M, 3) coordinates of extra graph nodes with no field data (e.g. a
        rigid-body master node); they get indices n_nodes .. n_nodes + M - 1.
    rigid_groups: [(hub index, member indices)] -> star of "rigid" edges.
    proximity_radius: optional fallback joining nodes of different parts within r.
    Edge-type precedence for a node pair: mesh > rigid > joint > proximity.
    """
    vcoords = np.zeros((0, 3)) if virtual_nodes is None else np.asarray(virtual_nodes, float)
    coords = np.vstack([mesh.coordinates, vcoords])
    n = len(coords)

    structural = np.ones(mesh.n_cells, dtype=bool)
    if exclude_cells is not None:
        structural[np.asarray(exclude_cells, dtype=np.int64)] = False
    e_mesh = mesh_edges(mesh, np.where(structural)[0])
    n_parts, part = components(n, e_mesh)

    rigid = [np.stack([np.full(len(m), h), m], 1) for h, m in rigid_groups]
    e_rigid = _unique_undirected(np.concatenate(rigid)) if rigid else np.zeros((2, 0), np.int64)
    e_joint = (_unique_undirected(np.asarray(joint_pairs, dtype=np.int64).reshape(-1, 2))
               if joint_pairs is not None else np.zeros((2, 0), np.int64))

    e_prox = np.zeros((2, 0), np.int64)
    if proximity_radius:
        on_shell = np.zeros(n, dtype=bool)
        on_shell[e_mesh.ravel()] = True
        pairs = cKDTree(mesh.coordinates).query_pairs(proximity_radius, output_type="ndarray")
        keep = (part[pairs[:, 0]] != part[pairs[:, 1]]) & on_shell[pairs].all(axis=1)
        e_prox = _unique_undirected(pairs[keep])

    edges, types, seen = [], [], set()
    for name, e in (("mesh", e_mesh), ("rigid", e_rigid), ("joint", e_joint), ("proximity", e_prox)):
        for a, b in e.T:
            if (a, b) not in seen:
                seen.add((a, b))
                edges.append((a, b))
                types.append(EDGE_TYPES[name])
    edges = np.array(edges, dtype=np.int64).T.reshape(2, -1)
    types = np.array(types, dtype=np.int64)
    if edges.size and edges.max() >= n:
        raise ValueError("an edge references a node index beyond mesh + virtual nodes")

    degree = np.bincount(edges.ravel(), minlength=n)
    connected = degree > 0
    n_comp, comp = components(n, edges)
    n_comp_connected = len(np.unique(comp[connected])) if connected.any() else 0
    return {
        "edges": edges, "edge_type": types, "part": part, "coords": coords,
        "n_nodes": n, "is_virtual": np.arange(n) >= mesh.n_nodes,
        "structural_cells": structural, "isolated_nodes": np.where(~connected)[0],
        "stats": {
            "n_nodes": int(n), "n_virtual": int(len(vcoords)),
            "n_parts_structural": int(n_parts),
            "n_components_excluding_isolated": int(n_comp_connected),
            "n_isolated_nodes": int((~connected).sum()),
            "edges_by_type": {k: int((types == v).sum()) for k, v in EDGE_TYPES.items()},
            "n_excluded_cells": int((~structural).sum()),
            "proximity_radius": proximity_radius,
        },
    }


def graph_report(mesh: Mesh) -> dict:
    e = mesh_edges(mesh)
    n_comp, labels = components(mesh.n_nodes, e)
    sizes = np.bincount(labels)
    length = np.linalg.norm(mesh.coordinates[e[1]] - mesh.coordinates[e[0]], axis=1)
    degree = np.bincount(e.ravel(), minlength=mesh.n_nodes)
    return {
        "n_nodes": mesh.n_nodes, "n_undirected_edges": int(e.shape[1]),
        "n_degenerate_cells": int(len(degenerate_cells(mesh))),
        "edge_length_mm": {"min": float(length.min()), "median": float(np.median(length)),
                           "max": float(length.max())},
        "degree": {"min": int(degree.min()), "max": int(degree.max()),
                   "isolated_nodes": np.where(degree == 0)[0].tolist()[:20]},
        "n_components": int(n_comp),
        "component_sizes": sorted(sizes.tolist(), reverse=True)[:20],
    }