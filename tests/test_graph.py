"""Graph construction tests on tiny hand-built meshes."""
import numpy as np
import pytest

from scipilot.preprocessing.graph import (components, degenerate_cells, directed, edge_features,
                                          graph_report, mesh_edges)
from scipilot.schemas.crash_case import Mesh


def mesh(coords, cells, types):
    sizes = [len(c) for c in cells]
    return Mesh(coordinates=np.asarray(coords, float), cell_types=np.array(types),
                cell_offsets=np.concatenate([[0], np.cumsum(sizes)]),
                cell_connectivity=np.concatenate(cells).astype(np.int64))


TWO_QUADS = dict(coords=[[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0]],
                 cells=[[0, 1, 4, 3], [1, 2, 5, 4]], types=[9, 9])


def test_shared_edge_counted_once():
    e = mesh_edges(mesh(**TWO_QUADS))
    assert e.shape == (2, 7)                     # 4 + 4 sides, side 1-4 shared
    assert np.all(e[0] < e[1])
    assert {tuple(p) for p in e.T} >= {(1, 4), (0, 1), (2, 5)}


def test_degenerate_quad_gives_triangle_edges_and_no_self_loop():
    m = mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2, 2]], [9])
    e = mesh_edges(m)
    assert {tuple(p) for p in e.T} == {(0, 1), (1, 2), (0, 2)}
    assert degenerate_cells(m).tolist() == [0]


def test_mixed_sizes_and_disconnected_parts():
    coords = [[0, 0, 0], [1, 0, 0], [0, 1, 0],               # triangle part
              [5, 0, 0], [6, 0, 0], [6, 1, 0], [5, 1, 0]]    # separate quad part
    m = mesh(coords, [[0, 1, 2], [3, 4, 5, 6]], [5, 9])
    n, labels = components(m.n_nodes, mesh_edges(m))
    assert n == 2 and labels[0] == labels[2] != labels[3]
    r = graph_report(m)
    assert r["n_components"] == 2 and r["component_sizes"] == [4, 3]


def test_directed_and_edge_features():
    m = mesh(**TWO_QUADS)
    d = directed(mesh_edges(m))
    assert d.shape == (2, 14)
    f = edge_features(m.coordinates, d)
    assert f.shape == (14, 4)
    np.testing.assert_allclose(f[:, 3], np.linalg.norm(f[:, :3], axis=1))
    # reversing an edge flips the vector, keeps the length
    np.testing.assert_allclose(f[:7, :3], -f[7:, :3])


def test_isolated_node_reported():
    coords = TWO_QUADS["coords"] + [[9, 9, 9]]
    r = graph_report(mesh(coords, TWO_QUADS["cells"], TWO_QUADS["types"]))
    assert r["degree"]["isolated_nodes"] == [6] and r["n_components"] == 2


def test_non_polygon_cells_refused():
    m = mesh([[0, 0, 0], [1, 0, 0]], [[0, 1]], [3])  # VTK line
    with pytest.raises(NotImplementedError):
        mesh_edges(m)