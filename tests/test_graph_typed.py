"""Typed graph + rigidity check on a tiny two-flange model (not crash data)."""
import numpy as np
import pytest

from scipilot.core.units import KG_MM_MS, Quantity
from scipilot.preprocessing.graph import EDGE_TYPES, build_graph, cells_with_nodes
from scipilot.preprocessing.rigid_body import rigidity_error
from scipilot.schemas.crash_case import CrashCase, FieldSeries, Location, Mesh, Provenance


def quad(x0, y0, z):
    return [[x0, y0, z], [x0 + 1, y0, z], [x0 + 1, y0 + 1, z], [x0, y0 + 1, z]]


def model():
    """Two flanges 2 mm apart, plus an artifact node fanned onto the lower flange."""
    coords = quad(0, 0, 0) + quad(0, 0, 2) + [[5.0, 0.5, 1.0]]    # lower 0-3, upper 4-7, artifact 8
    cells = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 1, 2, 2], [8, 5, 6, 6]]
    sizes = [len(c) for c in cells]
    return Mesh(coordinates=np.array(coords, float), cell_types=np.full(len(cells), 9),
                cell_offsets=np.concatenate([[0], np.cumsum(sizes)]),
                cell_connectivity=np.concatenate(cells).astype(np.int64))


def types_of(g, name):
    return g["edges"][:, g["edge_type"] == EDGE_TYPES[name]]


def test_excluded_cells_isolate_artifact_node():
    m = model()
    g = build_graph(m, exclude_cells=cells_with_nodes(m, [8]))
    s = g["stats"]
    assert s["n_excluded_cells"] == 2 and g["isolated_nodes"].tolist() == [8]
    assert s["n_parts_structural"] == 3            # 2 flanges + isolated artifact
    assert s["n_components_excluding_isolated"] == 2
    assert s["edges_by_type"]["mesh"] == 8


def test_joints_and_virtual_rigid_master_connect_everything():
    m = model()
    g = build_graph(m, exclude_cells=[2, 3], joint_pairs=[[0, 4], [2, 6]],
                    virtual_nodes=[[2.0, 0.5, 1.0]], rigid_groups=[(9, np.array([1, 5]))])
    s = g["stats"]
    assert g["n_nodes"] == 10 and g["is_virtual"].tolist() == [False] * 9 + [True]
    assert types_of(g, "joint").shape[1] == 2
    assert {tuple(p) for p in types_of(g, "rigid").T} == {(1, 9), (5, 9)}
    assert s["n_components_excluding_isolated"] == 1 and g["isolated_nodes"].tolist() == [8]
    assert g["coords"].shape == (10, 3)


def test_type_precedence_and_no_duplicates():
    m = model()
    # joint pair 0-1 duplicates a mesh edge -> stays "mesh"
    g = build_graph(m, exclude_cells=[2, 3], joint_pairs=[[1, 0], [0, 4]])
    assert types_of(g, "joint").T.tolist() == [[0, 4]]
    assert len({tuple(p) for p in g["edges"].T}) == g["edges"].shape[1]


def test_proximity_fallback_skips_isolated_and_same_part():
    m = model()
    g = build_graph(m, exclude_cells=[2, 3], proximity_radius=2.1)   # only the 2.0 mm pairs
    prox = types_of(g, "proximity")
    assert prox.shape[1] == 4 and not np.isin(prox, [8]).any()
    assert build_graph(m, exclude_cells=[2, 3], proximity_radius=1.5)["stats"]["edges_by_type"]["proximity"] == 0


def test_out_of_range_edge_rejected():
    with pytest.raises(ValueError, match="beyond"):
        build_graph(model(), joint_pairs=[[0, 42]])


def as_case(mesh, u):
    return CrashCase(
        case_id="toy", unit_system=KG_MM_MS, mesh=mesh, times=np.arange(len(u), dtype=float),
        fields={"displacement": FieldSeries(name="displacement", source_name="d",
                                            quantity=Quantity.LENGTH, location=Location.NODE,
                                            values=u)},
        provenance=Provenance(source_dataset="toy", source_file="toy", file_sha256="0" * 64,
                              adapter="test", adapter_version="0", unit_source="test"))


def test_rigidity_error_rigid_vs_deforming():
    m = model()
    nodes = np.arange(8)
    x0 = m.coordinates
    frames = []
    for a in np.linspace(0, 0.05, 5):                                   # rotation about z + translation
        R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        frames.append(x0 @ R.T + [-100 * a, 0, 0] - x0)
    rigid = np.array(frames)
    assert rigidity_error(as_case(m, rigid), nodes) < 1e-9
    bent = rigid.copy()
    bent[-1, 0, 0] += 0.5                                               # one node moves on its own
    assert 0.3 < rigidity_error(as_case(m, bent), nodes) < 0.7