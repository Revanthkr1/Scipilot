"""Radioss deck reader + deck->mesh mapping on a tiny hand-written deck (not the real model)."""
import numpy as np
import pytest

from scipilot.ingestion.deck_mapping import map_deck_to_mesh
from scipilot.ingestion.radioss_deck import read_deck
from scipilot.schemas.crash_case import Mesh


def i10(*v):
    return "".join(f"{x:>10d}" for x in v)


def node(i, x, y, z):
    return f"{i:>10d}{x:>20.6f}{y:>20.6f}{z:>20.6f}"


# two 1x1 quads 2 mm apart (parts 1 and 2), a triangle on part 1, one spot weld, one rigid body
NODES = {1: (0, 0, 0), 2: (1, 0, 0), 3: (1, 1, 0), 4: (0, 1, 0), 9: (2, 0, 0),
         5: (0, 0, 2), 6: (1, 0, 2), 7: (1, 1, 2), 8: (0, 1, 2),
         100: (0.5, 0.5, 0.1), 101: (0.5, 0.5, 1.9),   # spring ends, not shell nodes
         200: (9, 9, 9)}                               # rigid-body master, not a shell node
DECK = "\n".join([
    "#RADIOSS STARTER", "/BEGIN", "toy", "      2022         0",
    "                  kg                  mm                  ms",
    "                  kg                  mm                  ms",
    "/NODE", "#  id x y z", *[node(i, *c) for i, c in NODES.items()],
    "/PART/1", "lower", i10(1, 1, 0), "/PART/2", "upper", i10(1, 1, 0),
    "/SHELL/1", i10(10, 1, 2, 3, 4), "/SH3N/1", i10(11, 2, 9, 3),
    "/SHELL/2", i10(20, 5, 6, 7, 8),
    "/SPRING/3", i10(30, 100, 101),
    "/RBODY/1", "body", f"{200:>10d}{0:>10d}{0:>10d}{0:>10d}{500.0:>20.1f}{40:>10d}",
    "/GRNOD/GRNOD/40", "parent", i10(41, 42),
    "/GRNOD/NODE/41", "a", i10(2, 3), "/GRNOD/NODE/42", "b", i10(6, 7, 3),
    "/MAT/PLAS_JOHNS/1", "steel", "  ignored", "/END",
])


def test_read_deck():
    d = read_deck(DECK)
    assert d.units == ("kg", "mm", "ms")
    assert len(d.node_ids) == len(NODES)
    np.testing.assert_allclose(d.coords_of([6]), [[1, 0, 2]])
    assert (11, 1, (2, 9, 3)) in d.shells and len(d.shells) == 3
    assert d.part_titles == {1: "lower", 2: "upper"}
    assert d.springs == [(30, 3, 100, 101)]
    rb = d.rigid_bodies[0]
    assert rb["master"] == 200 and rb["mass"] == 500.0 and rb["members"] == [2, 3, 6, 7]  # nested, deduped
    assert d.skipped_cards.get("MAT") == 1


def test_read_deck_rejects_duplicates_and_cycles():
    with pytest.raises(ValueError, match="duplicate"):
        read_deck("/NODE\n" + node(1, 0, 0, 0) + "\n" + node(1, 1, 0, 0))
    cyclic = "\n".join(["/GRNOD/GRNOD/1", "x", i10(2), "/GRNOD/GRNOD/2", "y", i10(1),
                        "/RBODY/1", "b", f"{1:>10d}{0:>30d}{1.0:>20.1f}{1:>10d}"])
    with pytest.raises(ValueError, match="cyclic"):
        read_deck(cyclic)


def exported_mesh(shuffle, add_artifact=True):
    """Mimic an export: renumbered shell nodes, triangle as degenerate quad, artifact fan."""
    d = read_deck(DECK)
    shell_ids = sorted({n for _, _, ns in d.shells for n in ns})
    order = np.random.default_rng(0).permutation(len(shell_ids)) if shuffle else np.arange(len(shell_ids))
    ids = [shell_ids[k] for k in order]
    pos = {i: k for k, i in enumerate(ids)}
    coords = [NODES[i] for i in ids]
    cells = [[pos[n] for n in ns] + ([pos[ns[-1]]] if len(ns) == 3 else []) for _, _, ns in d.shells]
    if add_artifact:
        coords.append((5, 5, 5))
        cells.append([len(coords) - 1, pos[1], pos[2], pos[2]])
    sizes = [len(c) for c in cells]
    return d, pos, Mesh(coordinates=np.array(coords, float), cell_types=np.full(len(cells), 9),
                        cell_offsets=np.concatenate([[0], np.cumsum(sizes)]),
                        cell_connectivity=np.concatenate(cells).astype(np.int64))


def test_mapping_recovers_ids_parts_rigid_body_and_weld():
    d, pos, mesh = exported_mesh(shuffle=True)
    m = map_deck_to_mesh(d, mesh)
    assert m["node_deck_id"][pos[6]] == 6
    assert m["unmatched_nodes"].tolist() == [mesh.n_nodes - 1]          # the artifact node
    assert m["unmatched_cells"].tolist() == [mesh.n_cells - 1]          # the artifact cell
    assert m["cell_part"][:3].tolist() == [1, 1, 2]                     # incl. degenerate-quad triangle
    rb = m["rigid_bodies"][0]
    assert sorted(rb["members_index"].tolist()) == sorted(pos[n] for n in (2, 3, 6, 7))
    assert rb["members_not_exported"] == [] and rb["master_coords"].tolist() == [9, 9, 9]
    # the weld joins the two flanges, not two nodes of the same flange
    assert m["joints"].shape == (1, 2) and m["unresolved_springs"] == []
    a, b = m["joints"][0]
    assert {int(m["node_deck_id"][a]), int(m["node_deck_id"][b])} <= {1, 2, 3, 4, 5, 6, 7, 8, 9}
    assert sorted(m["joint_parts"][0].tolist()) == [1, 2]
    assert np.all(m["joint_end_distance"] < 1.0)


def test_mapping_refuses_inexact_nodes():
    d, _, mesh = exported_mesh(shuffle=False, add_artifact=False)
    moved = mesh.coordinates.copy()
    moved[0] += 0.01
    bad = Mesh(coordinates=moved, cell_types=mesh.cell_types, cell_offsets=mesh.cell_offsets,
               cell_connectivity=mesh.cell_connectivity)
    with pytest.raises(ValueError, match="no exported node"):
        map_deck_to_mesh(d, bad)


def test_part_groups_resolve_and_unsupported_groups_are_recorded():
    extra = "\n".join(["/GRNOD/PART/50", "by part", i10(2),
                       "/GRNOD/SURF/51", "surface", i10(1),
                       "/GRNOD/GRNOD/52", "uses surf", i10(51)])
    d = read_deck(DECK.replace("/END", extra + "\n/END"))
    assert d.node_groups[50] == [5, 6, 7, 8]
    assert 52 in d.unresolved_groups and 51 not in d.node_groups
    bad = DECK.replace(f"{500.0:>20.1f}{40:>10d}", f"{500.0:>20.1f}{52:>10d}").replace("/END", extra + "\n/END")
    with pytest.raises(ValueError, match="needs node group 52"):
        read_deck(bad)