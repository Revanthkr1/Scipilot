"""Code-path tests. The meshes are tiny hand-built shells, not crash data."""
import json

import numpy as np
import pytest
import pyvista as pv

from scipilot.core.units import KG_MM_MS, SI, Quantity, UnitSystem
from scipilot.ingestion.base_adapter import find_adapter
from scipilot.ingestion.bumperbeam_vtp import BumperBeamVTPAdapter, list_cases
from scipilot.schemas.crash_case import FieldSeries, Location, Mesh


# ------------------------------------------------------------------ units
@pytest.mark.parametrize("q, si", [
    (Quantity.STRESS, 1e9),      # kg/(mm ms^2) = GPa
    (Quantity.FORCE, 1e3),       # kg mm/ms^2  = kN
    (Quantity.ENERGY, 1.0),      # kg mm^2/ms^2 = J
    (Quantity.VELOCITY, 1.0),    # mm/ms = m/s
    (Quantity.DENSITY, 1e9),     # kg/mm^3 -> kg/m^3 (steel 7.85e-6 -> 7850)
    (Quantity.STRAIN, 1.0),
])
def test_kg_mm_ms_to_si(q, si):
    assert KG_MM_MS.to_si(q) == pytest.approx(si)
    assert KG_MM_MS.factor_to(q, SI) == pytest.approx(si)


def test_unknown_quantity_and_bad_units_refused():
    with pytest.raises(ValueError):
        KG_MM_MS.to_si(Quantity.UNKNOWN)
    with pytest.raises(ValueError):
        UnitSystem("kg", "inch", "s")
    assert UnitSystem.from_label("kg-mm-ms") == KG_MM_MS


# ------------------------------------------------------------------ schema
def quad_mesh(**kw):
    args = dict(coordinates=np.zeros((4, 3)), cell_types=np.array([9]),
                cell_offsets=np.array([0, 4]), cell_connectivity=np.array([0, 1, 2, 3]))
    args.update(kw)
    return Mesh(**args)


def test_mesh_rejects_bad_topology():
    quad_mesh()
    with pytest.raises(ValueError, match="outside"):
        quad_mesh(cell_connectivity=np.array([0, 1, 2, 9]))
    with pytest.raises(ValueError, match="non-finite"):
        quad_mesh(coordinates=np.array([[0, 0, np.nan]] + [[0, 0, 0]] * 3, float))
    with pytest.raises(ValueError, match="offsets"):
        quad_mesh(cell_offsets=np.array([0, 3]))
    with pytest.raises(ValueError, match="unique"):
        quad_mesh(node_ids=np.array([1, 1, 2, 3]))


def test_unreferenced_nodes():
    assert quad_mesh().unreferenced_nodes().tolist() == []
    assert quad_mesh(coordinates=np.zeros((6, 3))).unreferenced_nodes().tolist() == [4, 5]


def test_field_series_must_be_3d_and_finite():
    with pytest.raises(ValueError):
        FieldSeries(name="u", source_name="u", quantity=Quantity.LENGTH,
                    location=Location.NODE, values=np.zeros((2, 4)))
    with pytest.raises(ValueError, match="non-finite"):
        FieldSeries(name="u", source_name="u", quantity=Quantity.LENGTH,
                    location=Location.NODE, values=np.full((1, 4, 3), np.inf))


# ------------------------------------------------------------------ adapter
def write_case(root, run="Run1", times=(0, 10, 20, 100), thickness=True, features=None,
               extra_point=None):
    d = root / "CURATED_DATA_VTP" / "TRAINING_DATA"
    d.mkdir(parents=True, exist_ok=True)
    pts = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0]], float)
    m = pv.PolyData(pts, faces=np.array([4, 0, 1, 4, 3, 3, 1, 2, 5]))  # one quad + one tri
    for t in times:
        m.point_data[f"displacement_t{t:.3f}"] = np.full((6, 3), -t / 10.0)
        m.cell_data[f"cell_stress_vm_t{t:.3f}"] = np.full(2, t / 1000.0)
        m.cell_data[f"cell_effective_plastic_strain_t{t:.3f}"] = np.full(2, t / 500.0)
    if thickness:
        m.point_data["thickness"] = np.array([2.2, 2.2, 0.0, 1.8, 1.8, 1.8])
    if extra_point:
        m.point_data[extra_point] = np.ones(6)
    m.save(d / f"{run}.vtp")
    fp = root / "CURATED_DATA_VTP" / "GLOBAL_FEATURES.json"
    feats = json.loads(fp.read_text()) if fp.exists() else {}
    feats[run] = features or {"thickness_scale": 1.5, "velocity_x": -5.0, "rwall_origin_y": 10.0}
    fp.write_text(json.dumps(feats))
    return d / f"{run}.vtp"


def test_load_maps_names_units_and_times(tmp_path):
    p = write_case(tmp_path)
    assert find_adapter(p) is BumperBeamVTPAdapter
    case = BumperBeamVTPAdapter(source_revision="rev").load(p)
    assert case.unit_system == KG_MM_MS
    np.testing.assert_array_equal(case.times, [0, 10, 20, 100])   # numeric, not lexical
    assert case.fields["displacement"].values.shape == (4, 6, 3)
    assert case.fields["displacement"].values[-1, 0, 0] == -10.0  # frame order follows time
    assert case.fields["von_mises_stress"].quantity is Quantity.STRESS
    assert case.fields["equivalent_plastic_strain"].location is Location.CELL
    assert case.mesh.n_cells == 2 and sorted(case.mesh.cell_types.tolist()) == [5, 9]
    assert case.design_parameters["impact_velocity_x"].quantity is Quantity.VELOCITY
    assert case.design_parameters["beam_shell_thickness"].quantity is Quantity.LENGTH
    assert case.design_parameters["pole_offset_y"].source_name == "rwall_origin_y"
    assert "velocity_x" not in case.design_parameters
    assert any("shell_thickness <= 0" in w for w in case.warnings)
    assert case.provenance.source_revision == "rev" and len(case.provenance.file_sha256) == 64


def test_unknown_arrays_and_parameters_are_kept_and_flagged(tmp_path):
    p = write_case(tmp_path, extra_point="mystery", features={"velocity_x": -5.0, "foo": 3})
    case = BumperBeamVTPAdapter().load(p)
    assert case.static_fields["mystery"].quantity is Quantity.UNKNOWN
    assert case.design_parameters["foo"].quantity is Quantity.UNKNOWN
    assert sum("UNKNOWN" in w for w in case.warnings) == 2


def test_missing_thickness_is_allowed(tmp_path):
    case = BumperBeamVTPAdapter().load(write_case(tmp_path, thickness=False))
    assert "shell_thickness" not in case.static_fields


def test_validate_source_reports_problems_instead_of_raising(tmp_path):
    p = write_case(tmp_path)
    a = BumperBeamVTPAdapter()
    assert a.validate_source(p) == []
    assert "not found" in a.validate_source(tmp_path / "nope.vtp")[0]
    fp = tmp_path / "CURATED_DATA_VTP" / "GLOBAL_FEATURES.json"
    fp.write_text(json.dumps({}))
    assert "no entry" in BumperBeamVTPAdapter().validate_source(p)[0]
    p.write_text("not xml")
    assert BumperBeamVTPAdapter().validate_source(p)


def test_list_cases(tmp_path):
    write_case(tmp_path, "Run1")
    write_case(tmp_path, "Run2")
    cases = list_cases(tmp_path / "CURATED_DATA_VTP")
    assert [c["case_id"] for c in cases] == ["Run1", "Run2"]
    assert {c["source_split"] for c in cases} == {"TRAINING_DATA"}