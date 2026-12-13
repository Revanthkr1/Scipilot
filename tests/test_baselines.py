"""Packing, metrics and baselines on small synthetic arrays (not crash data)."""
import numpy as np
import pytest

from scipilot.core.units import KG_MM_MS, Quantity
from scipilot.physics_ai.baselines import MeanField, ParamKNN, ZeroMotion
from scipilot.preprocessing.packing import pack_cases
from scipilot.schemas.crash_case import (CrashCase, DesignParameter, FieldSeries, Location, Mesh,
                                         Provenance)
from scipilot.validation.field_metrics import aggregate, case_metrics


def mesh():
    return Mesh(coordinates=np.zeros((4, 3)), cell_types=np.array([9]),
                cell_offsets=np.array([0, 4]), cell_connectivity=np.arange(4))


def case(cid, times, value, thick=1.5):
    u = np.full((len(times), 4, 3), value, float)
    return CrashCase(
        case_id=cid, unit_system=KG_MM_MS, mesh=mesh(), times=np.array(times, float),
        fields={"displacement": FieldSeries(name="displacement", source_name="d",
                                            quantity=Quantity.LENGTH, location=Location.NODE, values=u)},
        design_parameters={"t": DesignParameter(value=thick, quantity=Quantity.LENGTH, source_name="t")},
        provenance=Provenance(source_dataset="toy", source_file="x", file_sha256="0" * 64,
                              adapter="test", adapter_version="0", unit_source="test"))


def test_pack_uses_common_horizon_and_reports_drops():
    p = pack_cases([case("A", [0, 10, 20], 1.0), case("B", [0, 10, 20, 30], 2.0)])
    assert p["times"].tolist() == [0, 10, 20]
    assert p["values"].shape == (2, 3, 4, 3) and p["values"].dtype == np.float32
    assert p["dropped_frames"] == {"B": [30.0]}
    assert p["param_names"] == ["t"] and p["params"].shape == (2, 1)
    assert pack_cases([case("A", [0, 10, 20], 1.0)], t_max=10)["times"].tolist() == [0, 10]


def test_pack_refuses_different_meshes():
    b = case("B", [0, 10], 1.0)
    b.mesh.coordinates[0, 0] = 9.0
    with pytest.raises(ValueError, match="mesh differs"):
        pack_cases([case("A", [0, 10], 1.0), b])


def test_case_metrics_known_values():
    true = np.zeros((2, 3, 3)); true[1] = [3.0, 4.0, 0.0]        # |u| = 5 at t1
    pred = np.zeros_like(true)
    m = case_metrics(pred, true, frame_mask=[False, True])
    assert m["mean_position_error"] == pytest.approx(5.0)
    assert m["rmse"] == pytest.approx(np.sqrt(25 / 3))
    assert m["relative_l2"] == pytest.approx(1.0)
    assert case_metrics(true, true, frame_mask=[False, True])["relative_l2"] == 0.0
    # masking a node removes it from every metric
    pred2 = pred.copy(); pred2[1, 2] = [3.0, 4.0, 0.0]
    m2 = case_metrics(pred2, true, node_mask=[True, True, False], frame_mask=[False, True])
    assert m2["relative_l2"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        case_metrics(pred[:1], true)


def test_aggregate():
    a = {"rmse": 1, "mean_position_error": 2, "max_position_error": 3, "relative_l2": 0.1,
         "position_error_per_frame": [0, 2]}
    b = {**a, "rmse": 3, "position_error_per_frame": [0, 4]}
    s = aggregate({"A": a, "B": b})
    assert s["rmse"]["mean"] == 2 and s["n_cases"] == 2 and s["position_error_per_frame"] == [0, 3]


def test_baselines():
    params = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])        # 2nd parameter constant
    fields = np.stack([np.full((2, 4, 3), v) for v in (10.0, 20.0, 30.0)])
    assert ZeroMotion().fit(params, fields).predict(params[:1]).shape == (1, 2, 4, 3)
    np.testing.assert_allclose(MeanField().fit(params, fields).predict(params[:2]), 20.0)
    knn = ParamKNN(k=1).fit(params, fields)
    np.testing.assert_allclose(knn.predict(np.array([[2.1, 0.0]])), 20.0, rtol=1e-6)
    knn2 = ParamKNN(k=2).fit(params, fields)
    np.testing.assert_allclose(knn2.predict(np.array([[1.5, 5.0]])), 15.0, rtol=1e-6)  # midway, equal weights
    np.testing.assert_allclose(knn2.predict(params[1:2]), 20.0, rtol=1e-5)             # exact hit dominates
    with pytest.raises(ValueError):
        ParamKNN(k=5).fit(params, fields)