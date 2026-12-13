"""Evaluation harness: statistics, frozen splits, and reproduction of the 10 Nov 2026 results."""
import json
from pathlib import Path

import numpy as np
import pytest

from scipilot.eval import harness
from scipilot.eval.stats import bootstrap_mean_ci, paired_comparison, sign_test
from scipilot.eval.targets import gate_check

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "bumperbeam_v1_2026-11-10"
SPLITS = ROOT / "splits" / "bumperbeam_v0.1.json"


# ---------------------------------------------------------------- stats

def test_sign_test_exact_values():
    assert sign_test([-1] + [1] * 14)["p_value"] == pytest.approx(2 * 16 / 2 ** 15)   # 1 of 15
    assert sign_test([-1] + [1] * 6)["p_value"] == pytest.approx(0.125)              # 1 of 7
    assert sign_test([-1, 1])["p_value"] == 1.0
    r = sign_test([-1, 0, 0, 1])
    assert (r["wins"], r["losses"], r["ties"], r["n"]) == (1, 1, 2, 2)
    assert sign_test([0, 0])["p_value"] == 1.0


def test_bootstrap_is_seeded_and_brackets_mean():
    d = np.random.default_rng(1).normal(2.0, 1.0, 20)
    a, b = bootstrap_mean_ci(d), bootstrap_mean_ci(d)
    assert a == b and a["low"] < a["mean"] < a["high"]
    with pytest.raises(ValueError):
        bootstrap_mean_ci([])


def test_paired_comparison_needs_same_runs():
    a = {"r1": {"mean_position_error": 1.0}, "r2": {"mean_position_error": 3.0}}
    b = {"r1": {"mean_position_error": 2.0}, "r2": {"mean_position_error": 2.0}}
    c = paired_comparison(a, b)
    assert (c["wins"], c["losses"]) == (1, 1) and c["diffs"] == [-1.0, 1.0]
    with pytest.raises(ValueError):
        paired_comparison(a, {"r1": b["r1"]})


# ---------------------------------------------------------------- splits

def test_frozen_split_fingerprint_and_counts():
    s = harness.load_frozen_splits(SPLITS)
    assert s["fingerprint"] == "6a8843168e18c9a6"
    assert s["counts"] == {"train": 83, "val": 15, "test_interp": 7, "test_extrap_thickness": 16, "test_extrap_pole": 10}
    th = s["parameter_ranges"]
    assert th["train"]["beam_shell_thickness"][1] < 1.92 <= th["test_extrap_thickness"]["beam_shell_thickness"][0]
    assert max(abs(v) for v in th["train"]["pole_offset_y"]) < 450


def test_edited_split_file_is_refused(tmp_path):
    s = json.loads(SPLITS.read_text())
    s["assignment"]["Run100"] = "train" if s["assignment"]["Run100"] != "train" else "val"
    p = tmp_path / "s.json"
    p.write_text(json.dumps(s))
    with pytest.raises(ValueError, match="edited"):
        harness.load_frozen_splits(p)


# ---------------------------------------------------------------- reproduction of 10 Nov

@pytest.fixture(scope="module")
def report():
    return harness.build_report(harness.load_bundle(RESULTS), harness.load_frozen_splits(SPLITS))


def test_aggregates_equal_notebook(report):
    assert harness.check_saved_aggregates(report, RESULTS) == []


def test_headline_numbers_reproduce(report):
    ref = json.loads((RESULTS / "reference_numbers.json").read_text())
    assert harness.check_reproduction(report, ref) == []


def test_reproduction_check_catches_a_change(report):
    ref = json.loads((RESULTS / "reference_numbers.json").read_text())
    ref["field_mean_position_error_mm"]["knn_k2"]["val"] += 0.02
    assert len(harness.check_reproduction(report, ref)) == 1


def test_gate2_status_of_baselines(report):
    g = report["gate2"]
    assert g["knn_k2"]["met"] == 4 and not g["knn_k2"]["passed"]
    assert g["scipilot_mgn"]["met"] == 0
    assert report["paired_vs_reference"]["scipilot_mgn"]["val"]["p_value"] < 0.001


def test_markdown_renders(report):
    md = harness.render_markdown(report, checks={"x": []})
    assert "| knn_k2 | 3.25 ± 2.08 |" in md and "**pass**" in md and "Gate 2" in md


def test_cli_returns_nonzero_on_mismatch(tmp_path):
    ref = json.loads((RESULTS / "reference_numbers.json").read_text())
    ref["kpi_mae"]["knn_k2"]["val"]["max_crush_mm"] = 99.0
    bad = tmp_path / "ref.json"
    bad.write_text(json.dumps(ref))
    args = ["--results", str(RESULTS), "--splits", str(SPLITS), "--out", str(tmp_path / "r.md")]
    assert harness.main(args) == 0
    assert harness.main(args + ["--reference", str(bad)]) == 1


# ---------------------------------------------------------------- new models from arrays

def test_per_case_from_arrays_and_gate():
    t = np.zeros((3, 4, 3))
    t[1:, :, 0] = 10.0
    p = t.copy()
    p[1:, :, 0] += 2.0
    pc = harness.per_case_from_arrays({"a": p}, {"a": t}, frame_mask=[False, True, True])
    assert pc["a"]["mean_position_error"] == pytest.approx(2.0)
    with pytest.raises(KeyError):
        harness.per_case_from_arrays({"b": p}, {"a": t})
    field = {s: {"mean_position_error": {"mean": 1.0}} for s in harness.TEST_SETS}
    kpi = {"val": {k: {"mae": 1.0, "ranking": {"agreement": 0.9}}
                   for k in ("max_crush_mm", "rigid_body_max_travel_mm", "energy_absorbed_J")}}
    g = gate_check(field, kpi)
    assert g["met"] == 6 and g["passed"]
    g = gate_check(field, kpi, {"coverage": 0.9, "sigma_flags_worst": 0.7})
    assert g["met"] == 8
    kpi["val"]["rigid_body_max_travel_mm"]["mae"] = 9.0
    assert not gate_check(field, kpi, {"coverage": 0.9, "sigma_flags_worst": 0.7})["passed"]   # required target


def test_neural_kpi_tolerance_but_knn_stays_tight(report):
    ref = json.loads((RESULTS / "reference_numbers.json").read_text())
    ref["kpi_mae"]["scipilot_mgn"]["val"]["max_crush_mm"] = report["kpi"]["scipilot_mgn"]["val"]["max_crush_mm"]["mae"] - 0.0105
    assert harness.check_reproduction(report, ref) == []                 # the 13 Dec Kaggle rerun case
    ref["kpi_mae"]["knn_k2"]["val"]["max_crush_mm"] = report["kpi"]["knn_k2"]["val"]["max_crush_mm"]["mae"] - 0.0105
    assert len(harness.check_reproduction(report, ref)) == 1             # kNN must still match to 0.01
