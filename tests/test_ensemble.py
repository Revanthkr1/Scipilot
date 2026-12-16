"""Ensemble uncertainty: spread, calibration on val, coverage and worst-run flags."""
import numpy as np
import pytest

from scipilot.eval import ensemble


def test_member_stats():
    a, b = np.zeros((2, 3, 3)), np.zeros((2, 3, 3))
    b[..., 0] = 2.0
    mean, s = ensemble.member_stats([a, b])
    assert np.allclose(mean[..., 0], 1.0) and np.allclose(s, np.sqrt(2.0))   # std ddof=1 of {0, 2}
    with pytest.raises(ValueError):
        ensemble.member_stats([a])


def test_calibrated_coverage_is_about_ninety_percent_on_similar_data():
    rng = np.random.default_rng(0)
    val = [np.abs(rng.normal(0, 2.0, 5000))]
    test = [np.abs(rng.normal(0, 2.0, 5000))]
    c = ensemble.calibrate(val)
    assert 0.88 < ensemble.coverage(test, c) < 0.92


def test_ratios_use_masks():
    truth, mean = np.zeros((2, 4, 3)), np.zeros((2, 4, 3))
    mean[1, :, 0] = 3.0
    spread = np.full((2, 4), 1.5)
    r = ensemble.ratios(mean, spread, truth, [True, True, False, True], [False, True])
    assert r.shape == (3,) and np.allclose(r, 2.0)


def test_worst_run_flags():
    err = {f"r{i}": float(i) for i in range(10)}                # r9 worst
    spread = {f"r{i}": float(i) for i in range(10)}
    f = ensemble.worst_run_flags(err, spread)
    assert f["worst_runs"] == ["r9"] and f["value"] == 1.0 and len(f["top_spread_runs"]) == 2
    spread = {f"r{i}": float(-i) for i in range(10)}            # spread inversely ordered
    assert ensemble.worst_run_flags(err, spread)["value"] == 0.0
