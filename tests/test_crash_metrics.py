"""Crash KPIs on hand-computable motions."""
import numpy as np
import pytest

from scipilot.validation.crash_metrics import (bumper_kpis, crush_history, kpi_errors, ranking_agreement,
                                               rigid_body_motion)

T = np.arange(0, 110, 10.0)                       # ms
V0 = np.array([-5.0, 0, 0])                        # mm/ms = m/s, travelling in -x


def motion(a):
    """3 nodes: 0 and 1 rigid body under constant deceleration a (mm/ms^2), 2 stopped at the pole."""
    U = np.zeros((len(T), 3, 3))
    U[:, 0, 0] = U[:, 1, 0] = V0[0] * T + 0.5 * a * T ** 2
    return U


def test_interval_velocity_is_exact_at_midpoint_for_constant_deceleration():
    a = 0.04
    rb = rigid_body_motion(motion(a), T, [0, 1])
    np.testing.assert_allclose(rb["v"][:, 0], V0[0] + a * rb["t_mid"])


def test_kpis_for_a_mass_that_stops_and_rebounds():
    a = 0.08                                      # stops at t = 5 / 0.08 = 62.5 ms, then moves back
    U = motion(a)
    k = bumper_kpis(U, T, [0, 1], [False, False, True], mass_kg=500.0, v0=V0)
    travel = 5.0 ** 2 / (2 * a)                   # v0^2 / 2a = 156.25 mm at the stop
    assert k["initial_kinetic_energy_J"] == pytest.approx(0.5 * 500 * 25)         # 6250 J
    assert k["rigid_body_max_travel_mm"] <= travel + 1e-9                         # sampled frames bracket the peak
    assert k["rigid_body_max_travel_mm"] == pytest.approx(-(V0[0] * 60 + 0.5 * a * 60 ** 2))
    assert k["max_crush_mm"] == pytest.approx(k["rigid_body_max_travel_mm"])      # node 2 never moved
    assert k["time_to_stop_ms"] == 65.0                                           # first interval with v >= 0
    v_last = V0[0] + a * 95.0
    assert k["rigid_body_final_speed_m_s"] == pytest.approx(-v_last)              # negative = rebound
    assert k["rebound_speed_m_s"] == pytest.approx(v_last)
    assert k["energy_absorbed_J"] == pytest.approx(6250 - 0.5 * 500 * v_last ** 2)


def test_no_crush_when_everything_moves_together():
    U = motion(0.0)
    U[:, 2, 0] = U[:, 0, 0]
    assert np.all(crush_history(U, [0, 1], [False, False, True], V0) == 0)
    k = bumper_kpis(U, T, [0, 1], [False, False, True], 500.0, V0)
    assert np.isnan(k["time_to_stop_ms"]) and k["energy_absorbed_J"] == pytest.approx(0, abs=1e-9)


def test_errors_and_ranking():
    a = bumper_kpis(motion(0.08), T, [0, 1], [False, False, True], 500.0, V0)
    b = bumper_kpis(motion(0.05), T, [0, 1], [False, False, True], 500.0, V0)
    assert kpi_errors(a, a)["max_crush_mm"] == 0
    assert kpi_errors(b, a)["max_crush_mm"] > 0                                   # softer stop crushes more
    r = ranking_agreement([1, 2, 3], [10, 20, 30])
    assert r == {"agreement": 1.0, "pairs": 3}
    assert ranking_agreement([3, 2, 1], [10, 20, 30])["agreement"] == 0.0
    assert ranking_agreement([1, 2], [5.0, 5.05], tol=0.1)["pairs"] == 0


def test_input_checks():
    with pytest.raises(ValueError):
        rigid_body_motion(motion(0.0), T, [])
    with pytest.raises(ValueError):
        bumper_kpis(motion(0.0), T, [0, 1], [False, False, True], 500.0, [0, 0, 0])