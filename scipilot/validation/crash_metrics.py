"""Crashworthiness KPIs derived from nodal displacement histories.

Unit system kg-mm-ms (read from the deck): displacement mm, time ms, velocity
mm/ms = m/s, energy kg*(mm/ms)^2 = J. Only quantities that follow from
displacement are computed. Frames are 10 ms apart, so velocities are averages
over each interval (exact at the interval midpoint for constant acceleration),
not instantaneous values, and no acceleration pulse is derived: a crash pulse
needs kHz sampling and SAE J211 / ISO 6487 filtering. Kinetic energy counts the
rigid-body mass only; the structure's own mass is not included.
"""
from __future__ import annotations

import numpy as np


def rigid_body_motion(U: np.ndarray, times: np.ndarray, members) -> dict:
    """Rigid-body displacement (T, 3) and interval-average velocity (T-1, 3) at interval midpoints."""
    members = np.asarray(members)
    if members.size == 0:
        raise ValueError("rigid body has no member nodes")
    x = U[:, members].mean(axis=1)                              # all members move together (checked earlier)
    dt = np.diff(np.asarray(times, float))
    if np.any(dt <= 0):
        raise ValueError("times must be strictly increasing")
    v = np.diff(x, axis=0) / dt[:, None]
    return {"x": x, "v": v, "t_mid": 0.5 * (times[1:] + times[:-1])}


def crush_history(U: np.ndarray, members, structural_mask, direction: np.ndarray) -> np.ndarray:
    """(T,) largest shortening of any structural node relative to the rigid body, along `direction`.

    `direction` is the unit vector of travel. A node that is stopped by the pole while the rigid
    body keeps moving shortens the distance between them: that shortening is the crush.
    """
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    rb = U[:, np.asarray(members)].mean(axis=1)                   # (T, 3)
    rel = (U[:, np.asarray(structural_mask, bool)] - rb[:, None]) @ d   # node motion relative to rigid body
    return np.maximum((-rel).max(axis=1), 0.0)


def bumper_kpis(U, times, members, structural_mask, mass_kg: float, v0) -> dict:
    """KPIs for one run. U (T, N, 3) mm, times (T,) ms, v0 initial rigid-body velocity (3,) mm/ms."""
    v0 = np.asarray(v0, float)
    speed0 = float(np.linalg.norm(v0))
    if speed0 == 0:
        raise ValueError("initial velocity must be non-zero to define the travel direction")
    d = v0 / speed0
    rb = rigid_body_motion(U, times, members)
    travel = rb["x"] @ d                                          # (T,) along the travel direction
    v_dir = rb["v"] @ d                                           # (T-1,)
    crush = crush_history(U, members, structural_mask, d)
    stopped = np.where(v_dir <= 0)[0]
    ke0 = 0.5 * mass_kg * speed0 ** 2
    ke_end = 0.5 * mass_kg * float(np.sum(rb["v"][-1] ** 2))
    return {
        "max_crush_mm": float(crush.max()),
        "time_of_max_crush_ms": float(times[int(crush.argmax())]),
        "rigid_body_max_travel_mm": float(travel.max()),
        "rigid_body_final_speed_m_s": float(v_dir[-1]),          # signed: negative means rebound
        "rebound_speed_m_s": float(max(0.0, -v_dir.min())),
        "time_to_stop_ms": float(rb["t_mid"][stopped[0]]) if stopped.size else float("nan"),
        "initial_kinetic_energy_J": ke0,
        "energy_absorbed_J": ke0 - ke_end,                       # rigid-body kinetic energy lost by the last interval
        "crush_history_mm": crush.tolist(),
        "rigid_body_speed_history_m_s": v_dir.tolist(),
    }


SCALAR_KPIS = ["max_crush_mm", "rigid_body_max_travel_mm", "rigid_body_final_speed_m_s",
               "rebound_speed_m_s", "energy_absorbed_J"]


def kpi_errors(pred: dict, true: dict) -> dict:
    """{kpi: predicted - true} for the scalar KPIs (relative error is misleading near zero, so absolute)."""
    return {k: pred[k] - true[k] for k in SCALAR_KPIS}


def ranking_agreement(pred_values, true_values, tol: float = 0.0) -> dict:
    """Fraction of design pairs ordered the same way by prediction and truth.

    Pairs whose true difference is within `tol` are skipped: neither order is meaningful.
    This is the question a design engineer asks: does the surrogate pick the better design?
    """
    p, t = np.asarray(pred_values, float), np.asarray(true_values, float)
    agree = total = 0
    for i in range(len(t)):
        for j in range(i + 1, len(t)):
            if abs(t[i] - t[j]) <= tol:
                continue
            total += 1
            agree += np.sign(p[i] - p[j]) == np.sign(t[i] - t[j])
    return {"agreement": agree / total if total else float("nan"), "pairs": total}