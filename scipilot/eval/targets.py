"""Gate 2 targets from the execution plan (model v0, Milestone 2).

Pass rule: at least 6 of the 8 targets, and both the ranking and the rigid-travel
targets must be met. Field targets are the mean over runs of the mean node position
error (mm). Uncertainty targets need predicted sigma from an ensemble; a single model
reports them as not available (value None), which counts as not met.
"""
from __future__ import annotations

GATE2 = [
    {"id": "field_val", "label": "val field error ≤ 3.3 mm", "set": "val", "max": 3.3},
    {"id": "field_interp", "label": "interp field error ≤ 4.0 mm", "set": "test_interp", "max": 4.0},
    {"id": "field_thickness", "label": "thickness extrap field error ≤ 8.0 mm", "set": "test_extrap_thickness", "max": 8.0},
    {"id": "field_pole", "label": "pole extrap field error ≤ 8.5 mm", "set": "test_extrap_pole", "max": 8.5},
    {"id": "ranking", "label": "val KPI ranking ≥ 0.85 (worst of 3 KPIs)", "min": 0.85},
    {"id": "rigid_travel", "label": "val rigid-travel MAE ≤ 5 mm", "max": 5.0},
    {"id": "coverage", "label": "90% interval coverage 80–95%", "range": (0.80, 0.95)},
    {"id": "sigma_flags_worst", "label": "worst 10% runs in top 20% σ ≥ 60%", "min": 0.60},
]
REQUIRED = ("ranking", "rigid_travel")
NEEDED = 6


def _met(t: dict, v) -> bool:
    if v is None:
        return False
    if "max" in t:
        return v <= t["max"]
    if "min" in t:
        return v >= t["min"]
    lo, hi = t["range"]
    return lo <= v <= hi


def gate_check(field: dict, kpi: dict, uncertainty: dict | None = None) -> dict:
    """field: {set: aggregate}; kpi: {set: kpi_scores}; uncertainty: {"coverage", "sigma_flags_worst"}."""
    unc = uncertainty or {}
    vals = {}
    for t in GATE2:
        if t["id"].startswith("field_"):
            vals[t["id"]] = field[t["set"]]["mean_position_error"]["mean"] if t["set"] in field else None
    val_kpi = kpi.get("val")
    vals["ranking"] = (min(val_kpi[k]["ranking"]["agreement"]
                           for k in ("max_crush_mm", "rigid_body_max_travel_mm", "energy_absorbed_J"))
                       if val_kpi else None)
    vals["rigid_travel"] = val_kpi["rigid_body_max_travel_mm"]["mae"] if val_kpi else None
    vals["coverage"] = unc.get("coverage")
    vals["sigma_flags_worst"] = unc.get("sigma_flags_worst")
    targets = {t["id"]: {"value": vals[t["id"]], "met": _met(t, vals[t["id"]])} for t in GATE2}
    met = sum(r["met"] for r in targets.values())
    return {"targets": targets, "met": met,
            "passed": met >= NEEDED and all(targets[r]["met"] for r in REQUIRED)}
