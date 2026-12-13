"""Zenodo crash-box dataset (record 22025565): 96 thin-walled tubes, energy and displacement curves.

File layout (Dataset.xlsx, one sheet, long format, one row per simulation per time):
    simulation_ID, shape_type (0-5), dim_1, dim_2, corner_radius (empty for types 2 and 3),
    thickness, timestamp, energy, displacement
6 cross-section types x 16 wall thicknesses (1.0-2.5 mm). Times run 0-150 on a 2-unit grid.

Two extra rows per simulation sit off the grid and are NOT gaps: the row with an empty
energy holds the exact displacement peak (time, value); the row with an empty displacement
holds the exact energy peak. We keep grid rows as curves and use the event rows for peaks.

Known source issue: in simulation 78 the displacement event row (148.5 at t=72.95) is far below
the curve (~160.7 at t=72); the reader detects such rows, uses the curve maximum and records a
warning in the case meta.

Units are not stated in the file. Assumed ms, J, mm (consistent: E/D gives ~30 kN mean
crush force for a 110 mm tube). The shape-type codes are not named in the file; they stay
numeric. Licence: CC BY 4.0 (record page).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from scipilot.data.shards import DatasetInfo, ShardCase

SOURCE = "https://zenodo.org/records/22025565 (Dataset.xlsx)"
COLUMNS = ["simulation_ID", "shape_type", "dim_1", "dim_2", "corner_radius", "thickness",
           "timestamp", "energy", "displacement"]
ROUND_TOL = 0.01
PARAMS = ["shape_type", "dim_1", "dim_2", "corner_radius", "thickness"]
INFO = DatasetInfo(
    name="zenodo_crashbox", version="22025565", source=SOURCE, licence="CC-BY-4.0", commercial_use=True,
    units={"time": "ms (assumed)", "energy": "J (assumed)", "displacement": "mm (assumed)", "force": "kN (J/mm)"},
    notes=["KPI-only dataset: curves and scalars, no mesh or fields.",
           "Units are not stated in the file; ms, J and mm are assumed.",
           "shape_type codes 0-5 are not named in the file.",
           "corner_radius is absent (NaN in the file) for shape types 2 and 3; such cases omit the parameter."])


def _rows(path: Path) -> list[dict]:
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    if len(wb.worksheets) != 1:
        raise ValueError(f"expected one sheet, found {wb.sheetnames}")
    it = wb.worksheets[0].iter_rows(values_only=True)
    head = [str(h).strip() if h is not None else "" for h in next(it)]
    if head[:len(COLUMNS)] != COLUMNS:
        raise ValueError(f"unexpected columns {head}")
    return [dict(zip(COLUMNS, r[:len(COLUMNS)])) for r in it if r and r[0] is not None]


def _f(v) -> float:
    return float("nan") if v is None else float(v)


def read_zenodo_crashbox(path, assignment: dict | None = None) -> list[ShardCase]:
    by_sim: dict[int, list[dict]] = {}
    for r in _rows(Path(path)):
        by_sim.setdefault(int(r["simulation_ID"]), []).append(r)
    cases = []
    for sid in sorted(by_sim):
        rows = sorted(by_sim[sid], key=lambda r: r["timestamp"])
        geo = {k: {_f(r[k]) for r in rows} for k in PARAMS}
        for k, vals in geo.items():
            if len({"nan" if np.isnan(v) else v for v in vals}) != 1:
                raise ValueError(f"simulation {sid}: {k} changes over time: {vals}")
        params = {k: next(iter(v)) for k, v in geo.items() if not np.isnan(next(iter(v)))}
        t = np.array([_f(r["timestamp"]) for r in rows])
        e = np.array([_f(r["energy"]) for r in rows])
        d = np.array([_f(r["displacement"]) for r in rows])
        grid = ~np.isnan(e) & ~np.isnan(d)
        d_event, e_event = np.isnan(e) & ~np.isnan(d), np.isnan(d) & ~np.isnan(e)
        if (~grid & ~d_event & ~e_event).any():
            raise ValueError(f"simulation {sid}: rows with neither energy nor displacement")
        tg, eg, dg = t[grid], e[grid], d[grid]
        if tg[0] != 0 or eg[0] != 0 or dg[0] != 0:
            raise ValueError(f"simulation {sid}: curves must start at zero")
        # exact peaks from the event rows, but only where they agree with the curve (within
        # ROUND_TOL, the file's 2-decimal rounding); otherwise use the grid maximum and warn.
        warnings = []

        def peak(values, event, name):
            g_max, g_t = values[grid].max(), t[grid][values[grid].argmax()]
            if not event.any():
                return g_max, g_t
            v, tv = values[event].max(), t[event][values[event].argmax()]
            if v < g_max - ROUND_TOL:
                warnings.append(f"{name} event row ({v:.4g} at t={tv:g}) is below the curve maximum "
                                f"({g_max:.4g} at t={g_t:g}); used the curve maximum")
                return g_max, g_t
            return max(v, g_max), tv

        dmax, t_dmax = peak(d, d_event, "displacement")
        emax, t_emax = peak(e, e_event, "energy")
        e_at_dmax = float(np.interp(t_dmax, tg, eg))
        kpis = {
            "max_displacement_mm": float(dmax), "time_of_max_displacement_ms": float(t_dmax),
            "max_energy_J": float(emax), "time_of_max_energy_ms": float(t_emax),
            "final_displacement_mm": float(dg[-1]), "final_energy_J": float(eg[-1]),
            "rebound_mm": float(dmax - dg[-1]),
            "mean_crush_force_kN": e_at_dmax / float(dmax),
        }
        cid = f"zc{sid:03d}"
        cases.append(ShardCase(
            case_id=cid, split=(assignment or {}).get(cid, "unassigned"), params=params, kpis=kpis,
            curves={"energy_vs_time": np.c_[tg, eg], "displacement_vs_time": np.c_[tg, dg]},
            meta={"simulation_ID": sid, "n_grid_points": int(grid.sum()), "warnings": warnings,
                  "event_rows": {"displacement_peak": bool(d_event.any()), "energy_peak": bool(e_event.any())}}))
    return cases
