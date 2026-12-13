"""Read OpenRadioss / OpenCourant time histories and engine logs; run the solver QA gate.

Inputs (both written by every run):
  <run>T01.csv   from th_to_csv: "time", then global energies, then one column per TH
                 variable, headed "TH <KIND> <id> <name> var <n>" with no variable name.
  <run>_0001.out engine log: the cycle table (energy error %, mass error, added mass),
                 elapsed time and NORMAL TERMINATION.

Naming: for DEF requests, the variables of each TH group come in the documented order
(Altair Radioss reference: /TH/RWALL, /TH/INTER, /TH/SECTIO, /TH/RBODY, /TH/ACCEL).
Forces of RWALL, INTER, SECTIO and RBODY are stored in T01 as IMPULSES (documented for
RWALL; checked for this deck by momentum: x-momentum change 2926.0 N*s = minus the wall
impulse FNX + FTX). In kg-mm-ms units an impulse is in N*s and its time derivative in kN.

QA gate (execution plan, Milestone 3): normal termination; |energy error| < 5 %;
hourglass energy < 10 % of internal energy; added mass < 2 % of total mass.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DEF_VARIABLES = {
    "RWALL": ["FNX", "FNY", "FNZ", "FTX", "FTY", "FTZ"],
    "INTER": ["FNX", "FNY", "FNZ", "FTX", "FTY", "FTZ"],
    "SECTIO": ["FNX", "FNY", "FNZ", "FTX", "FTY", "FTZ", "M1", "M2", "M3"],
    "RBODY": ["FX", "FY", "FZ", "MX", "MY", "MZ", "RX", "RY", "RZ"],
    "ACCEL": ["AX", "AY", "AZ"],
}
IMPULSE_KINDS = {"RWALL", "INTER", "SECTIO", "RBODY"}
IMPULSE_VARS = {"FNX", "FNY", "FNZ", "FTX", "FTY", "FTZ", "FX", "FY", "FZ", "MX", "MY", "MZ", "M1", "M2", "M3"}
_TH_COL = re.compile(r"^TH\s+(\w+)\s+(\d+)\s+(.*?)\s+var\s+(\d+)$")
QA_LIMITS = {"energy_error_pct": 5.0, "hourglass_over_internal_pct": 10.0, "added_mass_pct": 2.0}


def _snake(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_") or "unnamed"


@dataclass
class THGroup:
    kind: str
    obj_id: int
    name: str
    variables: dict = field(default_factory=dict)       # {var: (T,) array}
    named: bool = True                                   # False if the column count did not match DEF


@dataclass
class TimeHistory:
    times_ms: np.ndarray
    globals: dict                                        # {snake_case name: (T,) array}
    groups: list
    source: str = ""

    def group(self, kind: str, obj_id: int) -> THGroup:
        hits = [g for g in self.groups if g.kind == kind and g.obj_id == obj_id]
        if len(hits) != 1:
            raise KeyError(f"TH {kind} {obj_id}: {len(hits)} groups")
        return hits[0]

    def force_kN(self, kind: str, obj_id: int, var: str) -> np.ndarray:
        """Force from a stored impulse: d(impulse in N*s)/d(time in ms) = kN."""
        if kind not in IMPULSE_KINDS or var not in IMPULSE_VARS:
            raise ValueError(f"{kind}/{var} is not stored as an impulse")
        return np.gradient(self.group(kind, obj_id).variables[var], self.times_ms)


def read_th_csv(path) -> TimeHistory:
    path = Path(path)
    with path.open(newline="") as f:
        rows = list(csv.reader(f))
    head = [h.strip() for h in rows[0]]
    data = np.array([[float(v) for v in r] for r in rows[1:] if r], dtype=np.float64)
    if head[0].lower() != "time":
        raise ValueError(f"first column must be time, got {head[0]!r}")
    if data.shape[1] != len(head):
        raise ValueError(f"{len(head)} headers but {data.shape[1]} columns")
    glob, groups, order = {}, {}, []
    for j, h in enumerate(head[1:], start=1):
        m = _TH_COL.match(h)
        if m is None:
            key = _snake(h) if h != "NO NAME" else f"no_name_col{j}"
            if key in glob:
                key = f"{key}_col{j}"
            glob[key] = data[:, j]
            continue
        kind, oid, name = m[1], int(m[2]), m[3].strip()
        k = (kind, oid)
        if k not in groups:
            groups[k] = THGroup(kind, oid, name)
            order.append(k)
        groups[k].variables[f"var{m[4]}"] = data[:, j]
    for k in order:
        g = groups[k]
        names = DEF_VARIABLES.get(g.kind)
        if names and len(names) == len(g.variables):
            g.variables = dict(zip(names, g.variables.values()))
        else:
            g.named = False
    return TimeHistory(times_ms=data[:, 0], globals=glob, groups=[groups[k] for k in order], source=path.name)


# ---------------------------------------------------------------- engine log

_CYCLE_ROW = re.compile(r"^\s*(\d+)\s+([-+.\dE]+)\s+([-+.\dE]+)\s+(\w+)\s+(\d+)\s+([-+.\d]+)%\s+(.*)$")


def read_engine_out(path) -> dict:
    """Cycle table and run summary from <run>_0001.out."""
    text = Path(path).read_text(errors="replace")
    rows = []
    for line in text.splitlines():
        m = _CYCLE_ROW.match(line)
        if not m:
            continue
        rest = m[7].split()
        if len(rest) < 7:
            continue
        try:
            vals = [float(x) for x in rest[:7]]
        except ValueError:
            continue
        rows.append({"cycle": int(m[1]), "time": float(m[2]), "dt": float(m[3]), "element": f"{m[4]} {m[5]}",
                     "energy_error_pct": float(m[6]), "internal_energy": vals[0], "kinetic_energy": vals[1],
                     "rotational_energy": vals[2], "external_work": vals[3], "mass_error": vals[4],
                     "total_mass": vals[5], "added_mass": vals[6]})
    elapsed = re.search(r"ELAPSED TIME\s*=\s*([\d.]+)\s*s", text)
    cycles = re.search(r"TOTAL NUMBER OF CYCLES\s*:\s*(\d+)", text)
    return {"rows": rows, "normal_termination": "NORMAL TERMINATION" in text,
            "elapsed_s": float(elapsed[1]) if elapsed else None, "cycles": int(cycles[1]) if cycles else None}


def qa_gate(th: TimeHistory, out: dict, limits: dict | None = None) -> dict:
    lim = {**QA_LIMITS, **(limits or {})}
    rows = out["rows"]
    if not rows:
        raise ValueError("engine log has no cycle table")
    ie = th.globals["internal_energy"]
    hg = th.globals.get("hourglass_energy", np.zeros_like(ie))
    hg_ratio = float(np.max(np.where(ie > 1e-9 * max(ie.max(), 1.0), hg / np.maximum(ie, 1e-300), 0.0)) * 100)
    values = {
        "normal_termination": out["normal_termination"],
        "energy_error_pct": float(max(abs(r["energy_error_pct"]) for r in rows)),
        "hourglass_over_internal_pct": hg_ratio,
        "added_mass_pct": float(max(r["added_mass"] / r["total_mass"] * 100 for r in rows)),
    }
    checks = {"normal_termination": values["normal_termination"]}
    checks.update({k: values[k] <= lim[k] for k in QA_LIMITS})
    return {"values": values, "limits": lim, "checks": checks, "passed": all(checks.values())}
