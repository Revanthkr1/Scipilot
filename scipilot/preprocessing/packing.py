"""Pack many CrashCases that share one mesh into dense arrays for training.

Only valid when every case has identical topology and reference coordinates (checked).
Frames outside the common horizon are dropped and reported, never silently.
"""
from __future__ import annotations

import numpy as np

from scipilot.schemas.crash_case import CrashCase


def pack_cases(cases: list[CrashCase], *, field: str = "displacement", t_max: float | None = None,
               dtype=np.float32) -> dict:
    if not cases:
        raise ValueError("no cases to pack")
    ref = cases[0]
    for c in cases[1:]:
        if not (np.array_equal(c.mesh.cell_connectivity, ref.mesh.cell_connectivity)
                and np.array_equal(c.mesh.coordinates, ref.mesh.coordinates)):
            raise ValueError(f"{c.case_id}: mesh differs from {ref.case_id}; cannot pack densely")

    common = set(ref.times.tolist())
    for c in cases[1:]:
        common &= set(c.times.tolist())
    times = np.array(sorted(t for t in common if t_max is None or t <= t_max))
    if len(times) == 0:
        raise ValueError("cases share no common frame times")

    dropped, values = {}, []
    for c in cases:
        keep = np.isin(c.times, times)
        if (~keep).any():
            dropped[c.case_id] = c.times[~keep].tolist()
        values.append(c.fields[field].values[keep].astype(dtype))

    names = sorted(ref.design_parameters)
    for c in cases:
        if sorted(c.design_parameters) != names:
            raise ValueError(f"{c.case_id}: design parameters {sorted(c.design_parameters)} != {names}")
    return {
        "case_ids": [c.case_id for c in cases],
        "times": times,
        "values": np.stack(values),                       # (R, T, n, k)
        "param_names": names,
        "params": np.array([[c.design_parameters[k].value for k in names] for c in cases]),
        "dropped_frames": dropped,
        "field": field,
    }