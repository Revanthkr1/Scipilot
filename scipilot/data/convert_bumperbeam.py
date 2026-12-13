"""Bumper-beam VTPs -> shard cases (one shared mesh, frames 0-100 ms, KPIs attached)."""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np

from scipilot.data.shards import DatasetInfo, ShardCase

MESH_ID = "bumperbeam_v1"
SOURCE = "https://huggingface.co/datasets/AIRBORNEPANDA/BumperBeamCrashExample@78f1302fba4d75926c6fdd22d01d5133efc14742"
CODECS = {
    "displacement": ("q16", 0.01),          # mm; worst rounding ~0.002 mm on this data
    "equivalent_plastic_strain": ("q16", 1e-4),
    "von_mises_stress": ("q16", 0.1),        # source units; a Pa/MPa mix-up would trip this limit
}
INFO = DatasetInfo(
    name="bumperbeam", version="v1", source=SOURCE, licence="CC-BY-NC-4.0", commercial_use=False,
    units={"length": "mm", "time": "ms", "mass": "kg", "displacement": "mm", "stress": "as in source VTP"},
    split_fingerprint="6a8843168e18c9a6",
    notes=["Generator deck by Altair, CC BY-NC 4.0: non-commercial use only.",
           "Frames after 100 ms dropped (Run194 and Run203 have an extra 110 ms frame).",
           "KPIs computed by scipilot.validation.crash_metrics on the source displacements (kpis_truth_v1.json)."])


def padded_cells(offsets: np.ndarray, conn: np.ndarray, width: int = 4) -> np.ndarray:
    n = np.diff(offsets)
    if n.max() > width:
        raise ValueError(f"a cell has {n.max()} nodes, more than {width}")
    out = np.full((len(n), width), -1, np.int32)
    for k in range(1, width + 1):
        rows = np.where(n == k)[0]
        if rows.size:
            out[rows, :k] = conn[offsets[rows][:, None] + np.arange(k)]
    return out


def bumper_cases(vtp_root, assignment: dict, kpis: dict | None = None, t_max: float = 100.0,
                 meshes_out: dict | None = None) -> Iterator[ShardCase]:
    from scipilot.ingestion.bumperbeam_vtp import BumperBeamVTPAdapter, list_cases

    adapter = BumperBeamVTPAdapter(source_revision=SOURCE.split("@")[1])
    ref = None
    for entry in list_cases(Path(vtp_root)):
        c = adapter.load(entry["path"])
        if ref is None:
            ref = c.mesh
            if meshes_out is not None:
                meshes_out[MESH_ID] = {"coords": ref.coordinates.astype(np.float32),
                                       "cells": padded_cells(ref.cell_offsets, ref.cell_connectivity)}
        elif not (np.array_equal(c.mesh.coordinates, ref.coordinates)
                  and np.array_equal(c.mesh.cell_connectivity, ref.cell_connectivity)):
            raise ValueError(f"{c.case_id}: mesh differs from the first run")
        keep = c.times <= t_max
        fields = {name: f.values[keep] for name, f in c.fields.items()}
        fields.update({name: s.values[None] for name, s in c.static_fields.items()})
        locations = {name: f.location.value for name, f in c.fields.items()}
        locations.update({name: s.location.value for name, s in c.static_fields.items()})
        k = (kpis or {}).get(c.case_id, {})
        yield ShardCase(
            case_id=c.case_id, split=assignment[c.case_id],
            params={n: p.value for n, p in c.design_parameters.items()},
            times=c.times[keep], mesh_id=MESH_ID, fields=fields,
            kpis={n: v for n, v in k.items() if isinstance(v, (int, float))},
            curves={"crush_history_mm": np.c_[c.times[keep][:len(k["crush_history_mm"])], k["crush_history_mm"]]}
            if "crush_history_mm" in k else {},
            meta={"field_locations": locations, "source_split": entry["source_split"],
                  "source_file_sha256": c.provenance.file_sha256, "dropped_times_ms": c.times[~keep].tolist()})
