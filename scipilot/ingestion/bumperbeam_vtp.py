"""Adapter for the curated VTP files of AIRBORNEPANDA/BumperBeamCrashExample.

Facts this adapter relies on, and where they come from:
- Units kg-mm-ms: /BEGIN card of the generator deck Bumper_Beam_AP_meshed_0000.rad.
- Frame times in ms: engine deck /RUN 100 ms with /ANIM/DT every 10 ms; array
  suffixes "_t0.000" ... "_t100.000" match that.
- Design parameters: CURATED_DATA_VTP/GLOBAL_FEATURES.json, keyed by run id.
Anything not in this list (unknown arrays or parameters) is kept but marked UNKNOWN.
"""
from __future__ import annotations

import json
import re
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

from scipilot.core.units import KG_MM_MS, Quantity
from scipilot.ingestion.base_adapter import CrashDataAdapter, file_sha256, register
from scipilot.schemas.crash_case import (CrashCase, DesignParameter, FieldSeries, Location,
                                         Mesh, Provenance, StaticField)

DATASET = "AIRBORNEPANDA/BumperBeamCrashExample"
LICENCE = ("Generator deck: CC BY-NC 4.0 (Altair Engineering, 2022). "
           "Dataset card: no licence declared. Non-commercial research use only.")
UNIT_SOURCE = "/BEGIN card (kg mm ms) of Bumper_Beam_AP_meshed_0000.rad"

# source array family -> (canonical name, quantity, location)
SERIES_MAP = {
    "displacement": ("displacement", Quantity.LENGTH, Location.NODE),
    "cell_stress_vm": ("von_mises_stress", Quantity.STRESS, Location.CELL),
    "cell_effective_plastic_strain": ("equivalent_plastic_strain", Quantity.STRAIN, Location.CELL),
}
STATIC_MAP = {"thickness": ("shell_thickness", Quantity.LENGTH, Location.NODE)}
# GLOBAL_FEATURES name -> (canonical name, quantity).
# "thickness_scale" is misnamed: radioss_generate_d3plot_dataset.py writes it as the
# absolute thickness (mm) of /PROP/SHELL 2 and 7, sampled U(1.2, 2.0). Pole offset is
# sampled U(-500, 500) mm. Impact velocity is fixed by /INIVEL.
PARAMETER_MAP = {
    "thickness_scale": ("beam_shell_thickness", Quantity.LENGTH),
    "velocity_x": ("impact_velocity_x", Quantity.VELOCITY),
    "rwall_origin_y": ("pole_offset_y", Quantity.LENGTH),
}
TIME_ARRAY = re.compile(r"^(?P<family>.+)_t(?P<time>\d+(?:\.\d+)?)$")


def read_vtp(path: Path):
    """pyvista only warns on a corrupt file and returns an empty mesh; make that fatal."""
    import pyvista as pv

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mesh = pv.read(path)
    errors = [str(w.message) for w in caught if "error" in str(w.message).lower()]
    if errors:
        raise ValueError(f"VTK reader error in {path.name}: {errors[0][:300]}")
    if mesh.n_points == 0:
        raise ValueError(f"{path.name} parsed but contains no points")
    return mesh


def _features_path(path: Path) -> Path:
    return path.parent.parent / "GLOBAL_FEATURES.json"


def list_cases(curated_root: Path) -> list[dict]:
    """All runs under CURATED_DATA_VTP, with the split folder the author put them in."""
    return [{"case_id": p.stem, "source_split": p.parent.name, "path": p}
            for p in sorted(Path(curated_root).glob("*/*.vtp"))]


@register
class BumperBeamVTPAdapter(CrashDataAdapter):
    name = "bumperbeam_vtp"
    version = "0.1.0"

    def __init__(self, source_revision: str | None = None) -> None:
        self.source_revision = source_revision
        self._features: dict[Path, dict] = {}

    @classmethod
    def identify(cls, path: Path) -> bool:
        path = Path(path)
        return path.suffix.lower() == ".vtp" and _features_path(path).is_file()

    def _all_features(self, path: Path) -> dict:
        fp = _features_path(path)
        if fp not in self._features:
            self._features[fp] = json.loads(fp.read_text())
        return self._features[fp]

    def validate_source(self, path: Path) -> list[str]:
        path = Path(path)
        if not path.is_file():
            return [f"file not found: {path}"]
        if not self.identify(path):
            return [f"not a bumper-beam curated VTP (no GLOBAL_FEATURES.json next to {path.parent})"]
        try:
            self.load(path)
        except Exception as exc:  # noqa: BLE001 - report every reason, do not raise
            return [f"{type(exc).__name__}: {exc}"]
        return []

    def inspect_metadata(self, path: Path) -> dict:
        path = Path(path)
        mesh = read_vtp(path)
        return {
            "case_id": path.stem, "n_points": int(mesh.n_points), "n_cells": int(mesh.n_cells),
            "point_arrays": list(mesh.point_data.keys()),
            "cell_arrays": list(mesh.cell_data.keys()),
            "design_parameters": self._all_features(path).get(path.stem),
        }

    def load(self, path: Path) -> CrashCase:
        path = Path(path)
        vtp = read_vtp(path)
        case_warnings: list[str] = []

        ug = vtp.cast_to_unstructured_grid()
        mesh = Mesh(
            coordinates=np.asarray(vtp.points, dtype=np.float64),
            cell_types=np.asarray(ug.celltypes, dtype=np.int64),
            # pyvista >= 0.49 renamed .offset to .cell_offsets; support both
            cell_offsets=np.asarray(ug.cell_offsets if hasattr(ug, "cell_offsets") else ug.offset,
                                    dtype=np.int64),
            cell_connectivity=np.asarray(ug.cell_connectivity, dtype=np.int64),
        )

        # Group "<family>_t<time>" arrays; anything without a time suffix is static.
        series: dict[tuple[str, Location], dict[float, str]] = defaultdict(dict)
        statics: list[tuple[str, Location]] = []
        for location, data in ((Location.NODE, vtp.point_data), (Location.CELL, vtp.cell_data)):
            for name in data.keys():
                m = TIME_ARRAY.match(name)
                if m:
                    series[(m["family"], location)][float(m["time"])] = name
                else:
                    statics.append((name, location))

        if not series:
            raise ValueError("no time-dependent arrays found")
        time_sets = {key: tuple(sorted(v)) for key, v in series.items()}
        reference = next(iter(time_sets.values()))
        if any(ts != reference for ts in time_sets.values()):
            raise ValueError(f"families are sampled at different times: {time_sets}")
        times = np.array(reference, dtype=np.float64)  # numeric sort: t100 after t90

        fields = {}
        for (family, location), by_time in series.items():
            canonical, quantity, expected_loc = SERIES_MAP.get(
                family, (family, Quantity.UNKNOWN, location))
            if expected_loc is not location:
                raise ValueError(f"{family!r} found on {location.value}, expected {expected_loc.value}")
            if quantity is Quantity.UNKNOWN:
                case_warnings.append(f"unrecognised time series {family!r} kept as UNKNOWN quantity")
            data = vtp.point_data if location is Location.NODE else vtp.cell_data
            frames = [np.asarray(data[by_time[t]]) for t in reference]
            values = np.stack([f.reshape(len(f), -1) for f in frames])
            fields[canonical] = FieldSeries(name=canonical, source_name=family,
                                            quantity=quantity, location=location, values=values)
        if "displacement" not in fields:
            raise ValueError("no displacement time series: required for every crash case")

        static_fields = {}
        for name, location in statics:
            canonical, quantity, expected_loc = STATIC_MAP.get(name, (name, Quantity.UNKNOWN, location))
            if expected_loc is not location:
                raise ValueError(f"{name!r} found on {location.value}, expected {expected_loc.value}")
            if quantity is Quantity.UNKNOWN:
                case_warnings.append(f"unrecognised static array {name!r} kept as UNKNOWN quantity")
            data = vtp.point_data if location is Location.NODE else vtp.cell_data
            values = np.asarray(data[name])
            static_fields[canonical] = StaticField(
                name=canonical, source_name=name, quantity=quantity, location=location,
                values=values.reshape(len(values), -1))

        orphans = mesh.unreferenced_nodes()
        if len(orphans):
            case_warnings.append(f"{len(orphans)} nodes are not used by any cell: {orphans[:10].tolist()}")
        if "shell_thickness" in static_fields:
            n_zero = int((static_fields["shell_thickness"].values <= 0).sum())
            if n_zero:
                case_warnings.append(f"{n_zero} nodes have shell_thickness <= 0")

        features = self._all_features(path)
        if path.stem not in features:
            raise ValueError(f"{path.stem} has no entry in GLOBAL_FEATURES.json")
        params = {}
        for key, value in features[path.stem].items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                case_warnings.append(f"non-numeric design parameter {key!r} skipped: {value!r}")
                continue
            canonical, quantity = PARAMETER_MAP.get(key, (key, Quantity.UNKNOWN))
            if quantity is Quantity.UNKNOWN:
                case_warnings.append(f"unrecognised design parameter {key!r} kept as UNKNOWN")
            params[canonical] = DesignParameter(value=float(value), quantity=quantity, source_name=key)

        case_warnings += [
            "no part ids in VTP: per-cell component membership unavailable",
            "no element-erosion flags in VTP, although the deck defines /FAIL/BIQUAD",
            "materials, contacts and boundary conditions are not in the VTP (deck only)",
        ]
        return CrashCase(
            case_id=path.stem, unit_system=KG_MM_MS, mesh=mesh, times=times,
            fields=fields, static_fields=static_fields, design_parameters=params,
            provenance=Provenance(
                source_dataset=DATASET, source_revision=self.source_revision,
                source_file=path.name, file_sha256=file_sha256(path),
                adapter=self.name, adapter_version=self.version,
                licence=LICENCE, unit_source=UNIT_SOURCE),
            warnings=case_warnings,
        )