"""Canonical crash-case representation (schema v0.1).

One CrashCase = one simulation run, independent of solver and file format.
Arrays are numpy and kept at source precision; downcasting belongs to preprocessing.
Validation is strict: anything inconsistent raises instead of being silently fixed.
"""
from __future__ import annotations

from enum import Enum

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from scipilot.core.units import Quantity, UnitSystem

SCHEMA_VERSION = "0.1.0"


class Location(str, Enum):
    NODE = "node"
    CELL = "cell"


class _ArrayModel(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")


def _require_finite(name: str, a: np.ndarray) -> None:
    if a.dtype.kind in "fc" and not np.isfinite(a).all():
        raise ValueError(f"{name} contains {int((~np.isfinite(a)).sum())} non-finite values")


class Provenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_dataset: str
    source_revision: str | None = None
    source_file: str
    file_sha256: str
    adapter: str
    adapter_version: str
    licence: str | None = None
    unit_source: str  # where the unit system was established, e.g. a deck card
    notes: list[str] = Field(default_factory=list)


class Mesh(_ArrayModel):
    """Reference (undeformed) configuration and topology, VTK cell conventions."""

    coordinates: np.ndarray        # (N, 3) float
    cell_types: np.ndarray         # (C,) VTK cell type ids, e.g. 5 = triangle, 9 = quad
    cell_offsets: np.ndarray       # (C + 1,) start of each cell in cell_connectivity
    cell_connectivity: np.ndarray  # (sum of nodes per cell,) 0-based node indices
    node_ids: np.ndarray | None = None  # solver node ids, when the source has them
    part_ids: np.ndarray | None = None  # (C,) part id per cell, when the source has them

    @field_validator("coordinates")
    @classmethod
    def _coords(cls, a: np.ndarray) -> np.ndarray:
        if a.ndim != 2 or a.shape[1] != 3 or a.dtype.kind != "f":
            raise ValueError(f"coordinates must be float (N, 3), got {a.dtype} {a.shape}")
        _require_finite("coordinates", a)
        return a

    @model_validator(mode="after")
    def _topology(self) -> "Mesh":
        n, c = len(self.coordinates), len(self.cell_types)
        off, conn = self.cell_offsets, self.cell_connectivity
        if off.ndim != 1 or len(off) != c + 1 or off[0] != 0 or off[-1] != len(conn):
            raise ValueError("cell_offsets must have length C+1, start at 0, end at len(connectivity)")
        if np.any(np.diff(off) <= 0):
            raise ValueError("every cell must have at least one node (offsets strictly increasing)")
        if conn.dtype.kind not in "iu":
            raise ValueError(f"cell_connectivity must be integer, got {conn.dtype}")
        if len(conn) and (conn.min() < 0 or conn.max() >= n):
            raise ValueError(f"cell_connectivity references nodes outside [0, {n})")
        if self.node_ids is not None and (len(self.node_ids) != n
                                          or len(np.unique(self.node_ids)) != n):
            raise ValueError("node_ids must be unique and one per node")
        if self.part_ids is not None and len(self.part_ids) != c:
            raise ValueError("part_ids must have one entry per cell")
        return self

    @property
    def n_nodes(self) -> int:
        return len(self.coordinates)

    @property
    def n_cells(self) -> int:
        return len(self.cell_types)

    def count(self, location: Location) -> int:
        return self.n_nodes if location is Location.NODE else self.n_cells

    def unreferenced_nodes(self) -> np.ndarray:
        """Indices of nodes that no cell uses."""
        return np.setdiff1d(np.arange(self.n_nodes), self.cell_connectivity)


class StaticField(_ArrayModel):
    """A field that does not change in time (e.g. shell thickness)."""

    name: str
    source_name: str
    quantity: Quantity
    location: Location
    values: np.ndarray  # (n, k)

    @field_validator("values")
    @classmethod
    def _values(cls, a: np.ndarray) -> np.ndarray:
        if a.ndim != 2:
            raise ValueError(f"static field values must be (n, k), got {a.shape}")
        _require_finite("values", a)
        return a


class FieldSeries(_ArrayModel):
    """A time-dependent field sampled at CrashCase.times."""

    name: str
    source_name: str
    quantity: Quantity
    location: Location
    values: np.ndarray  # (T, n, k)

    @field_validator("values")
    @classmethod
    def _values(cls, a: np.ndarray) -> np.ndarray:
        if a.ndim != 3:
            raise ValueError(f"field series values must be (T, n, k), got {a.shape}")
        _require_finite("values", a)
        return a


class DesignParameter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: float
    quantity: Quantity
    source_name: str


class CrashCase(_ArrayModel):
    schema_version: str = SCHEMA_VERSION
    case_id: str
    unit_system: UnitSystem
    mesh: Mesh
    times: np.ndarray  # (T,) strictly increasing, in unit_system time units
    fields: dict[str, FieldSeries]
    static_fields: dict[str, StaticField] = Field(default_factory=dict)
    design_parameters: dict[str, DesignParameter] = Field(default_factory=dict)
    provenance: Provenance
    warnings: list[str] = Field(default_factory=list)

    @field_validator("times")
    @classmethod
    def _times(cls, t: np.ndarray) -> np.ndarray:
        if t.ndim != 1 or len(t) == 0:
            raise ValueError("times must be a non-empty 1-D array")
        _require_finite("times", t)
        if np.any(np.diff(t) <= 0):
            raise ValueError("times must be strictly increasing")
        return t

    @model_validator(mode="after")
    def _consistent(self) -> "CrashCase":
        for key, f in self.fields.items():
            if key != f.name:
                raise ValueError(f"fields key {key!r} != field name {f.name!r}")
            want = (len(self.times), self.mesh.count(f.location))
            if f.values.shape[:2] != want:
                raise ValueError(f"field {key!r} has shape {f.values.shape}, expected {want} + (k,)")
        for key, f in self.static_fields.items():
            if key != f.name:
                raise ValueError(f"static_fields key {key!r} != field name {f.name!r}")
            if f.values.shape[0] != self.mesh.count(f.location):
                raise ValueError(f"static field {key!r} has {f.values.shape[0]} rows, "
                                 f"expected {self.mesh.count(f.location)}")
        return self

    def summary(self) -> dict:
        return {
            "case_id": self.case_id, "schema_version": self.schema_version,
            "units": self.unit_system.label, "n_nodes": self.mesh.n_nodes,
            "n_cells": self.mesh.n_cells, "n_times": len(self.times),
            "t_range": [float(self.times[0]), float(self.times[-1])],
            "fields": {k: [f.quantity.value, f.location.value, list(f.values.shape)]
                       for k, f in self.fields.items()},
            "static_fields": {k: [f.quantity.value, f.location.value, list(f.values.shape)]
                              for k, f in self.static_fields.items()},
            "design_parameters": {k: [p.value, p.quantity.value]
                                  for k, p in self.design_parameters.items()},
            "warnings": self.warnings,
        }