"""Case shards: one storage format for every crash dataset SciPilot trains on.

Real-life picture: a warehouse of labelled boxes. Each box (shard) holds a few dozen
simulation runs; a printed inventory (manifest.json) says what is in every box, which split
each run belongs to, the units, and the licence. Training opens one box at a time, so a
1.4 TB dataset never has to fit on a 21 GB disk.

Layout of a dataset folder:
    manifest.json                       dataset, licence, units, fields, splits, shard list
    shard_00000.zarr/                   Zarr v3 group
        meshes/<mesh_id>/coords         (N, 3) float32        shared by every case on that mesh
        meshes/<mesh_id>/cells          (C, 4) int32          -1 pads triangles
        meshes/<mesh_id>/cell_part      (C,)  int32
        cases/<case_id>/times           (T,)  float64
        cases/<case_id>/fields/<name>   (T, N, k) encoded     chunked one frame per chunk
        cases/<case_id>/curves/<name>   (L, 2) float64        e.g. force vs displacement
        cases/<case_id> attrs           params, kpis, mesh_id, split, field codecs, sha256

Field codecs (chosen per field; the writer refuses if the round-trip error exceeds the limit):
    f32  float32, exact for float32 input
    f16  float16, relative error ~5e-4 (fine for stresses and strains, not for big displacements)
    q16  int16 linear quantisation per last-axis component: value = offset + scale * q;
         error <= scale / 2. -32768 marks NaN (padding frames). Same size as f16.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

SCHEMA_VERSION = "0.1.0"
Q_NAN = -32768
Q_MAX = 32767


@dataclass
class DatasetInfo:
    name: str
    version: str
    source: str                    # where the raw data came from (URL + revision)
    licence: str                   # SPDX-like, e.g. "CC-BY-NC-4.0"
    commercial_use: bool
    units: dict                    # e.g. {"length": "mm", "time": "ms", "mass": "kg"}
    split_fingerprint: str | None = None
    notes: list[str] = field(default_factory=list)


@dataclass
class ShardCase:
    case_id: str
    split: str
    params: dict = field(default_factory=dict)          # design parameters {name: float}
    times: np.ndarray | None = None                     # (T,)
    mesh_id: str | None = None
    fields: dict = field(default_factory=dict)          # {name: (T, N, k) array}
    kpis: dict = field(default_factory=dict)            # {name: float}
    curves: dict = field(default_factory=dict)          # {name: (L, 2) array}
    meta: dict = field(default_factory=dict)            # anything JSON-serialisable


# ---------------------------------------------------------------- codecs

def encode(x: np.ndarray, codec: str) -> tuple[np.ndarray, dict]:
    x = np.asarray(x)
    if codec == "f32":
        return x.astype(np.float32), {"codec": "f32"}
    if codec == "f16":
        if np.nanmax(np.abs(x)) > 65504:
            raise ValueError("value too large for float16")
        return x.astype(np.float16), {"codec": "f16"}
    if codec == "q16":
        flat = x.reshape(-1, x.shape[-1]).astype(np.float64)
        lo, hi = np.nanmin(flat, axis=0), np.nanmax(flat, axis=0)
        lo, hi = np.where(np.isfinite(lo), lo, 0.0), np.where(np.isfinite(hi), hi, 0.0)
        offset = (hi + lo) / 2
        scale = np.maximum((hi - lo) / (2 * Q_MAX), 1e-30)
        q = np.rint((flat - offset) / scale)
        q = np.where(np.isnan(flat), Q_NAN, np.clip(q, -Q_MAX, Q_MAX)).astype(np.int16)
        return q.reshape(x.shape), {"codec": "q16", "offset": offset.tolist(), "scale": scale.tolist()}
    raise ValueError(f"unknown codec {codec!r}")


def decode(q: np.ndarray, spec: dict) -> np.ndarray:
    c = spec["codec"]
    if c in ("f32", "f16"):
        return np.asarray(q, np.float32)
    if c == "q16":
        q = np.asarray(q)
        x = np.asarray(spec["offset"]) + np.asarray(spec["scale"]) * q.astype(np.float64)
        return np.where(q == Q_NAN, np.nan, x).astype(np.float32)
    raise ValueError(f"unknown codec {c!r}")


def _max_error(x: np.ndarray, y: np.ndarray) -> float:
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if not np.array_equal(np.isnan(x), np.isnan(y)):
        return float("inf")
    d = np.abs(x - y)[~np.isnan(x)]
    return float(d.max()) if d.size else 0.0


def _sha(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str((a.dtype.str, a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- writing

def write_dataset(root, cases: Iterable[ShardCase], info: DatasetInfo, *, meshes: dict | None = None,
                  codecs: dict | None = None, cases_per_shard: int = 32, overwrite: bool = False) -> dict:
    """Write cases into shards and a manifest.

    meshes: {mesh_id: {"coords": (N,3), "cells": (C,4) int, "cell_part": (C,)}}
    codecs: {field_name: (codec, max_abs_error)}; fields not listed use ("f32", 0.0).
    Cases are consumed lazily, so a generator keeps memory to one shard.
    """
    import zarr

    root = Path(root)
    if (root / "manifest.json").exists() and not overwrite:
        raise FileExistsError(f"{root} already holds a dataset; pass overwrite=True")
    root.mkdir(parents=True, exist_ok=True)
    codecs = codecs or {}
    meshes = meshes or {}
    shards, field_info, seen, mesh_hash = [], {}, set(), {}
    for mid, m in meshes.items():
        mesh_hash[mid] = _sha(np.asarray(m["coords"], np.float32), np.asarray(m["cells"], np.int32))

    def flush(batch: list[ShardCase], k: int):
        name = f"shard_{k:05d}.zarr"
        g = zarr.open_group(root / name, mode="w")
        used = sorted({c.mesh_id for c in batch if c.mesh_id})
        for mid in used:
            if mid not in meshes:
                raise KeyError(f"case uses unknown mesh {mid!r}")
            m = meshes[mid]
            mg = g.require_group(f"meshes/{mid}")
            for key, dt in (("coords", np.float32), ("cells", np.int32), ("cell_part", np.int32)):
                if key in m:
                    a = np.asarray(m[key], dt)
                    mg.create_array(key, shape=a.shape, dtype=a.dtype)[...] = a
        entries = []
        for c in batch:
            cg = g.require_group(f"cases/{c.case_id}")
            specs, hashes = {}, []
            if c.times is not None:
                t = np.asarray(c.times, np.float64)
                cg.create_array("times", shape=t.shape, dtype=t.dtype)[...] = t
                hashes.append(t)
            for fname, x in sorted(c.fields.items()):            # sorted: hash order = read order
                x = np.asarray(x)
                codec, tol = codecs.get(fname, ("f32", 0.0))
                q, spec = encode(x, codec)
                err = _max_error(x.astype(np.float32) if codec == "f32" else x, decode(q, spec))
                if err > tol:
                    raise ValueError(f"{c.case_id}/{fname}: codec {codec} error {err:.3g} > limit {tol}")
                spec["max_abs_error"] = err
                chunks = (1,) + q.shape[1:] if q.ndim == 3 else q.shape      # one frame per chunk
                cg.create_array(f"fields/{fname}", shape=q.shape, dtype=q.dtype, chunks=chunks)[...] = q
                specs[fname] = spec
                hashes.append(q)
                fi = field_info.setdefault(fname, {"codec": codec, "limit": tol, "max_abs_error": 0.0,
                                                   "shape_tail": list(x.shape[2:]) if x.ndim > 2 else []})
                fi["max_abs_error"] = max(fi["max_abs_error"], err)
            for cname, xy in sorted(c.curves.items()):
                xy = np.asarray(xy, np.float64)
                cg.create_array(f"curves/{cname}", shape=xy.shape, dtype=xy.dtype)[...] = xy
                hashes.append(xy)
            digest = _sha(*hashes, np.frombuffer(json.dumps([c.params, c.kpis], sort_keys=True).encode(), np.uint8))
            cg.attrs.update({"case_id": c.case_id, "split": c.split, "params": c.params, "kpis": c.kpis,
                             "mesh_id": c.mesh_id, "field_specs": specs, "meta": c.meta, "sha256": digest})
            entries.append({"case_id": c.case_id, "split": c.split, "sha256": digest})
        shards.append({"path": name, "cases": entries,
                       "bytes": sum(p.stat().st_size for p in (root / name).rglob("*") if p.is_file())})

    batch, k = [], 0
    for c in cases:
        if c.case_id in seen:
            raise ValueError(f"duplicate case id {c.case_id}")
        if "/" in c.case_id:
            raise ValueError(f"case id may not contain '/': {c.case_id}")
        seen.add(c.case_id)
        batch.append(c)
        if len(batch) == cases_per_shard:
            flush(batch, k)
            batch, k = [], k + 1
    if batch:
        flush(batch, k)

    counts: dict[str, int] = {}
    for s in shards:
        for e in s["cases"]:
            counts[e["split"]] = counts.get(e["split"], 0) + 1
    manifest = {"schema_version": SCHEMA_VERSION, **info.__dict__, "fields": field_info,
                "meshes": mesh_hash, "n_cases": len(seen), "split_counts": counts, "shards": shards}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


# ---------------------------------------------------------------- reading

class ShardDataset:
    """Read side. Opens shards lazily; `iter_shards` gives one shard's cases at a time."""

    def __init__(self, root):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        if self.manifest["schema_version"].split(".")[0] != SCHEMA_VERSION.split(".")[0]:
            raise ValueError(f"schema {self.manifest['schema_version']} not readable by {SCHEMA_VERSION}")
        self._where = {e["case_id"]: s["path"] for s in self.manifest["shards"] for e in s["cases"]}
        self._split = {e["case_id"]: e["split"] for s in self.manifest["shards"] for e in s["cases"]}
        self._groups: dict = {}

    def case_ids(self, split: str | None = None) -> list[str]:
        return [c for c in self._where if split is None or self._split[c] == split]

    def _group(self, path: str):
        import zarr
        if path not in self._groups:
            self._groups[path] = zarr.open_group(self.root / path, mode="r")
        return self._groups[path]

    def mesh(self, mesh_id: str) -> dict:
        for s in self.manifest["shards"]:
            g = self._group(s["path"])
            if f"meshes/{mesh_id}" in g:
                mg = g[f"meshes/{mesh_id}"]
                return {k: mg[k][...] for k in mg.array_keys()}
        raise KeyError(mesh_id)

    def load(self, case_id: str, fields: list[str] | None = None, frames=None, verify: bool = False) -> ShardCase:
        g = self._group(self._where[case_id])
        cg = g[f"cases/{case_id}"]
        a = dict(cg.attrs)
        out = ShardCase(case_id=case_id, split=a["split"], params=a["params"], kpis=a["kpis"],
                        mesh_id=a["mesh_id"], meta=a.get("meta", {}))
        names = sorted(cg["fields"].array_keys()) if "fields" in cg else []
        raw = {}
        if "times" in cg:
            out.times = cg["times"][...]
        for n in names:
            if fields is not None and n not in fields:
                continue
            arr = cg[f"fields/{n}"]
            raw[n] = arr[...] if frames is None else arr[frames]
            out.fields[n] = decode(raw[n], a["field_specs"][n])
        if "curves" in cg:
            out.curves = {n: cg[f"curves/{n}"][...] for n in sorted(cg["curves"].array_keys())}
        if verify:
            if fields is not None or frames is not None:
                raise ValueError("verify needs the full case")
            hashes = ([out.times] if out.times is not None else []) + [raw[n] for n in names] + \
                     list(out.curves.values())
            digest = _sha(*hashes, np.frombuffer(json.dumps([out.params, out.kpis], sort_keys=True).encode(), np.uint8))
            if digest != a["sha256"]:
                raise ValueError(f"{case_id}: content hash {digest} != recorded {a['sha256']}")
        return out

    def iter_shards(self, split: str | None = None, **load_kw) -> Iterator[list[ShardCase]]:
        for s in self.manifest["shards"]:
            ids = [e["case_id"] for e in s["cases"] if split is None or e["split"] == split]
            if ids:
                yield [self.load(c, **load_kw) for c in ids]
