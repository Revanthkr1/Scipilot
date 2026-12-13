"""Fetch and inspect the interim bumper-beam benchmark ON KAGGLE (not locally).

Dataset: AIRBORNEPANDA/BumperBeamCrashExample (Hugging Face), pinned to a commit so
every session sees identical bytes. Only the curated VTP split (~0.54 GB) is fetched;
RAW_DATA (d3plot, ~15 GB) is skipped.

Outputs (in --out):
    data/...                 downloaded files
    manifest.json            path, size, sha256 and Hub verification status per file
    inspection_report.json   mesh/field/topology/parameter facts measured from the files

Nothing here infers units or physics; it only reports what the files contain.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import warnings
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

REPO_ID = "AIRBORNEPANDA/BumperBeamCrashExample"
# Commit observed 2026-11-10. Change deliberately, never implicitly.
REVISION = "78f1302fba4d75926c6fdd22d01d5133efc14742"
PATTERNS = ["CURATED_DATA_VTP/**", "README.md"]
# A per-timestep suffix such as "_t0.005", "_12" or "@3" (optionally in exponent form).
TIMESTEP_SUFFIX = re.compile(r"(_t?|@)\d+(\.\d+)?([eE][-+]?\d+)?$")


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def git_blob_sha1(path: Path) -> str:
    """Git object id of a file; the Hub reports this for small (non-LFS) files."""
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def in_scope(rfilename: str) -> bool:
    return rfilename == "README.md" or rfilename.startswith("CURATED_DATA_VTP/")


def verify(data_dir: Path, siblings) -> dict:
    """Compare every in-scope Hub file against the local copy. Never trusts silence."""
    files, mismatches, missing = [], [], []
    for s in sorted(siblings, key=lambda s: s.rfilename):
        if not in_scope(s.rfilename):
            continue
        p = data_dir / s.rfilename
        if not p.is_file():
            missing.append(s.rfilename)
            continue
        if s.lfs is not None:
            method, ok = "sha256", sha256(p) == s.lfs.sha256
        elif s.blob_id is not None:
            method, ok = "git_blob_sha1", git_blob_sha1(p) == s.blob_id
        else:
            method, ok = "none_available", None
        if ok is False:
            mismatches.append(s.rfilename)
        files.append({"path": s.rfilename, "bytes": p.stat().st_size,
                      "sha256": sha256(p), "verify_method": method, "verified": ok})

    return {
        "repo_id": REPO_ID, "revision": REVISION, "patterns": PATTERNS,
        "n_expected": len(files) + len(missing), "n_present": len(files),
        "n_verified": sum(f["verified"] is True for f in files),
        "n_unverifiable": sum(f["verified"] is None for f in files),
        "missing": missing, "checksum_mismatches": mismatches, "files": files,
    }


def fetch(out: Path) -> dict:
    from huggingface_hub import HfApi, snapshot_download

    data_dir = out / "data"
    snapshot_download(REPO_ID, repo_type="dataset", revision=REVISION,
                      allow_patterns=PATTERNS, local_dir=data_dir)
    info = HfApi().dataset_info(REPO_ID, revision=REVISION, files_metadata=True)
    manifest = verify(data_dir, info.siblings)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if manifest["missing"] or manifest["checksum_mismatches"]:
        raise RuntimeError(f"incomplete or corrupt download: {len(manifest['missing'])} missing, "
                           f"{len(manifest['checksum_mismatches'])} mismatched (see manifest.json)")
    return manifest


def array_summary(arr) -> dict:
    import numpy as np

    a = np.asarray(arr)
    summary = {"shape": list(a.shape), "dtype": str(a.dtype)}
    if a.dtype.kind in "fc":
        finite = np.isfinite(a)
        summary["n_nonfinite"] = int((~finite).sum())
    elif a.dtype.kind in "iub":
        finite = np.ones(a.shape, bool)
        summary["n_nonfinite"] = 0
    else:  # strings / objects: report shape and dtype only
        return summary
    if finite.any():
        summary["min"] = float(a[finite].min())
        summary["max"] = float(a[finite].max())
    return summary


def family_name(name: str) -> str:
    """Collapse per-timestep arrays (e.g. "displacement_t0.0050") into one family."""
    return TIMESTEP_SUFFIX.sub("", name) or name


def _families(names) -> dict:
    groups = defaultdict(list)
    for n in names:
        groups[family_name(n)].append(n)
    return {fam: {"n_members": len(m), "first": m[0], "last": m[-1]} for fam, m in groups.items()}


def _hash(*arrays) -> str:
    import numpy as np

    h = hashlib.sha1()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str((a.dtype, a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()[:12]


def inspect_vtp(path: Path, root: Path) -> tuple[dict, dict]:
    """Return (run summary, detailed array summary) for one VTP file."""
    import numpy as np
    import pyvista as pv

    # A corrupt file only *warns* in pyvista and yields an empty mesh; treat both as failures.
    # Other warnings (e.g. deprecations in a newer pyvista) are kept, not fatal.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mesh = pv.read(path)
    messages = [str(w.message) for w in caught]
    read_errors = [m for m in messages if "error" in m.lower()]
    if read_errors:
        raise ValueError(f"VTK reader error: {read_errors[0][:300]}")
    if mesh.n_points == 0:
        raise ValueError("file parsed but contains no points")
    cells = [np.asarray(getattr(mesh, attr)) for attr in ("verts", "lines", "faces", "strips")]
    # PolyData has no .celltypes; casting exposes VTK cell type ids (5=tri, 9=quad).
    cell_types = Counter(map(int, mesh.cast_to_unstructured_grid().celltypes))
    run = {
        "split": path.parent.name, "file": path.relative_to(root).as_posix(),
        "mesh_class": type(mesh).__name__,
        "n_points": int(mesh.n_points), "n_cells": int(mesh.n_cells),
        "cell_types": {str(k): v for k, v in sorted(cell_types.items())},
        "bounds": [float(b) for b in mesh.bounds],
        # Connectivity and coordinates are hashed separately: same topology with
        # different geometry is a different situation from different topology.
        "connectivity_hash": _hash(*cells),
        "points_hash": _hash(np.asarray(mesh.points)),
        "point_arrays": list(mesh.point_data.keys()),
        "cell_arrays": list(mesh.cell_data.keys()),
        "field_arrays": list(mesh.field_data.keys()),
        "read_warnings": messages,
    }
    detail = {
        "file": run["file"],
        "point_families": _families(run["point_arrays"]),
        "cell_families": _families(run["cell_arrays"]),
        "point_data": {k: array_summary(mesh.point_data[k]) for k in run["point_arrays"]},
        "cell_data": {k: array_summary(mesh.cell_data[k]) for k in run["cell_arrays"]},
        "field_data": {k: array_summary(mesh.field_data[k]) for k in run["field_arrays"]},
    }
    return run, detail


def inspect(out: Path, max_files: int | None = None) -> dict:
    data_dir = out / "data"
    vtps = sorted(p for p in data_dir.rglob("*.vtp") if ".cache" not in p.parts)[:max_files]
    if not vtps:
        raise FileNotFoundError(f"no .vtp files under {data_dir}; run without --skip-fetch")

    runs, errors, example = {}, {}, None
    for path in vtps:
        try:
            run, detail = inspect_vtp(path, data_dir)
        except Exception as exc:  # noqa: BLE001 - keep going, but record every failure
            errors[path.stem] = f"{type(exc).__name__}: {exc}"
            continue
        if path.stem in runs:
            errors[path.stem] = f"duplicate run id (also {runs[path.stem]['file']})"
        runs[path.stem] = run
        example = example or detail

    def tally(key):
        return dict(Counter(r[key] for r in runs.values()))

    report = {
        "n_vtp_found": len(vtps), "n_vtp_inspected": len(runs), "errors": errors,
        "split_counts": tally("split"),
        "mesh_classes": tally("mesh_class"),
        "n_points_values": tally("n_points"),
        # >1 value means runs differ: graph construction must then be per-run.
        "distinct_connectivity": tally("connectivity_hash"),
        "distinct_reference_points": tally("points_hash"),
        "distinct_point_array_sets": len({tuple(r["point_arrays"]) for r in runs.values()}),
        "example_file_detail": example,
        "runs": runs,
    }

    gf_path = next((p for p in data_dir.rglob("GLOBAL_FEATURES.json")
                    if ".cache" not in p.parts), None)
    if gf_path is None:
        report["global_features"] = "GLOBAL_FEATURES.json not found"
    else:
        gf = json.loads(gf_path.read_text())
        report["global_features_type"] = type(gf).__name__
        report["global_features_sample"] = (dict(list(gf.items())[:2]) if isinstance(gf, dict)
                                            else gf[:2] if isinstance(gf, list) else gf)
        report["parameter_ranges_by_split"] = parameter_ranges(gf, runs)

    (out / "inspection_report.json").write_text(json.dumps(report, indent=2))
    return report


def parameter_ranges(gf, runs: dict) -> dict:
    """Per-split min/max of every numeric global feature, to see interp vs extrap."""
    if not isinstance(gf, dict):
        return {"note": "GLOBAL_FEATURES.json is not keyed by run; inspect manually"}
    ranges: dict = defaultdict(dict)
    unmatched = sorted(k for k in gf if k not in runs)
    for run_id, feats in gf.items():
        if run_id not in runs or not isinstance(feats, dict):
            continue
        split = runs[run_id]["split"]
        for k, v in feats.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            lo, hi = ranges[split].get(k, (v, v))
            ranges[split][k] = (min(lo, v), max(hi, v))
    return {
        "ranges": {s: {k: list(v) for k, v in d.items()} for s, d in ranges.items()},
        "unmatched_feature_ids": unmatched,
        "runs_without_features": sorted(set(runs) - set(gf)),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("/kaggle/working/bumperbeam"))
    ap.add_argument("--skip-fetch", action="store_true", help="re-inspect existing files")
    ap.add_argument("--max-files", type=int, default=None)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    if not args.skip_fetch:
        m = fetch(args.out)
        print(f"files expected={m['n_expected']} present={m['n_present']} "
              f"verified={m['n_verified']} unverifiable={m['n_unverifiable']} "
              f"mismatched={len(m['checksum_mismatches'])}")
    rep = inspect(args.out, args.max_files)
    keys = ("n_vtp_found", "n_vtp_inspected", "errors", "split_counts", "mesh_classes",
            "n_points_values", "distinct_connectivity", "distinct_reference_points",
            "distinct_point_array_sets")
    print(json.dumps({k: rep[k] for k in keys}, indent=2))
    ex = rep["example_file_detail"] or {}
    print("point array families:", json.dumps(ex.get("point_families"), indent=1))
    print("cell array families:", json.dumps(ex.get("cell_families"), indent=1))
    print(f"full report: {args.out / 'inspection_report.json'}")


if __name__ == "__main__":
    main()