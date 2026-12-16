"""Week 7: score the 3-seed v0 ensemble on validation and, ONCE, on the four frozen test sets.

    python scripts/eval_ensemble_v0.py --confirm-test-once

Finds v0_s*_noret/best.pt under /kaggle/input (attached notebook outputs) and artifacts/runs.
Writes, in the harness format, next to the 10 Nov kNN and MeshGraphNet results:
  eval_v0.json            per-run field metrics for the ensemble and each member
  kpis_models_v0.json     predicted KPIs
  uncertainty_v0.json     coverage and worst-run flags for the ensemble (Gate 2 targets 7-8)
then runs the harness: reports/test_v0.md and reports/test_v0.json with the Gate 2 verdict.

The test sets decide Gate 2. Looking at them and then changing the model makes them
validation data, so the script refuses to run without --confirm-test-once.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from scipilot.core.paths import artifacts_dir, work_dir  # noqa: E402
from scipilot.data.shards import ShardDataset  # noqa: E402
from scipilot.eval import ensemble, harness  # noqa: E402
from scipilot.model.bumper import bumper_case, bumper_geometry  # noqa: E402
from scipilot.model.train_v0 import predict_case  # noqa: E402
from scipilot.model.v0 import CrashModelV0, GeometryTensors, ModelConfig  # noqa: E402
from scipilot.validation.crash_metrics import bumper_kpis  # noqa: E402
from scipilot.validation.field_metrics import case_metrics  # noqa: E402

SETS = harness.TEST_SETS


def find_checkpoints(pattern: str = "_noret") -> list[Path]:
    found = {}
    for root in ("/kaggle/input", str(artifacts_dir() / "runs")):
        for d, _, files in os.walk(root, followlinks=True):
            name = os.path.basename(d)
            if "best.pt" in files and name.startswith("v0_s") and name.endswith(pattern):
                found.setdefault(name, Path(d) / "best.pt")             # first hit per run name
    return [found[k] for k in sorted(found)]


def load_model(path: Path, dev) -> tuple[str, CrashModelV0]:
    ck = torch.load(path, map_location=dev, weights_only=False)
    if ck.get("retrieval"):
        raise SystemExit(f"{path} was trained with retrieval; the ensemble uses the no-retrieval design")
    m = CrashModelV0(ModelConfig(**ck["config"]))
    m.load_state_dict(ck["model"])
    m.t_max = ck.get("t_max", 100.0)
    return path.parent.name, m.to(dev).eval()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm-test-once", action="store_true")
    ap.add_argument("--models", nargs="*", help="best.pt paths (default: search)")
    ap.add_argument("--shards", default=None)
    ap.add_argument("--splits", default=str(ROOT / "splits" / "bumperbeam_v0.1.json"))
    ap.add_argument("--baseline", default=str(ROOT / "results" / "bumperbeam_v1_2026-11-10"),
                    help="10 Nov results (kNN, MeshGraphNets) to report next to v0; '' to skip")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    if not a.confirm_test_once:
        raise SystemExit("This scores the frozen test sets, which decide Gate 2. Rerun with --confirm-test-once.")
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    paths = [Path(p) for p in a.models] if a.models else find_checkpoints()
    if len(paths) < 2:
        raise SystemExit(f"need at least 2 checkpoints, found {[str(p) for p in paths]}")
    members = [load_model(p, dev) for p in paths]
    print("members:", [(n, str(p)) for (n, _), p in zip(members, paths)], flush=True)

    ds = ShardDataset(a.shards or work_dir() / "shards" / "bumperbeam_v1")
    frozen = harness.load_frozen_splits(a.splits)
    if ds.manifest["split_fingerprint"] != frozen["fingerprint"]:
        raise SystemExit("shards were written with another split")
    gz = np.load(artifacts_dir() / "graph_bumperbeam_v1.npz")
    geo, meta = bumper_geometry(ds, gz)
    G = GeometryTensors(geo, dev)
    valid = geo.patch_of >= 0
    rigid = geo.rigid_groups[0]
    structural = valid.copy()
    structural[rigid] = False
    mass = meta["rigid_body"]["mass"]

    per_case = {n: {s: {} for s in SETS} for n, _ in members}
    per_case["v0_ensemble"] = {s: {} for s in SETS}
    pred_kpi, truth_kpi, rat, run_err, run_spread = {k: {} for k in per_case}, {}, {s: [] for s in SETS}, {}, {}
    for s in SETS:
        for cid in frozen["members"][s]:
            c = bumper_case(ds.load(cid), geo.coords)
            fm = c.times > 0
            preds = [predict_case(m, G, c, dev) for _, m in members]
            mean, spread = ensemble.member_stats(preds)
            for (n, _), p in zip(members, preds):
                per_case[n][s][cid] = case_metrics(p, c.U, valid, fm)
                pred_kpi[n][cid] = bumper_kpis(p, c.times, rigid, structural, mass, c.v0)
            per_case["v0_ensemble"][s][cid] = case_metrics(mean, c.U, valid, fm)
            pred_kpi["v0_ensemble"][cid] = bumper_kpis(mean, c.times, rigid, structural, mass, c.v0)
            truth_kpi[cid] = bumper_kpis(c.U, c.times, rigid, structural, mass, c.v0)
            rat[s].append(ensemble.ratios(mean, spread, c.U, valid, fm))
            if s != "val":
                run_err[cid] = per_case["v0_ensemble"][s][cid]["mean_position_error"]
                run_spread[cid] = float(spread[fm][:, valid].mean())
        print(f"{s}: {len(frozen['members'][s])} runs, ensemble "
              f"{np.mean([v['mean_position_error'] for v in per_case['v0_ensemble'][s].values()]):.3f} mm", flush=True)

    c90 = ensemble.calibrate(rat["val"])
    cov = ensemble.coverage([r for s in SETS if s != "val" for r in rat[s]], c90)
    flags = ensemble.worst_run_flags(run_err, run_spread)
    unc = {"v0_ensemble": {"coverage": cov, "sigma_flags_worst": flags["value"], "calibration_c90": c90,
                           "coverage_per_set": {s: ensemble.coverage(rat[s], c90) for s in SETS if s != "val"},
                           "worst_run_flags": flags}}
    print(f"uncertainty: c90 {c90:.2f} (val), test coverage {cov:.3f}, worst-run flags {flags['value']:.2f}", flush=True)

    out = Path(a.out) if a.out else work_dir() / "eval_v0"
    out.mkdir(parents=True, exist_ok=True)
    fp = frozen["fingerprint"]
    (out / "eval_v0.json").write_text(json.dumps({"split_fingerprint": fp, "per_case": per_case,
                                                  "members": [str(p) for p in paths]}))
    (out / "kpis_models_v0.json").write_text(json.dumps({"split_fingerprint": fp, "pred_kpi": pred_kpi}))
    (out / "uncertainty_v0.json").write_text(json.dumps(unc, indent=1))
    (out / "kpis_truth_v1.json").write_text(json.dumps(truth_kpi))
    if a.baseline:
        b = Path(a.baseline)
        saved = json.loads((b / "kpis_truth_v1.json").read_text())
        diff = max(abs(saved[r][k] - truth_kpi[r][k]) for r in truth_kpi for k in ("max_crush_mm", "energy_absorbed_J"))
        print(f"truth KPIs vs 10 Nov file: max difference {diff:.2e}", flush=True)
        for f in ("eval_mgn_v1.json", "kpis_models_v1.json"):
            shutil.copy(b / f, out / f)
    args = ["--results", str(out), "--splits", a.splits, "--out", str(ROOT / "reports" / "test_v0.md"),
            "--json", str(ROOT / "reports" / "test_v0.json"), "--title", "Model v0 on the frozen test sets"]
    if a.baseline:
        args += ["--ref-model", "knn_k2"]
    rc = harness.main(args)
    rep = json.loads((ROOT / "reports" / "test_v0.json").read_text())
    g = rep["gate2"]["v0_ensemble"]
    print(f"\nGATE 2: {'PASS' if g['passed'] else 'FAIL'} ({g['met']}/8 targets)")
    for t, r in g["targets"].items():
        print(f"  {t:20s} {'met' if r['met'] else 'NOT met'}  {r['value']}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
