"""Score the kNN baseline and trained models from raw predictions, then write the harness report.

Runs on Kaggle (needs the bumper data and checkpoints under $SCIPILOT_WORK, default /kaggle/working):

    python scripts/eval_bumperbeam.py --out $SCIPILOT_WORK/scipilot/artifacts/eval_v1 \
        --run scipilot_mgn=scipilot_mgn_s0 --run physicsnemo_mgn=physicsnemo_mgn_s0

Writes eval_<tag>.json, kpis_models_<tag>.json and kpis_truth_v1.json in --out, then
reports/<tag>.md. Same code path as notebook cells 85, 89 and 91, so on the 10 Nov
checkpoints it must reproduce results/bumperbeam_v1_2026-11-10/reference_numbers.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from scipilot.core.paths import artifacts_dir  # noqa: E402
from scipilot.eval import harness  # noqa: E402
from scipilot.physics_ai.baselines import ParamKNN  # noqa: E402
from scipilot.validation.crash_metrics import bumper_kpis  # noqa: E402

MASS_KG = 500.0  # /RBODY mass from the deck (kg-mm-ms units)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--run", action="append", default=[], help="label=run_dir under artifacts/runs (repeatable)")
    ap.add_argument("--splits", default=str(ROOT / "splits" / "bumperbeam_v0.1.json"))
    ap.add_argument("--reference", default=None)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)

    import torch
    from scipilot.physics_ai.bumperbeam_setup import build_frames
    from scipilot.physics_ai.train import TrainConfig, build_model, predict_runs

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    art = artifacts_dir()
    frozen = harness.load_frozen_splits(a.splits)
    data, node_mask, split = build_frames()
    if split["fingerprint"] != frozen["fingerprint"]:
        raise SystemExit(f"working split {split['fingerprint']} != frozen split {frozen['fingerprint']}")
    meta = json.loads((art / "bumperbeam_disp_v1.json").read_text())
    base = json.loads((art / "baselines_v1.json").read_text())
    X, names = np.array(meta["params"]), meta["param_names"]
    rigid = np.load(art / "graph_bumperbeam_v1.npz")["rigid_members"]
    structural = node_mask.copy()
    structural[rigid] = False
    frame_mask = data.times > 0
    sets = harness.TEST_SETS
    ids = [r for s in sets for r in frozen["members"][s]]
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")

    def kpis_of(U, r):
        v0 = np.array([X[data.row[r], names.index("impact_velocity_x")], 0.0, 0.0])
        return bumper_kpis(U, data.times, rigid, structural, MASS_KG, v0)

    truth = {r: kpis_of(data.U[data.row[r]], r) for r in data.run_ids}
    truth_U = {r: data.U[data.row[r]] for r in ids}

    tr = np.array([data.row[r] for r in frozen["members"]["train"]])
    knn = ParamKNN(base["best_k"]).fit(X[tr], data.U[tr])
    preds = {f"knn_k{base['best_k']}": {r: knn.predict(X[[data.row[r]]])[0] for r in ids}}
    info = {}
    for spec in a.run or ["scipilot_mgn=scipilot_mgn_s0", "physicsnemo_mgn=physicsnemo_mgn_s0"]:
        label, run_dir = spec.split("=", 1) if "=" in spec else (spec, spec)
        ck = torch.load(art / "runs" / run_dir / "best.pt", map_location=dev, weights_only=False)
        model = build_model(TrainConfig(**ck["config"]), data).to(dev)
        model.load_state_dict(ck["model"])
        t0 = time.time()
        preds[label] = predict_runs(model, data, ids, dev)
        info[label] = {"run_dir": run_dir, "best_epoch": ck.get("epoch"),
                       "ms_per_run": round(1000 * (time.time() - t0) / len(ids), 1)}
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    per_case = {m: {s: harness.per_case_from_arrays({r: p[r] for r in frozen["members"][s]}, truth_U,
                                                    node_mask, frame_mask) for s in sets} for m, p in preds.items()}
    pred_kpi = {m: {r: kpis_of(p[r], r) for r in ids} for m, p in preds.items()}
    fp = frozen["fingerprint"]
    (out / f"eval_{a.tag}.json").write_text(json.dumps({"split_fingerprint": fp, "per_case": per_case, "info": info}))
    (out / f"kpis_models_{a.tag}.json").write_text(json.dumps({"split_fingerprint": fp, "pred_kpi": pred_kpi}))
    (out / "kpis_truth_v1.json").write_text(json.dumps(truth))

    args = ["--results", str(out), "--splits", a.splits, "--out", str(ROOT / "reports" / f"{a.tag}.md"),
            "--json", str(ROOT / "reports" / f"{a.tag}.json"), "--title", f"Bumper-beam report {a.tag}"]
    if a.reference:
        args += ["--reference", a.reference]
    return harness.main(args)


if __name__ == "__main__":
    raise SystemExit(main())
