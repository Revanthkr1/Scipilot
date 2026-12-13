"""Week 5: train model v0 on the 83 bumper training runs; validate on the 15 val runs (Kaggle GPU).

    python scripts/train_v0.py --seed 0                       # with retrieval (the v0 design)
    python scripts/train_v0.py --seed 0 --no-retrieval --tag _noret    # ablation A (week 6)

Rerunning the same command resumes from artifacts/runs/<name>/last.pt (Kaggle cut-offs).
Validation every --eval-every steps keeps best.pt (lowest val mean position error). At the end,
best.pt is scored on val: field error, KPI errors and ranking, next to the kNN baseline from
reports/baseline_v1.json. Test sets are NOT touched (week 7, once).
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
import torch  # noqa: E402

from scipilot.core.paths import artifacts_dir, work_dir  # noqa: E402
from scipilot.data.shards import ShardDataset  # noqa: E402
from scipilot.model.bumper import PARAM_NAMES, T_MAX, bumper_case, bumper_geometry  # noqa: E402
from scipilot.model.retrieval import Retriever, retrieve_for, summarise  # noqa: E402
from scipilot.model.train_v0 import evaluate, fit_scales, predict_case, train  # noqa: E402
from scipilot.model.v0 import CrashModelV0, GeometryTensors, ModelConfig  # noqa: E402
from scipilot.validation.crash_metrics import bumper_kpis, ranking_agreement  # noqa: E402

RANKED = ["max_crush_mm", "rigid_body_max_travel_mm", "energy_absorbed_J"]
KPI_MAE = RANKED + ["rebound_speed_m_s"]


def kpi_report(model, G, cases, geo, mass, valid, dev, truth_from_U=True) -> dict:
    rigid = geo.rigid_groups[0]
    structural = valid.copy()
    structural[rigid] = False
    pred, true = {}, {}
    for c in cases:
        p = predict_case(model, G, c, dev)
        pred[c.case_id] = bumper_kpis(p, c.times, rigid, structural, mass, c.v0)
        true[c.case_id] = bumper_kpis(c.U, c.times, rigid, structural, mass, c.v0)
    ids = [c.case_id for c in cases]
    out = {}
    for k in KPI_MAE:
        t = np.array([true[i][k] for i in ids])
        e = np.abs(np.array([pred[i][k] for i in ids]) - t)
        out[k] = {"mae": float(e.mean()), "truth_std": float(t.std())}
        if k in RANKED:
            r = ranking_agreement([pred[i][k] for i in ids], t)
            out[k]["ranking"] = float(r["agreement"])
    return {"kpis": out, "pred_kpi": pred}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-cases", type=int, default=4)
    ap.add_argument("--n-query", type=int, default=16000)
    ap.add_argument("--n-frames", type=int, default=8)
    ap.add_argument("--k", type=int, default=2, help="retrieved neighbours")
    ap.add_argument("--no-retrieval", action="store_true")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--max-minutes", type=float, default=170)
    ap.add_argument("--device", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--shards", default=None)
    a = ap.parse_args(argv)
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    name = f"v0_s{a.seed}{a.tag}"
    out = artifacts_dir() / "runs" / name
    out.mkdir(parents=True, exist_ok=True)

    ds = ShardDataset(a.shards or work_dir() / "shards" / "bumperbeam_v1")
    gz = np.load(artifacts_dir() / "graph_bumperbeam_v1.npz")
    geo, meta = bumper_geometry(ds, gz)
    valid = geo.patch_of >= 0
    coords = geo.coords
    t0 = time.time()
    loaded = {i: ds.load(i) for i in ds.case_ids("train") + ds.case_ids("val")}
    train_c = [bumper_case(loaded[i], coords) for i in ds.case_ids("train")]
    val_c = [bumper_case(loaded[i], coords) for i in ds.case_ids("val")]
    if not a.no_retrieval:
        rt = Retriever({i: loaded[i].params for i in ds.case_ids("train")}, PARAM_NAMES)
        summ = {c.case_id: summarise(c.U, c.times, geo, T_MAX) for c in train_c}
        for c in train_c + val_c:
            c.ret = retrieve_for(c.case_id, loaded[c.case_id].params, rt, summ, a.k)
    print(f"data {time.time() - t0:.0f}s: {len(train_c)} train, {len(val_c)} val runs; retrieval "
          f"{'off' if a.no_retrieval else f'k={a.k}'}; {len(geo.patch_centroid)} patches", flush=True)

    torch.manual_seed(a.seed)
    model = CrashModelV0(ModelConfig(node_feat_dim=3))
    model.t_max = T_MAX
    d_s, r_s = fit_scales(train_c, geo.rigid_groups[0], valid)
    model.d_scale.copy_(torch.tensor(d_s, dtype=torch.float32))
    model.r_scale.copy_(torch.tensor(r_s, dtype=torch.float32))
    G = GeometryTensors(geo, dev)
    model.to(dev)
    hist_path = out / "val_history.json"
    val_hist = json.loads(hist_path.read_text()) if hist_path.exists() else []

    def validate(step, m):
        ev = evaluate(m, G, val_c, valid, dev)
        e = ev["mean_position_error_mm"]
        best = min([h["val_mm"] for h in val_hist], default=float("inf"))
        val_hist.append({"step": step + 1, "val_mm": e, "minutes": round((time.time() - t0) / 60, 1)})
        hist_path.write_text(json.dumps(val_hist, indent=1))
        if e < best:
            torch.save({"model": m.state_dict(), "config": m.config_dict(), "t_max": T_MAX, "step": step + 1,
                        "val_mm": e, "retrieval": not a.no_retrieval, "k": a.k}, out / "best.pt")
        print(f"  validation at step {step + 1}: {e:.3f} mm{'  (best)' if e < best else ''}", flush=True)

    print(f"model {model.n_parameters() / 1e6:.2f}M on {dev}; {a.steps} steps x {a.batch_cases} runs; lr {a.lr}; "
          f"scale {d_s[0]:.1f} mm", flush=True)
    t0 = time.time()
    hist = train(model, G, train_c, geo.rigid_groups[0], valid, dev, steps=a.steps, lr=a.lr,
                 n_query=a.n_query, n_frames=a.n_frames, batch_cases=a.batch_cases, seed=a.seed,
                 max_minutes=a.max_minutes, log=lambda s: print(s, flush=True), log_every=max(1, a.steps // 25),
                 ckpt=out / "last.pt", callback=validate, callback_every=a.eval_every)
    if hist[-1][0] < a.steps - 1:
        print(f"time budget reached at step {hist[-1][0] + 1}/{a.steps}; rerun the same command to continue")
        return 2

    best = torch.load(out / "best.pt", map_location=dev, weights_only=False)
    model.load_state_dict(best["model"])
    ev = evaluate(model, G, val_c, valid, dev, geo.rigid_groups[0])
    kp = kpi_report(model, G, val_c, geo, meta["rigid_body"]["mass"], valid, dev)
    base = json.loads((ROOT / "reports" / "baseline_v1.json").read_text())
    knn_f = base["field"]["knn_k2"]["val"]["mean_position_error"]["mean"]
    knn_k = {k: base["kpi"]["knn_k2"]["val"][k] for k in KPI_MAE}
    res = {"name": name, "seed": a.seed, "retrieval": not a.no_retrieval, "steps": a.steps, "best_step": best["step"],
           "train_minutes": round((time.time() - t0) / 60, 1), "parameters": model.n_parameters(),
           "val_mean_position_error_mm": ev["mean_position_error_mm"], "knn_val_mm": knn_f,
           "val_kpis": kp["kpis"],
           "knn_val_kpis": {k: {"mae": v["mae"], "ranking": v.get("ranking", {}).get("agreement")} for k, v in knn_k.items()},
           "val_history": val_hist, "breakdown": ev["breakdown"]}
    (out / "result.json").write_text(json.dumps(res, indent=1))
    (out / "eval_val.json").write_text(json.dumps({"split_fingerprint": ds.manifest["split_fingerprint"],
                                                   "per_case": {name: {"val": ev["per_case"]}},
                                                   "pred_kpi": {name: kp["pred_kpi"]}}))

    print(f"\n== {name}: validation ({len(val_c)} runs), best step {best['step']} ==")
    print(f"field mean position error  v0 {ev['mean_position_error_mm']:.2f} mm | kNN {knn_f:.2f} mm | "
          f"week-7 target <= 3.3 mm")
    for k in KPI_MAE:
        v, b = kp["kpis"][k], knn_k[k]
        rk = f" | ranking v0 {v['ranking']:.2f} kNN {b['ranking']['agreement']:.2f}" if "ranking" in v else ""
        print(f"{k:28s} MAE v0 {v['mae']:8.2f} | kNN {b['mae']:8.2f} | spread {v['truth_std']:8.2f}{rk}")
    for cid, b in ev["breakdown"].items():
        print(f"  {cid}: rigid {b['rigid_mean_error_mm']:.2f} | crush zone {b['crush_zone_top5pct_mm']:.2f} | "
              f"rest {b['rest_mm']:.2f} mm")
    print("saved", out / "result.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
