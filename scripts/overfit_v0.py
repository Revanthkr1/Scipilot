"""Week 4 check on real data: can model v0 memorise 1 bumper run, then 8? (Kaggle GPU)

    python scripts/overfit_v0.py --runs 1 --steps 1500
    python scripts/overfit_v0.py --runs 8 --steps 3000

Needs the bumper shards (scripts/convert_bumperbeam_shards.py) and the graph artifact
(artifacts/graph_bumperbeam_v1.npz: parts per cell, 78 spot welds, rigid body).
Pass marks (execution plan, week 4): mean node position error on the memorised runs
< 1.0 mm for 1 run and < 2.0 mm for 8 runs. If either fails, stop and debug before week 5.
Validation error is printed for information only; memorising is not generalising.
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
from scipilot.model.geometry import build_geometry  # noqa: E402
from scipilot.model.train_v0 import CaseData, evaluate, fit_scales, train  # noqa: E402
from scipilot.model.v0 import CrashModelV0, GeometryTensors, ModelConfig  # noqa: E402
from scipilot.physics_ai.data import POLE_RADIUS, POLE_X  # noqa: E402

PASS_MM = {1: 1.0, 8: 2.0}


def bumper_case(c, coords) -> CaseData:
    th = c.fields["shell_thickness"][0]                                   # (N, 1) mm
    pole_y = c.params["pole_offset_y"]
    dy = coords[:, 1] - pole_y
    surf = np.hypot(coords[:, 0] - POLE_X, dy) - POLE_RADIUS
    node_feat = np.c_[th / 2.0, dy / 500.0, surf / 500.0].astype(np.float32)
    g = np.zeros(16, np.float32)
    g[:4] = [c.params["beam_shell_thickness"] / 2.0, pole_y / 500.0, c.params["impact_velocity_x"] / 5.0,
             POLE_RADIUS / 500.0]
    v0 = np.array([c.params["impact_velocity_x"], 0.0, 0.0])                # /INIVEL, mm/ms
    return CaseData(c.case_id, c.fields["displacement"].astype(np.float64), c.times, node_feat, g, v0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--lr", type=float, default=1e-3)   # 13 Dec: 3e-4 too slow (8 runs 3.24 mm), 1e-3 passed (1.80 mm)
    ap.add_argument("--shards", default=None)
    ap.add_argument("--max-minutes", type=float, default=60)
    ap.add_argument("--val", type=int, default=4, help="val runs to report (information only)")
    ap.add_argument("--scale-mode", default="isotropic", choices=["isotropic", "per_axis"])
    ap.add_argument("--batch-cases", type=int, default=None, help="runs per step (default min(4, runs))")
    ap.add_argument("--tag", default="")
    ap.add_argument("--w-rigid", type=float, default=1.0, help="rigid-motion loss weight")
    ap.add_argument("--device", default=None, help="e.g. cuda:1 to run two checks in parallel")
    a = ap.parse_args(argv)
    steps = a.steps or (1500 if a.runs == 1 else 3000)
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if dev.type == "cuda":
        torch.cuda.set_device(dev)

    ds = ShardDataset(a.shards or work_dir() / "shards" / "bumperbeam_v1")
    gz = np.load(artifacts_dir() / "graph_bumperbeam_v1.npz")
    meta = json.loads(str(gz["meta"]))
    mesh = ds.mesh("bumperbeam_v1")
    coords = mesh["coords"].astype(np.float64)
    t0 = time.time()
    geo = build_geometry(coords, mesh["cells"], gz["cell_part"], joints=gz["joints"],
                         rigid_groups=[gz["rigid_members"]], rigid_mass=[meta["rigid_body"]["mass"]],
                         exclude_nodes=meta["artifact_nodes"])
    valid = geo.patch_of >= 0
    print(f"geometry {time.time() - t0:.1f}s: {len(geo.patch_centroid)} patches, {geo.n_parts} parts, "
          f"{len(geo.joints)} joints, {int(valid.sum())} valid nodes", flush=True)

    train_ids = ds.case_ids("train")[:a.runs]
    val_ids = ds.case_ids("val")[:a.val]
    tr = [bumper_case(ds.load(i), coords) for i in train_ids]
    va = [bumper_case(ds.load(i), coords) for i in val_ids]
    model = CrashModelV0(ModelConfig(node_feat_dim=3))
    model.t_max = 100.0
    d_s, r_s = fit_scales(tr, gz["rigid_members"], valid, a.scale_mode)
    bc = a.batch_cases or min(4, a.runs)
    model.d_scale.copy_(torch.tensor(d_s, dtype=torch.float32))
    model.r_scale.copy_(torch.tensor(r_s, dtype=torch.float32))
    G = GeometryTensors(geo, dev)
    model.to(dev)
    print(f"model {model.n_parameters() / 1e6:.2f}M parameters on {dev}; runs {train_ids}; scales d {np.round(d_s, 2)} "
          f"r {np.round(r_s, 2)} mm", flush=True)

    t0 = time.time()
    hist = train(model, G, tr, gz["rigid_members"], valid, dev, steps=steps, lr=a.lr, max_minutes=a.max_minutes,
                 log=lambda s: print(s, flush=True), log_every=max(1, steps // 20), batch_cases=bc,
                 w_rigid=a.w_rigid)
    train_s = time.time() - t0
    fit = evaluate(model, G, tr, valid, dev, gz["rigid_members"])
    val = evaluate(model, G, va, valid, dev) if va else None
    limit = PASS_MM.get(a.runs, 2.0)
    res = {"runs": train_ids, "steps_done": len(hist), "train_seconds": round(train_s, 1),
           "s_per_step": round(train_s / max(1, len(hist)), 3), "parameters": model.n_parameters(),
           "memorised_mean_position_error_mm": fit["mean_position_error_mm"], "pass_limit_mm": limit,
           "passed": fit["mean_position_error_mm"] < limit,
           "val_mean_position_error_mm_info_only": val["mean_position_error_mm"] if val else None,
           "final_loss": hist[-1][1], "scale_mode": a.scale_mode, "batch_cases": bc,
           "lr": a.lr, "w_rigid": a.w_rigid,
           "breakdown": fit["breakdown"], "device": str(dev),
           "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None,
           "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated(dev) / 1e9, 2) if dev.type == "cuda" else None}
    out = artifacts_dir() / "runs" / f"v0_overfit_{a.runs}{a.tag}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(res, indent=1))
    torch.save({"model": model.state_dict(), "config": model.config_dict(), "t_max": model.t_max}, out / "model.pt")
    print(json.dumps({k: v for k, v in res.items() if k != "breakdown"}, indent=1))
    for cid, b in res["breakdown"].items():
        print(f"  {cid}: rigid {b.get('rigid_mean_error_mm', float('nan')):.2f} mm (by frame {b.get('rigid_per_frame_mm')}) | crush zone "
              f"{b.get('crush_zone_top5pct_mm', float('nan')):.2f} | rest {b.get('rest_mm', float('nan')):.2f} | "
              f"axes {b['per_axis_mean_abs_mm']} | by frame {b['per_frame_mm']}")
    print("PASS" if res["passed"] else "FAIL: debug before week 5", f"({res['memorised_mean_position_error_mm']:.3f} mm, limit {limit} mm)")
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
