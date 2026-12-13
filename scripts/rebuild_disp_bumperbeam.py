"""Rebuild artifacts/bumperbeam_disp_v1.npy from the curated VTPs, and prove it is the same array.

The packed array (131 x 11 x 13676 x 3, float32, ~236 MB) is easy to lose when artifacts are
copied around. Its description (bumperbeam_disp_v1.json) is small and kept. This script packs
the VTPs exactly as notebook cell 75 did, then refuses to save unless:
  1. case ids, times, parameters, dropped frames and shape equal the saved description;
  2. displacement at t = 0 is exactly zero;
  3. the kNN baseline (k from baselines_v1.json) reproduces the saved validation score.

    python scripts/rebuild_disp_bumperbeam.py            # uses $SCIPILOT_WORK (default /kaggle/working)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from scipilot.core.paths import artifacts_dir, work_dir  # noqa: E402

REVISION = "78f1302fba4d75926c6fdd22d01d5133efc14742"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vtp", default=None, help="CURATED_DATA_VTP folder (default: $SCIPILOT_WORK/bumperbeam/data/...)")
    ap.add_argument("--splits", default=str(ROOT / "splits" / "bumperbeam_v0.1.json"))
    ap.add_argument("--force", action="store_true", help="overwrite an existing .npy")
    a = ap.parse_args(argv)

    from scipilot.ingestion.bumperbeam_vtp import BumperBeamVTPAdapter, list_cases
    from scipilot.physics_ai.baselines import ParamKNN
    from scipilot.preprocessing.packing import pack_cases
    from scipilot.validation.field_metrics import aggregate, case_metrics

    art = artifacts_dir()
    out = art / "bumperbeam_disp_v1.npy"
    if out.exists() and not a.force:
        print(f"{out} already exists; use --force to rebuild")
        return 0
    meta = json.loads((art / "bumperbeam_disp_v1.json").read_text())
    base = json.loads((art / "baselines_v1.json").read_text())
    gmeta = json.loads(str(np.load(art / "graph_bumperbeam_v1.npz")["meta"]))
    split = json.loads(Path(a.splits).read_text())
    vtp = Path(a.vtp) if a.vtp else work_dir() / "bumperbeam" / "data" / "CURATED_DATA_VTP"

    adapter = BumperBeamVTPAdapter(source_revision=REVISION)
    cases = [adapter.load(c["path"]) for c in list_cases(vtp)]
    P = pack_cases(cases, t_max=100.0)
    del cases
    U, ids, times = P["values"], P["case_ids"], np.asarray(P["times"])

    problems = []
    if ids != meta["case_ids"]:
        problems.append("case ids differ")
    if times.tolist() != meta["times_ms"]:
        problems.append(f"times differ: {times.tolist()}")
    if list(U.shape) != meta["shape"]:
        problems.append(f"shape {list(U.shape)} != {meta['shape']}")
    if P["param_names"] != meta["param_names"] or not np.array_equal(np.asarray(P["params"]), np.asarray(meta["params"])):
        problems.append("parameters differ")
    if P["dropped_frames"] != meta["dropped_frames"]:
        problems.append(f"dropped frames {P['dropped_frames']} != {meta['dropped_frames']}")
    if np.abs(U[:, 0]).max() != 0.0:
        problems.append("displacement at t=0 is not zero")
    if meta["split_fingerprint"] != split["fingerprint"]:
        problems.append("description was built with another split")
    if problems:
        print("REFUSING TO SAVE:\n  " + "\n  ".join(problems))
        return 1

    node_mask = np.ones(U.shape[2], bool)
    node_mask[gmeta["artifact_nodes"]] = False
    pos = {c: i for i, c in enumerate(ids)}
    tr = np.array([pos[c] for c in split["members"]["train"]])
    va = [pos[c] for c in split["members"]["val"]]
    X = np.asarray(P["params"])
    k = base["best_k"]
    pred = ParamKNN(k).fit(X[tr], U[tr]).predict(X[va])
    score = aggregate({ids[i]: case_metrics(pred[j], U[i], node_mask, times > 0) for j, i in enumerate(va)})
    got, want = score["mean_position_error"]["mean"], base["knn_val_scores"][str(k)]
    print(f"kNN k={k} val mean position error: rebuilt {got:.6f} mm, saved {want:.6f} mm")
    if abs(got - want) > 1e-4:
        print("REFUSING TO SAVE: the rebuilt array does not reproduce the saved baseline")
        return 1

    np.save(out, U)
    print(f"saved {out}  {U.shape} {U.dtype}  ({out.stat().st_size / 1e6:.0f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
