"""Convert the curated bumper-beam VTPs into shards, then check the round trip.

    python scripts/convert_bumperbeam_shards.py            # Kaggle defaults under $SCIPILOT_WORK

Checks after writing (the script exits 1 if any fails):
  * every case reloads with a matching content hash;
  * decoded displacement differs from the source by at most the codec limit (0.01 mm);
  * if artifacts/bumperbeam_disp_v1.npy exists, shards agree with it to the same limit.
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

from scipilot.core.paths import artifacts_dir, work_dir  # noqa: E402
from scipilot.data.convert_bumperbeam import CODECS, INFO, bumper_cases  # noqa: E402
from scipilot.data.shards import ShardDataset, write_dataset  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vtp", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--splits", default=str(ROOT / "splits" / "bumperbeam_v0.1.json"))
    ap.add_argument("--kpis", default=None, help="kpis_truth_v1.json (default: artifacts, else results/)")
    ap.add_argument("--cases-per-shard", type=int, default=16)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)

    vtp = Path(a.vtp) if a.vtp else work_dir() / "bumperbeam" / "data" / "CURATED_DATA_VTP"
    out = Path(a.out) if a.out else work_dir() / "shards" / "bumperbeam_v1"
    split = json.loads(Path(a.splits).read_text())
    kp = Path(a.kpis) if a.kpis else next((p for p in (artifacts_dir() / "kpis_truth_v1.json",
                                                         ROOT / "results/bumperbeam_v1_2026-11-10/kpis_truth_v1.json")
                                           if p.exists()), None)
    kpis = json.loads(kp.read_text()) if kp else {}
    t0 = time.time()
    meshes: dict = {}
    cases = bumper_cases(vtp, split["assignment"], kpis, meshes_out=meshes)
    first = next(cases)                                    # fills `meshes` before the writer needs it

    def all_cases():
        yield first
        yield from cases

    m = write_dataset(out, all_cases(), INFO, meshes=meshes, codecs=CODECS,
                      cases_per_shard=a.cases_per_shard, overwrite=a.overwrite)
    size = sum(s["bytes"] for s in m["shards"])
    print(f"wrote {m['n_cases']} cases in {len(m['shards'])} shards, {size / 1e6:.0f} MB, {time.time() - t0:.0f} s")
    print("splits:", m["split_counts"], "| field errors:", {k: v["max_abs_error"] for k, v in m["fields"].items()})

    problems = []
    if m["split_counts"] != {k: v for k, v in split["counts"].items()}:
        problems.append(f"split counts {m['split_counts']} != frozen {split['counts']}")
    ds = ShardDataset(out)
    npy = artifacts_dir() / "bumperbeam_disp_v1.npy"
    U = np.load(npy, mmap_mode="r") if npy.exists() else None
    ids = json.loads((artifacts_dir() / "bumperbeam_disp_v1.json").read_text())["case_ids"] if U is not None else []
    worst = 0.0
    for cid in ds.case_ids():
        c = ds.load(cid, verify=True)
        if U is not None:
            worst = max(worst, float(np.abs(c.fields["displacement"] - U[ids.index(cid)]).max()))
    if U is not None:
        print(f"max |shard - packed npy| displacement: {worst:.4f} mm")
        if worst > CODECS["displacement"][1]:
            problems.append(f"shards differ from the packed array by {worst:.4f} mm")
    if not kpis:
        problems.append("no KPI file found: shards were written without KPIs")
    for p in problems:
        print("FAILED:", p)
    if not problems:
        print("round trip OK:", out)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
