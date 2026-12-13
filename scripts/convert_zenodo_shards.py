"""Zenodo crash-box Excel -> frozen split + shards, then check the round trip.

    python scripts/convert_zenodo_shards.py --xlsx Dataset.xlsx [--out DIR] [--write-split]

Split (frozen in splits/zenodo_crashbox_v0.1.json): thickness >= 2.45 -> test_extrap_thickness;
shape_type == 5 -> test_shape (an unseen cross-section); 15 % of the rest -> val (seed 0).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from scipilot.core.paths import work_dir  # noqa: E402
from scipilot.data.shards import ShardDataset, write_dataset  # noqa: E402
from scipilot.ingestion.zenodo_kpi import INFO, read_zenodo_crashbox  # noqa: E402
from scipilot.preprocessing.splits import check_no_rule_leak, make_splits  # noqa: E402

SPLIT_FILE = ROOT / "splits" / "zenodo_crashbox_v0.1.json"
RULES = [{"split": "test_extrap_thickness", "param": "thickness", "op": ">=", "value": 2.45},
         {"split": "test_shape", "param": "shape_type", "op": "==", "value": 5.0}]
XLSX_SHA256 = "d8efacdc07a9b00082ff02eff1915e3b673fb0a27e70f2af423c09ac5428463e"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--write-split", action="store_true", help="(re)create the frozen split file")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)

    digest = hashlib.sha256(Path(a.xlsx).read_bytes()).hexdigest()
    if digest != XLSX_SHA256:
        print(f"WARNING: file sha256 {digest} differs from the one this split was made from")
    cases = read_zenodo_crashbox(a.xlsx)
    table = [{"case_id": c.case_id, "source_split": "ALL", "params": c.params} for c in cases]
    split = make_splits(table, seed=0, val_fraction=0.15, extrapolation_rules=RULES, author_holdout="__none__")
    if check_no_rule_leak(split, table):
        raise SystemExit("split leaks extrapolation cases into train/val")
    if a.write_split:
        SPLIT_FILE.write_text(json.dumps({**split, "dataset": "zenodo_crashbox", "source_sha256": digest}, indent=1))
    frozen = json.loads(SPLIT_FILE.read_text())
    if frozen["fingerprint"] != split["fingerprint"]:
        raise SystemExit(f"split {split['fingerprint']} != frozen {frozen['fingerprint']}")
    for c in cases:
        c.split = frozen["assignment"][c.case_id]
    INFO.split_fingerprint = frozen["fingerprint"]
    INFO.notes = INFO.notes + [f"source sha256 {digest}"]

    out = Path(a.out) if a.out else work_dir() / "shards" / "zenodo_crashbox_v1"
    m = write_dataset(out, cases, INFO, cases_per_shard=32, overwrite=a.overwrite)
    print(f"wrote {m['n_cases']} cases in {len(m['shards'])} shards; splits {m['split_counts']}")
    ds = ShardDataset(out)
    for c in cases:
        r = ds.load(c.case_id, verify=True)
        assert r.kpis == c.kpis and r.params == c.params and r.split == c.split
        assert all(np.array_equal(r.curves[k], c.curves[k]) for k in c.curves)
    warned = {c.case_id: c.meta["warnings"] for c in cases if c.meta["warnings"]}
    print("round trip OK:", out, "| source warnings:", warned)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
