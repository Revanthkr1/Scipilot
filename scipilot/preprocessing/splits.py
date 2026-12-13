"""Case-level dataset splits.

A simulation run is one sample: all of its time frames go to the same split. Splitting
frames randomly would put frame t of a run in training and frame t+10 ms of the same
run in testing, and the "test" error would measure memorisation, not prediction.

Assignment order (first match wins, so every case lands in exactly one split):
  1. cases the data author placed in VALIDATION_DATA   -> "test_interp"
  2. extrapolation rules, in the order given          -> rule["split"]
  3. everything else, seeded random                   -> "val" (val_fraction) / "train"
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

SPLIT_VERSION = "0.1.0"
OPS = {
    ">=": lambda x, v: x >= v,
    "<=": lambda x, v: x <= v,
    "abs>=": lambda x, v: abs(x) >= v,
    "==": lambda x, v: x == v,
}


def _matches(params: dict, rule: dict) -> bool:
    if rule["param"] not in params:
        raise KeyError(f"rule needs parameter {rule['param']!r}, case has {sorted(params)}")
    return OPS[rule["op"]](params[rule["param"]], rule["value"])


def make_splits(cases: list[dict], *, seed: int, val_fraction: float,
                extrapolation_rules: list[dict], author_holdout: str = "VALIDATION_DATA") -> dict:
    """cases: [{"case_id", "source_split", "params": {name: float}}]."""
    for rule in extrapolation_rules:
        if rule["op"] not in OPS:
            raise ValueError(f"unknown op {rule['op']!r}; known: {sorted(OPS)}")
    ids = [c["case_id"] for c in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate case ids")

    assignment: dict[str, str] = {}
    for c in sorted(cases, key=lambda c: c["case_id"]):
        if c["source_split"] == author_holdout:
            assignment[c["case_id"]] = "test_interp"
            continue
        for rule in extrapolation_rules:
            if _matches(c["params"], rule):
                assignment[c["case_id"]] = rule["split"]
                break

    pool = sorted(i for i in ids if i not in assignment)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pool))
    n_val = int(round(val_fraction * len(pool)))
    for rank, idx in enumerate(order):
        assignment[pool[idx]] = "val" if rank < n_val else "train"

    by_id = {c["case_id"]: c for c in cases}
    splits = sorted(set(assignment.values()))
    members = {s: sorted(i for i, a in assignment.items() if a == s) for s in splits}
    names = sorted({k for c in cases for k in c["params"]})
    def _range(m, k):                               # a parameter may be absent for some cases
        v = [by_id[i]["params"][k] for i in m if k in by_id[i]["params"]]
        return [min(v), max(v)] if v else None
    ranges = {s: {k: r for k in names if (r := _range(m, k)) is not None} for s, m in members.items()}
    body = json.dumps(assignment, sort_keys=True).encode()
    return {
        "split_version": SPLIT_VERSION, "seed": seed, "val_fraction": val_fraction,
        "extrapolation_rules": extrapolation_rules, "author_holdout": author_holdout,
        "counts": {s: len(m) for s, m in members.items()},
        "parameter_ranges": ranges,
        "fingerprint": hashlib.sha256(body).hexdigest()[:16],
        "members": members,
        "assignment": dict(sorted(assignment.items())),
    }


def check_no_rule_leak(result: dict, cases: list[dict]) -> list[str]:
    """Every case matching an extrapolation rule must be outside train and val."""
    problems = []
    by_id = {c["case_id"]: c for c in cases}
    for split in ("train", "val"):
        for cid in result["members"].get(split, []):
            for rule in result["extrapolation_rules"]:
                if _matches(by_id[cid]["params"], rule):
                    problems.append(f"{cid} in {split} matches rule {rule}")
    return problems