"""Paired statistics for comparing two models on the same runs.

Every model is scored on the same test runs, so comparisons are paired: for each run
we look at (error of A) - (error of B). With 7-16 runs per set a mean difference
alone can be driven by one run, so we report two things that are robust at this size:

* the sign test: on how many runs is A better? Under "no difference" each run is a
  fair coin, so the count follows Binomial(n, 0.5). Ties are dropped.
* a bootstrap confidence interval of the mean difference (runs resampled with
  replacement, fixed seed so reports are reproducible).
"""
from __future__ import annotations

from math import comb

import numpy as np


def sign_test(diffs) -> dict:
    """Two-sided exact sign test on paired differences (negative = first model better)."""
    d = np.asarray(diffs, float)
    wins, losses = int((d < 0).sum()), int((d > 0).sum())
    n = wins + losses
    if n == 0:
        return {"wins": 0, "losses": 0, "ties": int(d.size), "n": 0, "p_value": 1.0}
    k = min(wins, losses)
    tail = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return {"wins": wins, "losses": losses, "ties": int(d.size - n), "n": n, "p_value": min(1.0, 2 * tail)}


def bootstrap_mean_ci(diffs, level: float = 0.95, n_boot: int = 10_000, seed: int = 0) -> dict:
    d = np.asarray(diffs, float)
    if d.size == 0:
        raise ValueError("no differences to bootstrap")
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, d.size, size=(n_boot, d.size))].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"mean": float(d.mean()), "low": float(lo), "high": float(hi), "level": level}


def paired_comparison(a: dict, b: dict, metric: str = "mean_position_error") -> dict:
    """a, b: {run_id: metrics}. Differences a - b on the runs both models scored."""
    if set(a) != set(b):
        raise ValueError(f"models were scored on different runs: {sorted(set(a) ^ set(b))}")
    ids = sorted(a)
    diffs = [a[r][metric] - b[r][metric] for r in ids]
    return {"metric": metric, "runs": ids, "diffs": diffs, **sign_test(diffs),
            "mean_diff_ci": bootstrap_mean_ci(diffs)}
