"""Evaluation harness: one report for any set of models on the frozen bumper-beam test sets.

Inputs (a "bundle", the files the notebook already writes):
  eval_*.json          {"split_fingerprint", "per_case": {model: {split: {run: field metrics}}}}
  kpis_models_*.json   {"split_fingerprint", "pred_kpi": {model: {run: KPIs}}}
  kpis_truth_*.json    {run: KPIs}
plus the frozen split file (splits/bumperbeam_v0.1.json).

Every number in the report is recomputed from the per-run values, so a new model only
has to produce per-run metrics and KPIs (scripts/eval_bumperbeam.py does that on Kaggle).

    python -m scipilot.eval.harness --results results/bumperbeam_v1_2026-11-10 \
        --splits splits/bumperbeam_v0.1.json --reference results/bumperbeam_v1_2026-11-10/reference_numbers.json \
        --out reports/baseline_v1.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from scipilot.eval.stats import paired_comparison
from scipilot.eval.targets import GATE2, gate_check
from scipilot.validation.crash_metrics import SCALAR_KPIS, ranking_agreement
from scipilot.validation.field_metrics import aggregate, case_metrics

TEST_SETS = ["val", "test_interp", "test_extrap_thickness", "test_extrap_pole"]
RANKED_KPIS = ["max_crush_mm", "rigid_body_max_travel_mm", "energy_absorbed_J"]
FIELD_METRICS = ["mean_position_error", "rmse", "max_position_error", "relative_l2"]


# ---------------------------------------------------------------- splits

def split_fingerprint(assignment: dict[str, str]) -> str:
    """Same hash as preprocessing.splits.make_splits: sha256 of the sorted assignment."""
    return hashlib.sha256(json.dumps(assignment, sort_keys=True).encode()).hexdigest()[:16]


def load_frozen_splits(path) -> dict:
    s = json.loads(Path(path).read_text())
    fp = split_fingerprint(s["assignment"])
    if fp != s["fingerprint"]:
        raise ValueError(f"split file {path} was edited: fingerprint {fp} != recorded {s['fingerprint']}")
    members = {}
    for run, name in s["assignment"].items():
        members.setdefault(name, []).append(run)
    if {k: sorted(v) for k, v in members.items()} != {k: sorted(v) for k, v in s["members"].items()}:
        raise ValueError("split file members disagree with its assignment")
    return s


# ---------------------------------------------------------------- bundle

def load_bundle(results_dir) -> dict:
    d = Path(results_dir)
    per_case, pred_kpi, fps = {}, {}, set()
    for f in sorted(d.glob("eval_*.json")):
        e = json.loads(f.read_text())
        fps.add(e["split_fingerprint"])
        for m, v in e["per_case"].items():
            if m in per_case:
                raise ValueError(f"model {m} appears in two eval files")
            per_case[m] = v
    for f in sorted(d.glob("kpis_models_*.json")):
        k = json.loads(f.read_text())
        fps.add(k["split_fingerprint"])
        pred_kpi.update(k["pred_kpi"])
    truth = {}
    for f in sorted(d.glob("kpis_truth_*.json")):
        truth.update(json.loads(f.read_text()))
    uncertainty = {}
    for f in sorted(d.glob("uncertainty_*.json")):          # {model: {"coverage": .., "sigma_flags_worst": ..}}
        uncertainty.update(json.loads(f.read_text()))
    if not per_case:
        raise FileNotFoundError(f"no eval_*.json in {d}")
    if len(fps) != 1:
        raise ValueError(f"result files were made with different splits: {sorted(fps)}")
    return {"split_fingerprint": fps.pop(), "per_case": per_case, "pred_kpi": pred_kpi, "truth_kpi": truth,
            "uncertainty": uncertainty,
            "source": str(d)}


def per_case_from_arrays(preds: dict, truth: dict, node_mask=None, frame_mask=None) -> dict:
    """{run: (T, N, 3) mm} predictions and truths -> {run: field metrics}. For new models."""
    missing = set(preds) - set(truth)
    if missing:
        raise KeyError(f"no ground truth for {sorted(missing)}")
    return {r: case_metrics(np.asarray(p), np.asarray(truth[r]), node_mask, frame_mask) for r, p in preds.items()}


# ---------------------------------------------------------------- scoring

def kpi_scores(pred: dict, truth: dict, ids) -> dict:
    out = {}
    for k in SCALAR_KPIS:
        t = np.array([truth[r][k] for r in ids], float)
        p = np.array([pred[r][k] for r in ids], float)
        err = np.abs(p - t)
        row = {"mae": float(err.mean()), "max_abs_error": float(err.max()),
               "truth_std": float(t.std()), "n": len(ids)}
        row["mae_over_spread"] = row["mae"] / row["truth_std"] if row["truth_std"] > 0 else float("nan")
        if k in RANKED_KPIS:
            r = ranking_agreement(p, t)
            row["ranking"] = {"agreement": float(r["agreement"]), "pairs": int(r["pairs"])}
        out[k] = row
    return out


def build_report(bundle: dict, splits: dict, reference_model: str | None = None) -> dict:
    if bundle["split_fingerprint"] != splits["fingerprint"]:
        raise ValueError(f"results use split {bundle['split_fingerprint']}, frozen split is {splits['fingerprint']}")
    members = splits["members"]
    sets = [s for s in TEST_SETS if s in members]
    models = list(bundle["per_case"])
    ref = reference_model or next((m for m in models if m.startswith("knn")), models[0])

    field, kpi, paired, worst = {}, {}, {}, {}
    for m in models:
        field[m], kpi[m], paired[m], worst[m] = {}, {}, {}, {}
        for s in sets:
            pc = bundle["per_case"][m][s]
            if sorted(pc) != sorted(members[s]):
                raise ValueError(f"{m}/{s} scored runs {sorted(set(pc) ^ set(members[s]))} outside the frozen set")
            field[m][s] = aggregate(pc)
            worst[m][s] = sorted(pc, key=lambda r: -pc[r]["mean_position_error"])[:3]
            if m != ref:
                c = paired_comparison(pc, bundle["per_case"][ref][s])
                paired[m][s] = {k: c[k] for k in ("wins", "losses", "ties", "n", "p_value", "mean_diff_ci")}
            if m in bundle["pred_kpi"] and bundle["truth_kpi"]:
                kpi[m][s] = kpi_scores(bundle["pred_kpi"][m], bundle["truth_kpi"], members[s])
    unc = bundle.get("uncertainty", {})
    gates = {m: gate_check(field[m], kpi.get(m, {}), unc.get(m)) for m in models}
    return {"split_fingerprint": splits["fingerprint"], "sets": sets, "counts": {s: len(members[s]) for s in sets},
            "models": models, "reference_model": ref, "field": field, "kpi": kpi, "paired_vs_reference": paired,
            "worst_runs": worst, "gate2": gates, "source": bundle.get("source")}


DEFAULT_TOLERANCE = {"field_mm": 0.01, "kpi_deterministic": 0.01, "kpi_neural": 0.05}


def check_reproduction(report: dict, reference: dict, tol: float | None = None) -> list[str]:
    """Compare headline numbers with a frozen reference file. Empty list = reproduced.

    Tolerances come from reference["tolerance"] (defaults above). Neural models on GPU are
    not bit-for-bit repeatable: scatter-add sums neighbour messages in thread-completion
    order, and in fp16 that changes the last digits. Field errors average this away; a
    maximum-based KPI (max crush) does not, so neural KPIs get a wider tolerance.
    Deterministic models (kNN: no GPU, no random order) must match to the tight value.
    """
    t = {**DEFAULT_TOLERANCE, **reference.get("tolerance", {})}
    if tol is not None:
        t = {k: tol for k in t}
    problems = []
    for m, sets in reference.get("field_mean_position_error_mm", {}).items():
        for s, want in sets.items():
            got = report["field"][m][s]["mean_position_error"]["mean"]
            if abs(got - want) > t["field_mm"]:
                problems.append(f"field {m}/{s}: got {got:.4f}, reference {want:.4f}")
    for m, sets in reference.get("kpi_mae", {}).items():
        tk = t["kpi_deterministic"] if m in reference.get("deterministic_models", ["knn_k2"]) else t["kpi_neural"]
        for s, kpis in sets.items():
            for k, want in kpis.items():
                got = report["kpi"][m][s][k]["mae"]
                if abs(got - want) > tk:
                    problems.append(f"kpi {m}/{s}/{k}: got {got:.4f}, reference {want:.4f}")
    for m, sets in reference.get("wins_vs_reference", {}).items():
        for s, want in sets.items():
            got = report["paired_vs_reference"][m][s]["wins"]
            if got != want:
                problems.append(f"wins {m}/{s}: got {got}, reference {want}")
    return problems


def check_saved_aggregates(report: dict, results_dir, tol: float = 1e-9) -> list[str]:
    """Recomputed aggregates must equal the ones the notebook saved (proves the harness = notebook)."""
    problems = []
    for f in sorted(Path(results_dir).glob("eval_*.json")):
        saved = json.loads(f.read_text()).get("aggregate", {})
        for m, sets in saved.items():
            for s, agg in sets.items():
                for k in FIELD_METRICS:
                    for stat in ("mean", "std", "max"):
                        a, b = report["field"][m][s][k][stat], agg[k][stat]
                        if abs(a - b) > tol * max(1.0, abs(b)):
                            problems.append(f"{f.name} {m}/{s}/{k}/{stat}: {a} vs saved {b}")
    return problems


# ---------------------------------------------------------------- markdown

SET_LABEL = {"val": "val", "test_interp": "test interp", "test_extrap_thickness": "extrap thickness",
             "test_extrap_pole": "extrap pole"}


def _p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def render_markdown(report: dict, title: str = "Bumper-beam baseline report", checks: dict | None = None) -> str:
    sets, models, ref = report["sets"], report["models"], report["reference_model"]
    head = "| model | " + " | ".join(f"{SET_LABEL[s]} (n={report['counts'][s]})" for s in sets) + " |"
    sep = "|---|" + "---:|" * len(sets)
    L = [f"# {title}", "", f"Split fingerprint `{report['split_fingerprint']}`. Source: `{report.get('source')}`.",
         "Errors in mm. Mean over runs, ± std over runs (population std).", ""]
    if checks:
        L += ["## Reproduction checks", ""]
        for name, probs in checks.items():
            L.append(f"- {name}: " + ("**pass**" if not probs else f"**FAIL** ({len(probs)})"))
            L += [f"  - {p}" for p in probs[:10]]
        L.append("")

    L += ["## 1. Field error: mean node position error", "", head, sep]
    for m in models:
        L.append(f"| {m} | " + " | ".join(
            f"{report['field'][m][s]['mean_position_error']['mean']:.2f} ± {report['field'][m][s]['mean_position_error']['std']:.2f}"
            for s in sets) + " |")
    L += ["", "Relative L2 error (mean over runs):", "", head, sep]
    for m in models:
        L.append(f"| {m} | " + " | ".join(f"{report['field'][m][s]['relative_l2']['mean']:.3f}" for s in sets) + " |")

    L += ["", f"## 2. Paired comparison against `{ref}`", "",
          "Runs where the model beats the reference, two-sided sign test p-value, and the mean difference "
          "(model − reference, mm) with a 95% bootstrap interval. Negative = model better.", "", head, sep]
    for m in models:
        if m == ref:
            continue
        cells = []
        for s in sets:
            c = report["paired_vs_reference"][m][s]
            ci = c["mean_diff_ci"]
            cells.append(f"{c['wins']}/{c['n']}, p={_p(c['p_value'])}, {ci['mean']:+.2f} [{ci['low']:+.2f}, {ci['high']:+.2f}]")
        L.append(f"| {m} | " + " | ".join(cells) + " |")

    if any(report["kpi"].values()):
        L += ["", "## 3. Crash KPIs", "",
              "Mean absolute error; in brackets the spread (std) of the true KPI over the set. "
              "An error close to the spread means the model tells designs apart no better than guessing the mean.", ""]
        for k in SCALAR_KPIS:
            L += [f"**{k}**", "", head, sep]
            spread = {s: report["kpi"][models[0]][s][k]["truth_std"] for s in sets}
            for m in models:
                if not report["kpi"].get(m):
                    continue
                L.append(f"| {m} | " + " | ".join(
                    f"{report['kpi'][m][s][k]['mae']:.2f} ({spread[s]:.2f})" for s in sets) + " |")
            L.append("")
        L += ["**Ranking agreement** (share of design pairs put in the right order; 1.0 = always picks the better design)", "",
              "| model | KPI | " + " | ".join(SET_LABEL[s] for s in sets) + " |", "|---|---|" + "---:|" * len(sets)]
        for m in models:
            if not report["kpi"].get(m):
                continue
            for k in RANKED_KPIS:
                L.append(f"| {m} | {k} | " + " | ".join(
                    f"{report['kpi'][m][s][k]['ranking']['agreement']:.2f}" for s in sets) + " |")

    L += ["", "## 4. Worst runs (highest mean position error)", "", head, sep]
    for m in models:
        L.append(f"| {m} | " + " | ".join(", ".join(report["worst_runs"][m][s]) for s in sets) + " |")

    L += ["", "## 5. Gate 2 status (execution plan, model v0 targets)", "",
          "Gate 2 passes with at least 6 of 8 targets met, and both the ranking and the rigid-travel targets "
          "must be among them. Uncertainty targets need an ensemble, so they read n/a for single models.", "",
          "| target | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    for t in GATE2:
        cells = []
        for m in models:
            r = report["gate2"][m]["targets"][t["id"]]
            cells.append("n/a" if r["value"] is None else f"{'✅' if r['met'] else '❌'} {r['value']:.3g}")
        L.append(f"| {t['label']} | " + " | ".join(cells) + " |")
    L.append("| **gate** | " + " | ".join(
        f"**{'PASS' if report['gate2'][m]['passed'] else 'fail'}** ({report['gate2'][m]['met']}/8)" for m in models) + " |")
    L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------- CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", required=True, help="folder with eval_*.json, kpis_models_*.json, kpis_truth_*.json")
    ap.add_argument("--splits", required=True, help="frozen split file")
    ap.add_argument("--reference", help="reference_numbers.json to reproduce")
    ap.add_argument("--ref-model", help="model the others are compared with (default: the kNN baseline)")
    ap.add_argument("--out", help="markdown report path")
    ap.add_argument("--json", help="full report as JSON")
    ap.add_argument("--title", default="Bumper-beam baseline report")
    a = ap.parse_args(argv)

    report = build_report(load_bundle(a.results), load_frozen_splits(a.splits), a.ref_model)
    checks = {"aggregates equal the notebook's saved values": check_saved_aggregates(report, a.results)}
    if a.reference:
        checks["headline numbers match the reference"] = check_reproduction(
            report, json.loads(Path(a.reference).read_text()))
    md = render_markdown(report, a.title, checks)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(md)
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(report, indent=1))
    print(md if not a.out else f"wrote {a.out}")
    failed = [n for n, p in checks.items() if p]
    for n in failed:
        print(f"FAILED: {n}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
