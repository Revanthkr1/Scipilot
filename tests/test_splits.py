"""Split logic tests on made-up parameter tables (no simulation data involved)."""
import pytest

from scipilot.preprocessing.splits import check_no_rule_leak, make_splits

RULES = [
    {"split": "test_extrap_thickness", "param": "t", "op": ">=", "value": 1.92},
    {"split": "test_extrap_pole", "param": "y", "op": "abs>=", "value": 450.0},
]


def table(n=40):
    cases = [{"case_id": f"Run{i:03d}", "source_split": "TRAINING_DATA",
              "params": {"t": 1.2 + 0.8 * i / (n - 1), "y": -500 + 1000 * ((i * 7) % n) / (n - 1)}}
             for i in range(n)]
    cases[5]["source_split"] = "VALIDATION_DATA"
    cases[-1]["source_split"] = "VALIDATION_DATA"  # in an extrapolation band, but author holdout wins
    return cases


def test_every_case_in_exactly_one_split_and_rules_respected():
    cases = table()
    r = make_splits(cases, seed=0, val_fraction=0.2, extrapolation_rules=RULES)
    assert sorted(r["assignment"]) == sorted(c["case_id"] for c in cases)
    assert sum(r["counts"].values()) == len(cases)
    assert r["assignment"]["Run005"] == r["assignment"]["Run039"] == "test_interp"
    assert check_no_rule_leak(r, cases) == []
    assert r["parameter_ranges"]["train"]["t"][1] < 1.92
    assert all(abs(y) < 450 for y in r["parameter_ranges"]["train"]["y"])


def test_first_matching_rule_wins():
    cases = [{"case_id": "A", "source_split": "TRAINING_DATA", "params": {"t": 1.95, "y": 480.0}}]
    r = make_splits(cases, seed=0, val_fraction=0.0, extrapolation_rules=RULES)
    assert r["assignment"] == {"A": "test_extrap_thickness"}


def test_deterministic_for_seed_and_order_independent():
    cases = table()
    a = make_splits(cases, seed=7, val_fraction=0.2, extrapolation_rules=RULES)
    b = make_splits(list(reversed(cases)), seed=7, val_fraction=0.2, extrapolation_rules=RULES)
    c = make_splits(cases, seed=8, val_fraction=0.2, extrapolation_rules=RULES)
    assert a["fingerprint"] == b["fingerprint"]
    assert a["fingerprint"] != c["fingerprint"]


def test_val_fraction_applies_to_remaining_pool():
    cases = table()
    r = make_splits(cases, seed=0, val_fraction=0.25, extrapolation_rules=RULES)
    pool = r["counts"]["train"] + r["counts"]["val"]
    assert r["counts"]["val"] == round(0.25 * pool)


def test_bad_inputs_raise():
    cases = table()
    with pytest.raises(KeyError):
        make_splits(cases, seed=0, val_fraction=0.2,
                    extrapolation_rules=[{"split": "x", "param": "missing", "op": ">=", "value": 0}])
    with pytest.raises(ValueError, match="unknown op"):
        make_splits(cases, seed=0, val_fraction=0.2,
                    extrapolation_rules=[{"split": "x", "param": "t", "op": "~", "value": 0}])
    with pytest.raises(ValueError, match="duplicate"):
        make_splits(cases + cases[:1], seed=0, val_fraction=0.2, extrapolation_rules=RULES)

def test_equality_rule_and_absent_parameters():
    cases = [{"case_id": f"c{i}", "source_split": "ALL",
              "params": {"shape": float(i % 3), **({"r": 10.0} if i % 2 else {})}} for i in range(12)]
    r = make_splits(cases, seed=0, val_fraction=0.2,
                    extrapolation_rules=[{"split": "test_shape", "param": "shape", "op": "==", "value": 2.0}],
                    author_holdout="__none__")
    assert sorted(r["members"]["test_shape"]) == sorted(f"c{i}" for i in range(12) if i % 3 == 2)
    assert check_no_rule_leak(r, cases) == []
    assert r["parameter_ranges"]["train"]["r"] == [10.0, 10.0]           # computed only where present
