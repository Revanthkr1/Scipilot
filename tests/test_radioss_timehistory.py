"""Time-history reader, engine-log parser and QA gate on small files in the solvers' formats."""
import numpy as np
import pytest

from scipilot.ingestion.radioss_timehistory import qa_gate, read_engine_out, read_th_csv

T = np.arange(0, 1.01, 0.1)                                     # ms


def write_csv(path, hourglass=0.0, extra_rwall_col=False):
    ie = 100 * T
    cols = {"time": T, "INTERNAL ENERGY": ie, "KINETIC ENERGY": 100 - ie, "X-MOMENTUM": -10 + 5 * T,
            "HOURGLASS ENERGY": hourglass * ie, "NO NAME": np.full_like(T, 100.0)}
    head = [f'"{k}"' for k in cols]
    data = list(cols.values())
    wall = [-5 * T, 0 * T, 0 * T, 0 * T, 0 * T, 0 * T] + ([0 * T] if extra_rwall_col else [])
    for k, v in enumerate(wall):
        head.append(f'"TH RWALL                                 1 RWALL                                    var {30 + k}"')
        data.append(v)
    for k, v in enumerate([T, 2 * T, 3 * T]):
        head.append(f'"TH ACCEL                                 7 ACCELERO_7                               var {40 + k}"')
        data.append(v)
    rows = [",".join(head)] + [",".join(f"{x:.6e}" for x in r) for r in np.array(data).T]
    path.write_text("\n".join(rows) + "\n")
    return path


OUT = """
   CYCLE    TIME      TIME-STEP  ELEMENT          ERROR  I-ENERGY    K-ENERGY T  K-ENERGY R  EXT-WORK     MAS.ERR     TOTAL MASS  MASS ADDED
       0   0.000      0.1000E-02 NODE       14153   0.0%   0.000       6480.       0.000       0.000      0.2059E-03   518.4      0.1067
     ANIMATION FILE: Bumper_Beam_AP_meshedA001 WRITTEN
     100  0.1000      0.1000E-02 NODE       14153  -0.0%  0.3663E-06   6480.      0.2405E-08  0.8347E-05  0.2059E-03   518.4      0.1067
  100000   100.0      0.1000E-02 NODE        6345  {err}%   6202.       109.8      0.9771E-01  -147.2      0.2157E-03   518.4      {added}
 ELAPSED TIME     =        779.78 s
     {term}
     TOTAL NUMBER OF CYCLES  :  100001
"""


def write_out(path, err="-0.3", added="0.1118", term="NORMAL TERMINATION"):
    path.write_text(OUT.format(err=err, added=added, term=term))
    return path


def test_reader_names_globals_and_def_variables(tmp_path):
    th = read_th_csv(write_csv(tmp_path / "rT01.csv"))
    assert {"internal_energy", "kinetic_energy", "x_momentum", "hourglass_energy", "no_name_col5"} <= set(th.globals)
    w = th.group("RWALL", 1)
    assert w.named and list(w.variables) == ["FNX", "FNY", "FNZ", "FTX", "FTY", "FTZ"]
    assert list(th.group("ACCEL", 7).variables) == ["AX", "AY", "AZ"]
    np.testing.assert_allclose(th.force_kN("RWALL", 1, "FNX"), -5.0)        # impulse -5 t (N*s) -> -5 kN
    with pytest.raises(ValueError):
        th.force_kN("ACCEL", 7, "AX")
    with pytest.raises(KeyError):
        th.group("RWALL", 2)


def test_unexpected_column_count_keeps_raw_names(tmp_path):
    th = read_th_csv(write_csv(tmp_path / "rT01.csv", extra_rwall_col=True))
    g = th.group("RWALL", 1)
    assert not g.named and list(g.variables)[0] == "var30"


def test_engine_log_and_qa_gate(tmp_path):
    th = read_th_csv(write_csv(tmp_path / "rT01.csv"))
    out = read_engine_out(write_out(tmp_path / "r_0001.out"))
    assert len(out["rows"]) == 3 and out["rows"][-1]["energy_error_pct"] == -0.3
    assert out["normal_termination"] and out["elapsed_s"] == 779.78 and out["cycles"] == 100001
    q = qa_gate(th, out)
    assert q["passed"] and q["values"]["energy_error_pct"] == 0.3
    assert q["values"]["added_mass_pct"] == pytest.approx(0.1118 / 518.4 * 100)


@pytest.mark.parametrize("kw,failing", [
    ({"err": "-6.2"}, "energy_error_pct"),
    ({"added": "20.0"}, "added_mass_pct"),
    ({"term": "ERROR TERMINATION"}, "normal_termination"),
])
def test_qa_gate_failures(tmp_path, kw, failing):
    th = read_th_csv(write_csv(tmp_path / "rT01.csv"))
    q = qa_gate(th, read_engine_out(write_out(tmp_path / "r_0001.out", **kw)))
    assert not q["passed"] and not q["checks"][failing]


def test_hourglass_check(tmp_path):
    th = read_th_csv(write_csv(tmp_path / "rT01.csv", hourglass=0.2))
    q = qa_gate(th, read_engine_out(write_out(tmp_path / "r_0001.out")))
    assert q["values"]["hourglass_over_internal_pct"] == pytest.approx(20.0) and not q["checks"]["hourglass_over_internal_pct"]
