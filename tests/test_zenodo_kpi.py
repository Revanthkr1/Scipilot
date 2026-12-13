"""Zenodo crash-box reader on a small workbook in the source layout (made-up numbers)."""
import numpy as np
import openpyxl
import pytest

from scipilot.data.shards import ShardDataset, write_dataset
from scipilot.ingestion.zenodo_kpi import COLUMNS, INFO, read_zenodo_crashbox


def workbook(path, d_event=None, radius=10.0):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(COLUMNS)
    t = np.arange(0, 12, 2.0)
    d = np.array([0, 10, 20, 25, 24, 24.5])
    e = np.array([0, 100, 300, 400, 395, 396])
    for sid, r in ((1, radius), (2, None)):
        for ti, ei, di in zip(t, e * sid, d):
            ws.append([sid, 0 if r else 2, 110, 110 if r else 0, r, 1.0 * sid, float(ti), float(ei), float(di)])
        ws.append([sid, 0 if r else 2, 110, 110 if r else 0, r, 1.0 * sid, 5.5, None,
                   d_event if d_event is not None else 25.3])                 # displacement peak row
        ws.append([sid, 0 if r else 2, 110, 110 if r else 0, r, 1.0 * sid, 6.2, 400.5 * sid, None])  # energy peak
    wb.save(path)
    return path


def test_reader_kpis_curves_and_missing_radius(tmp_path):
    cases = read_zenodo_crashbox(workbook(tmp_path / "d.xlsx"))
    a, b = cases
    assert a.case_id == "zc001" and a.params["corner_radius"] == 10.0 and "corner_radius" not in b.params
    assert a.curves["energy_vs_time"].shape == (6, 2)                       # grid rows only
    k = a.kpis
    assert k["max_displacement_mm"] == 25.3 and k["time_of_max_displacement_ms"] == 5.5
    assert k["max_energy_J"] == 400.5 and k["final_displacement_mm"] == 24.5
    assert k["rebound_mm"] == pytest.approx(0.8)
    assert k["mean_crush_force_kN"] == pytest.approx(np.interp(5.5, np.arange(0, 12, 2.0), [0, 100, 300, 400, 395, 396]) / 25.3)
    assert a.meta["warnings"] == []


def test_bad_event_row_falls_back_with_warning(tmp_path):
    a = read_zenodo_crashbox(workbook(tmp_path / "d.xlsx", d_event=12.0))[0]
    assert a.kpis["max_displacement_mm"] == 25.0 and a.kpis["time_of_max_displacement_ms"] == 6.0
    assert "below the curve maximum" in a.meta["warnings"][0]


def test_header_is_checked(tmp_path):
    wb = openpyxl.Workbook()
    wb.active.append(["id", "shape"])
    wb.save(tmp_path / "x.xlsx")
    with pytest.raises(ValueError, match="columns"):
        read_zenodo_crashbox(tmp_path / "x.xlsx")


def test_kpi_only_shards(tmp_path):
    cases = read_zenodo_crashbox(workbook(tmp_path / "d.xlsx"), assignment={"zc001": "train", "zc002": "val"})
    write_dataset(tmp_path / "s", cases, INFO)
    ds = ShardDataset(tmp_path / "s")
    r = ds.load("zc002", verify=True)
    assert r.split == "val" and r.fields == {} and np.array_equal(r.curves["displacement_vs_time"],
                                                                    cases[1].curves["displacement_vs_time"])
    assert ds.manifest["commercial_use"] is True and ds.manifest["licence"] == "CC-BY-4.0"
