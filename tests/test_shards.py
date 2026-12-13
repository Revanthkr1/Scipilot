"""Shard format: codecs, round trip, manifest, partial reads, integrity."""
import json

import numpy as np
import pytest

from scipilot.data.shards import DatasetInfo, ShardCase, ShardDataset, decode, encode, write_dataset

INFO = DatasetInfo(name="toy", version="1", source="synthetic", licence="CC-BY-4.0", commercial_use=True,
                   units={"length": "mm", "time": "ms"})


def toy_cases(n=5, T=4, N=30, seed=0):
    rng = np.random.default_rng(seed)
    for i in range(n):
        u = rng.normal(0, 50, (T, N, 3)).astype(np.float32)
        u[:, :, 0] -= 250                                          # large x travel, like the bumper
        u[0] = 0
        yield ShardCase(case_id=f"R{i:03d}", split="train" if i < 3 else "val", params={"t": 1.2 + 0.1 * i},
                        times=np.arange(T) * 10.0, mesh_id="m0", fields={"displacement": u},
                        kpis={"max_crush_mm": 200.0 + i}, curves={"force": np.c_[np.arange(5.0), np.arange(5.0) ** 2]})


MESH = {"m0": {"coords": np.zeros((30, 3)), "cells": np.full((10, 4), -1), "cell_part": np.zeros(10)}}


def test_q16_error_bound_and_nan():
    x = np.random.default_rng(1).uniform(-280, 5, (11, 100, 3))
    x[:, :, 2] *= 0.01                                             # small component gets its own scale
    x[-1] = np.nan                                                 # padding frame
    q, spec = encode(x, "q16")
    y = decode(q, spec)
    assert q.dtype == np.int16 and np.isnan(y[-1]).all()
    err = np.abs(y[:-1] - x[:-1]).max(axis=(0, 1))
    assert np.all(err <= np.array(spec["scale"]) / 2 + 3e-5)                 # + float32 rounding of the output
    assert err[0] < 0.003 and err[2] < 0.0001


def test_f16_refuses_overflow():
    with pytest.raises(ValueError):
        encode(np.array([[1e6]]), "f16")


def test_round_trip_manifest_and_iteration(tmp_path):
    cases = list(toy_cases())
    m = write_dataset(tmp_path / "ds", iter(cases), INFO, meshes=MESH, codecs={"displacement": ("q16", 0.01)},
                      cases_per_shard=2)
    assert m["n_cases"] == 5 and len(m["shards"]) == 3 and m["split_counts"] == {"train": 3, "val": 2}
    assert m["licence"] == "CC-BY-4.0" and m["fields"]["displacement"]["max_abs_error"] <= 0.01
    ds = ShardDataset(tmp_path / "ds")
    assert ds.case_ids("val") == ["R003", "R004"]
    for c in cases:
        got = ds.load(c.case_id, verify=True)
        assert np.abs(got.fields["displacement"] - c.fields["displacement"]).max() <= 0.01
        assert got.params == c.params and got.kpis == c.kpis and np.array_equal(got.times, c.times)
        assert np.array_equal(got.curves["force"], c.curves["force"])
    part = ds.load("R001", frames=slice(2, 4))
    assert part.fields["displacement"].shape == (2, 30, 3)
    assert [len(b) for b in ds.iter_shards(split="train")] == [2, 1]
    assert ds.mesh("m0")["cells"].dtype == np.int32


def test_writer_refuses_bad_input(tmp_path):
    with pytest.raises(ValueError, match="limit"):
        write_dataset(tmp_path / "a", toy_cases(), INFO, meshes=MESH, codecs={"displacement": ("f16", 0.01)})
    dup = list(toy_cases(2)) + list(toy_cases(1))
    with pytest.raises(ValueError, match="duplicate"):
        write_dataset(tmp_path / "b", dup, INFO, meshes=MESH)
    write_dataset(tmp_path / "c", toy_cases(1), INFO, meshes=MESH)
    with pytest.raises(FileExistsError):
        write_dataset(tmp_path / "c", toy_cases(1), INFO, meshes=MESH)


def test_kpi_only_cases_and_tamper_detection(tmp_path):
    kpi_only = [ShardCase(case_id=f"box{i}", split="train", params={"t": 1.0 + i}, kpis={"sea_kJ_kg": 20.0 + i})
                for i in range(3)]
    write_dataset(tmp_path / "z", kpi_only, INFO)
    ds = ShardDataset(tmp_path / "z")
    assert ds.load("box2", verify=True).kpis == {"sea_kJ_kg": 22.0}
    attrs = tmp_path / "z" / "shard_00000.zarr" / "cases" / "box1" / "zarr.json"
    meta = json.loads(attrs.read_text())
    meta["attributes"]["kpis"]["sea_kJ_kg"] = 99.0
    attrs.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="hash"):
        ShardDataset(tmp_path / "z").load("box1", verify=True)
