"""Bumper VTP -> shards on synthetic VTP files (format of the real ones, made-up numbers)."""
import numpy as np
import pytest
from test_ingestion import write_case

from scipilot.data.convert_bumperbeam import CODECS, INFO, bumper_cases, padded_cells
from scipilot.data.shards import ShardDataset, write_dataset


def test_padded_cells():
    off, conn = np.array([0, 4, 7]), np.array([0, 1, 4, 3, 1, 2, 5])
    assert padded_cells(off, conn).tolist() == [[0, 1, 4, 3], [1, 2, 5, -1]]
    with pytest.raises(ValueError):
        padded_cells(np.array([0, 5]), np.arange(5))


def test_vtp_to_shards_round_trip(tmp_path):
    for i, run in enumerate(["Run1", "Run2", "Run3"]):
        write_case(tmp_path, run=run, times=(0, 10, 100, 110),
                   features={"thickness_scale": 1.2 + 0.1 * i, "velocity_x": -5.0, "rwall_origin_y": 10.0 * i})
    assign = {"Run1": "train", "Run2": "train", "Run3": "val"}
    kpis = {"Run1": {"max_crush_mm": 200.0, "crush_history_mm": [0.0, 1.0, 2.0]}}
    meshes = {}
    cases = list(bumper_cases(tmp_path / "CURATED_DATA_VTP", assign, kpis, meshes_out=meshes))
    assert [c.times.tolist() for c in cases] == [[0, 10, 100]] * 3          # 110 ms dropped
    assert cases[0].meta["dropped_times_ms"] == [110.0]
    write_dataset(tmp_path / "ds", cases, INFO, meshes=meshes, codecs=CODECS, cases_per_shard=2)
    ds = ShardDataset(tmp_path / "ds")
    c = ds.load("Run1", verify=True)
    assert set(c.fields) == {"displacement", "von_mises_stress", "equivalent_plastic_strain", "shell_thickness"}
    assert c.fields["displacement"].shape == (3, 6, 3) and c.fields["shell_thickness"].shape == (1, 6, 1)
    np.testing.assert_allclose(c.fields["displacement"][2], -10.0, atol=0.01)
    assert c.meta["field_locations"]["von_mises_stress"] == "cell"
    assert c.kpis == {"max_crush_mm": 200.0} and c.curves["crush_history_mm"].shape == (3, 2)
    assert c.params["beam_shell_thickness"] == 1.2
    assert ds.manifest["licence"] == "CC-BY-NC-4.0" and ds.manifest["commercial_use"] is False
    assert ds.mesh("bumperbeam_v1")["cells"].tolist()[1] == [1, 2, 5, -1]
