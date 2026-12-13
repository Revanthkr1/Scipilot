"""Retrieval: neighbour choice, scaling, summaries, and the model consuming retrieved context."""
import numpy as np
import torch
from test_model_v0 import SMALL, geometry

from scipilot.model.retrieval import Retriever, resample, retrieve_for, summarise
from scipilot.model.train_v0 import CaseData, evaluate, fit_scales, train
from scipilot.model.v0 import CrashModelV0, GeometryTensors

PARAMS = {"a": {"t": 1.2, "y": -400.0, "v": -5.0}, "b": {"t": 1.3, "y": -380.0, "v": -5.0},
          "c": {"t": 2.0, "y": 400.0, "v": -5.0}, "d": {"t": 1.25, "y": 300.0, "v": -5.0}}


def test_neighbours_scaled_never_self_and_constant_params_ignored():
    r = Retriever(PARAMS, ["t", "y", "v"])
    assert not r.active[2]                                        # velocity never varies
    assert [i for i, _ in r.neighbours(PARAMS["a"], k=2, exclude="a")] == ["b", "d"]
    assert "a" not in [i for i, _ in r.neighbours(PARAMS["a"], k=3, exclude="a")]
    assert r.neighbours({"t": 1.2, "y": -400.0, "v": -5.0}, k=1)[0] == ("a", 0.0)   # a new design may match exactly


def test_resample_and_summary():
    t = np.array([0.0, 10.0, 20.0])
    np.testing.assert_allclose(resample(t, np.array([0.0, 1.0, 2.0]), 20.0, 4), [0.5, 1.0, 1.5, 2.0])
    g, rig = geometry()
    T = np.arange(0, 101, 10.0)
    U = np.zeros((len(T), len(g.coords), 3))
    U[:, :, 0] = -T[:, None]                                      # pure rigid translation
    s = summarise(U, T, g, 100.0, n_times=10)
    np.testing.assert_allclose(s.rigid[:, 0], -T[1:])
    np.testing.assert_allclose(s.patch_hist, 0.0, atol=1e-9)      # no deformation relative to the body


def test_model_learns_with_retrieved_context():
    torch.manual_seed(0)
    g, rig = geometry()
    X, T = g.coords, np.arange(0, 101, 10.0)

    def make(cid, k):
        r = -2.5 * T[:, None] * np.array([1, 0, 0]) * (1 - T[:, None] / (200 + 50 * k))
        crush = np.clip(150 - X[:, 0], 0, None) / 150 * T[:, None] / 100 * (20 + 10 * k)
        U = r[:, None, :] + np.stack([crush, 0 * crush, 0 * crush], -1)
        gf = np.zeros(16)
        gf[0] = k
        return CaseData(cid, U, T, np.ones((len(X), 1)), gf, np.array([-2.5, 0, 0])), {"k": float(k)}

    made = [make(f"c{k}", k) for k in range(4)]
    cases, params = [c for c, _ in made], {c.case_id: p for c, p in made}
    rt = Retriever(params, ["k"])
    summ = {c.case_id: summarise(c.U, c.times, g, 100.0) for c in cases}
    for c in cases:
        c.ret = retrieve_for(c.case_id, params[c.case_id], rt, summ, k=2)
        assert c.case_id not in c.ret.ids
    m = CrashModelV0(SMALL)
    valid = g.patch_of >= 0
    ds, rs = fit_scales(cases, rig, valid)
    m.d_scale.copy_(torch.tensor(ds))
    m.r_scale.copy_(torch.tensor(rs))
    G = GeometryTensors(g, "cpu")
    train(m, G, cases, rig, valid, torch.device("cpu"), steps=300, lr=3e-3, n_query=400, log=None, batch_cases=2)
    assert evaluate(m, G, cases, valid, torch.device("cpu"))["mean_position_error_mm"] < 3.0
