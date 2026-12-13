"""MeshGraphNet maths, data pipeline and restartable training on tiny synthetic graphs."""
import numpy as np
import pytest
import torch

from scipilot.physics_ai.data import (POLE_RADIUS, POLE_X, SharedMeshFrames, Standardizer,
                                      node_part_multi_hot, pole_features)
from scipilot.physics_ai.meshgraphnet import MeshGraphNet, ProcessorBlock
from scipilot.physics_ai.train import TrainConfig, evaluate, fit, predict_runs

@pytest.fixture
def f64():
    """float64 for exact maths checks, restored afterwards (no global side effect)."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def test_processor_block_matches_hand_loop(f64):
    torch.manual_seed(0)
    blk = ProcessorBlock(hidden=4, layers=2, aggregation="sum")
    h, g = torch.randn(3, 4), torch.randn(4, 4)
    ei = torch.tensor([[0, 1, 2, 0], [1, 2, 0, 2]])
    h_new, g_new = blk(h, g, ei)
    for k in range(4):
        s, r = ei[:, k]
        expect = g[k] + blk.edge_mlp(torch.cat([g[k], h[s], h[r]]))
        torch.testing.assert_close(g_new[k], expect)
    for j in range(3):
        m = sum((g_new[k] for k in range(4) if ei[1, k] == j), torch.zeros(4))
        torch.testing.assert_close(h_new[j], h[j] + blk.node_mlp(torch.cat([h[j], m])))


def test_mlp_has_paper_depth_and_matches_physicsnemo_parameter_count():
    from scipilot.physics_ai.meshgraphnet import count_parameters, mlp
    assert sum(isinstance(m, torch.nn.Linear) for m in mlp(4, 8, 2, layers=2)) == 3   # 2 hidden + output
    # PhysicsNeMo 2.2.2 MeshGraphNet(16, 8, 3) with defaults has 2,334,339 parameters (measured on Kaggle)
    assert count_parameters(MeshGraphNet(16, 8, 3)) == 2_334_339


def test_mean_aggregation_divides_by_in_degree(f64):
    torch.manual_seed(0)
    blk = ProcessorBlock(4, 2, "mean")
    h, g = torch.randn(2, 4), torch.randn(2, 4)
    ei = torch.tensor([[0, 0], [1, 1]])                 # two messages into node 1
    h_new, g_new = blk(h, g, ei)
    torch.testing.assert_close(h_new[1], h[1] + blk.node_mlp(torch.cat([h[1], g_new.mean(0)])))
    with pytest.raises(ValueError):
        ProcessorBlock(4, 2, "max")


def test_model_is_node_permutation_equivariant(f64):
    torch.manual_seed(0)
    model = MeshGraphNet(5, 3, 2, hidden=8, steps=3)
    x, ei = torch.randn(6, 5), torch.tensor([[0, 1, 2, 3, 4, 5, 1], [1, 2, 3, 4, 5, 0, 4]])
    e = torch.randn(ei.shape[1], 3)
    perm = torch.randperm(6)
    inv = torch.argsort(perm)
    out = model(x, e, ei)
    out_p = model(x[perm], e, inv[ei])                  # relabel nodes, same edges
    torch.testing.assert_close(out_p, out[perm])


# ------------------------------------------------------------------ data pipeline
def toy_data(R=4, T=3, val_scale=1.0):
    coords = np.array([[0, -1, 0], [0, 1, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], float)   # last = virtual
    N = 4
    times = np.arange(T) * 10.0
    rng = np.random.default_rng(0)
    U = rng.normal(size=(R, T, N, 3)).astype(np.float32)
    U[:, 0] = 0
    U[-1] *= val_scale                                 # last run is validation
    edges = np.array([[0, 1, 2, 2], [2, 2, 3, 4]])
    return SharedMeshFrames(
        U=U, times=times, run_ids=[f"R{i}" for i in range(R)], train_ids=[f"R{i}" for i in range(R - 1)],
        coords=coords, part_onehot=np.eye(5, 7, dtype=np.float32), flags=np.zeros((5, 2), np.float32),
        thickness=np.full((R, N), 1.5, np.float32), pole_y=np.linspace(-1, 1, R), edges=edges,
        edge_type=np.array([0, 0, 2, 1]), loss_mask=np.array([1, 1, 1, 1, 0]))


def test_normalisation_uses_training_runs_only():
    a, b = toy_data(val_scale=1.0), toy_data(val_scale=1000.0)
    np.testing.assert_allclose(a.target_norm.std, b.target_norm.std)
    np.testing.assert_allclose(a.node_norm.mean, b.node_norm.mean)


def test_batch_shapes_offsets_and_roundtrip():
    d = toy_data()
    x, e, ei, y, mask = d.batch([(0, 1), (2, 2)], torch.device("cpu"))
    assert x.shape == (10, d.n_node_in) and y.shape == (10, 3) and e.shape == (16, d.n_edge_in)
    assert ei.max().item() == 9 and ei[:, 8:].min().item() >= 5          # 2nd copy offset by Nv
    assert mask.tolist() == [1, 1, 1, 1, 0] * 2
    np.testing.assert_allclose(d.to_mm(y.numpy().reshape(2, 5, 3))[0], d.U[0, 1], atol=1e-5)
    assert d.samples(["R0"]) == [(0, 1), (0, 2)]                        # t=0 is not a sample


def test_helpers():
    f = pole_features(np.array([[POLE_X + POLE_RADIUS + 3.0, 5.0, 0.0]]), pole_y=5.0)
    np.testing.assert_allclose(f, [[0.0, 3.0]])
    s = Standardizer.fit(np.array([[1.0, 7.0], [3.0, 7.0]]), axes=0)
    assert s.constant == [1] and s.std[1] == 1.0
    oh = node_part_multi_hot(3, np.array([0, 2, 4]), np.array([0, 1, 1, 2]), np.array([4, 10, -1][:2]),
                             {4: "crash_box_upper", 10: "BumperBeam_rear"})
    assert oh[1].sum() == 2 and oh[0].sum() == 1                      # node 1 on a part boundary


# ------------------------------------------------------------------ training
def test_fit_learns_resumes_identically_and_evaluates(tmp_path):
    assert torch.get_default_dtype() == torch.float32
    d = toy_data()
    cfg = TrainConfig(hidden=8, steps=2, epochs=6, batch_size=2, lr=3e-3, amp=False, eval_every=3)
    mask = np.ones(d.N, bool)
    fit(cfg, d, ["R0", "R1", "R2"], ["R3"], tmp_path / "a", mask, torch.device("cpu"), log=lambda *_: None)
    logs = [l for l in (tmp_path / "a" / "log.jsonl").read_text().splitlines()]
    assert len(logs) == 6
    # interrupted after 1 epoch (budget 0 min), resumed with a larger budget -> same weights
    fit(TrainConfig(**{**cfg.__dict__, "max_minutes": 0.0}), d, ["R0", "R1", "R2"], ["R3"],
        tmp_path / "b", mask, torch.device("cpu"), log=lambda *_: None)
    fit(cfg, d, ["R0", "R1", "R2"], ["R3"], tmp_path / "b", mask, torch.device("cpu"), log=lambda *_: None)
    wa = torch.load(tmp_path / "a" / "last.pt", weights_only=False)["model"]
    wb = torch.load(tmp_path / "b" / "last.pt", weights_only=False)["model"]
    for k in wa:
        torch.testing.assert_close(wa[k], wb[k])
    with pytest.raises(ValueError, match="different config"):
        fit(TrainConfig(**{**cfg.__dict__, "hidden": 16}), d, ["R0"], ["R3"], tmp_path / "b", mask,
            torch.device("cpu"), log=lambda *_: None)
    # predictions: t=0 exactly zero, mm units, evaluate returns aggregates
    from scipilot.physics_ai.train import build_model
    model = build_model(cfg, d)
    model.load_state_dict(torch.load(tmp_path / "a" / "best.pt", weights_only=False)["model"])
    p = predict_runs(model, d, ["R3"], torch.device("cpu"), amp=False)["R3"]
    assert p.shape == (3, 4, 3) and np.all(p[0] == 0)
    assert evaluate(model, d, ["R3"], torch.device("cpu"), mask, amp=False)["n_cases"] == 1


def test_mm_loss_is_proportional_to_squared_error_in_mm():
    from scipilot.physics_ai.train import axis_weights, masked_mse
    d = toy_data()
    w = axis_weights(TrainConfig(loss="mm"), d, torch.device("cpu"))
    assert axis_weights(TrainConfig(), d, torch.device("cpu")) is None
    std = torch.tensor(np.asarray(d.target_norm.std, float), dtype=torch.float32)
    a, b, mask = torch.randn(5, 3), torch.randn(5, 3), torch.tensor([1., 1., 1., 1., 0.])
    mm = (((a - b) * std) ** 2).sum(-1)                                  # squared Euclidean error in mm
    expect = (mm * mask).sum() / mask.sum() / (std ** 2).sum()
    torch.testing.assert_close(masked_mse(a, b, mask, w), expect)
    with pytest.raises(ValueError):
        axis_weights(TrainConfig(loss="huber"), d, torch.device("cpu"))