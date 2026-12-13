"""Model v0 on synthetic meshes: geometry, shapes, size, invariances, and learning one case."""
import numpy as np
import pytest
import torch

from scipilot.model.geometry import build_geometry
from scipilot.model.train_v0 import CaseData, evaluate, fit_scales, split_targets, train
from scipilot.model.v0 import CrashModelV0, GeometryTensors, ModelConfig

SMALL = ModelConfig(width=64, depth=2, heads=4, slices=8, mlp_ratio=2, dec_layers=1, dec_hidden=128, rigid_hidden=128)


def plate(nx=40, ny=10):
    xs, ys = np.meshgrid(np.linspace(0, 1000, nx), np.linspace(0, 200, ny))
    X = np.c_[xs.ravel(), ys.ravel(), np.zeros(nx * ny)]
    cells = np.array([[i * nx + j, i * nx + j + 1, i * nx + j + nx + 1, i * nx + j + nx]
                      for i in range(ny - 1) for j in range(nx - 1)])
    part = np.where(X[cells[:, 0], 0] < 500, 1, 2)
    return X, cells, part


def geometry(patch_size=16, exclude=()):
    X, cells, part = plate()
    rig = np.where(X[:, 0] > 950)[0]
    return build_geometry(X, cells, part, joints=[[0, 39]], rigid_groups=[rig], rigid_mass=[500.0],
                          patch_size=patch_size, exclude_nodes=exclude), rig


def test_patches_stay_inside_parts_and_have_target_size():
    g, _ = geometry(patch_size=16, exclude=[5])
    ok = g.patch_of >= 0
    assert (g.patch_part[g.patch_of[ok]] == g.node_part[ok]).all()           # never across parts
    assert g.patch_of[5] == -1 and g.node_part[5] == -1                       # excluded node
    sizes = np.bincount(g.patch_of[ok])
    assert sizes.min() >= 4 and abs(sizes.mean() - 16) < 4
    g2, _ = geometry(patch_size=16, exclude=[5])
    assert np.array_equal(g.patch_of, g2.patch_of)                            # deterministic


def test_full_size_model_parameters_and_shapes():
    m = CrashModelV0()
    assert 12e6 < m.n_parameters() < 18e6                                     # "about 15M"
    g, _ = geometry()
    G = GeometryTensors(g, "cpu")
    out = m(G, torch.ones(len(g.coords), 1), torch.zeros(16), torch.arange(50), torch.tensor([0.0, 0.5, 1.0]))
    assert out["field"].shape == (3, 50, 3) and out["rigid"].shape == (1, 3, 3)
    assert torch.all(out["field"][0] == 0) and torch.all(out["rigid"][:, 0] == 0)   # nothing moves at t = 0


def test_patch_relabelling_does_not_change_predictions():
    torch.manual_seed(0)
    m = CrashModelV0(SMALL).eval()
    g, _ = geometry()
    perm = np.random.default_rng(1).permutation(len(g.patch_centroid))
    inv = np.argsort(perm)
    h = build_geometry.__globals__["MeshGeometry"](**{**g.__dict__})
    h.patch_centroid, h.patch_part = g.patch_centroid[perm], g.patch_part[perm]
    h.patch_of = np.where(g.patch_of >= 0, inv[np.maximum(g.patch_of, 0)], -1)
    h.knn_patches = inv[g.knn_patches]
    args = (torch.ones(len(g.coords), 1), torch.zeros(16), torch.arange(0, 400, 7), torch.tensor([0.3, 1.0]))
    a, b = m(GeometryTensors(g, "cpu"), *args), m(GeometryTensors(h, "cpu"), *args)
    torch.testing.assert_close(a["field"], b["field"], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(a["rigid"], b["rigid"], rtol=1e-4, atol=1e-5)


def test_rigid_deformation_split():
    U = np.random.default_rng(0).normal(size=(3, 10, 3))
    r, d = split_targets(U, [1, 2])
    np.testing.assert_allclose(r, U[:, [1, 2]].mean(1))
    np.testing.assert_allclose(d[:, [1, 2]].mean(1), 0, atol=1e-12)


@pytest.mark.parametrize("known_v0", [False, True])
def test_learns_one_synthetic_crash(known_v0):
    torch.manual_seed(0)
    g, rig = geometry()
    X, T = g.coords, np.arange(0, 101, 10.0)
    r = -2.5 * T[:, None] * np.array([1, 0, 0]) * (1 - T[:, None] / 250)      # starts at -2.5 mm/ms
    crush = np.clip(150 - X[:, 0], 0, None) / 150 * T[:, None] / 100 * 40
    U = r[:, None, :] + np.stack([crush, 0 * crush, 0 * crush], -1)
    case = CaseData("c", U, T, np.ones((len(X), 1)), np.zeros(16), np.array([-2.5, 0, 0]) if known_v0 else None)
    m = CrashModelV0(SMALL)
    valid = g.patch_of >= 0
    ds, rs = fit_scales([case], rig, valid)
    m.d_scale.copy_(torch.tensor(ds))
    m.r_scale.copy_(torch.tensor(rs))
    G = GeometryTensors(g, "cpu")
    before = evaluate(m, G, [case], valid, torch.device("cpu"))["mean_position_error_mm"]
    train(m, G, [case], rig, valid, torch.device("cpu"), steps=300, lr=3e-3, n_query=400, log=None)
    after = evaluate(m, G, [case], valid, torch.device("cpu"))["mean_position_error_mm"]
    assert before > 5 and after < 2.0, (before, after)


def test_rigid_motion_starts_in_free_flight():
    torch.manual_seed(0)
    m = CrashModelV0(SMALL).eval()
    g, _ = geometry()
    G = GeometryTensors(g, "cpu")
    v0 = torch.tensor([-2.0, 0.0, 0.0])
    t = torch.tensor([0.0, 1e-3, 2e-3])
    r = m(G, torch.ones(len(g.coords), 1), torch.zeros(16), torch.arange(5), t, v0=v0)["rigid"][0]
    assert torch.all(r[0] == 0)
    torch.testing.assert_close((r[2] - r[1]) / 1e-3, v0, atol=5e-3, rtol=0)  # slope = initial velocity


def test_checkpoint_resume_gives_the_same_model(tmp_path):
    g, rig = geometry()
    T = np.arange(0, 101, 10.0)
    U = np.zeros((len(T), len(g.coords), 3))
    U[:, :, 0] = -2.0 * T[:, None] + np.clip(150 - g.coords[:, 0], 0, None)[None] * T[:, None] / 300
    case = CaseData("c", U, T, np.ones((len(g.coords), 1)), np.zeros(16), np.array([-2.0, 0, 0]))
    valid = g.patch_of >= 0
    G = GeometryTensors(g, "cpu")

    def fresh():
        torch.manual_seed(0)
        m = CrashModelV0(SMALL)
        ds, rs = fit_scales([case], rig, valid)
        m.d_scale.copy_(torch.tensor(ds))
        m.r_scale.copy_(torch.tensor(rs))
        return m

    kw = dict(steps=20, lr=1e-3, n_query=200, log=None, ckpt_every=5)
    a = fresh()
    train(a, G, [case], rig, valid, torch.device("cpu"), ckpt=tmp_path / "a.pt", **kw)
    b = fresh()
    train(b, G, [case], rig, valid, torch.device("cpu"), ckpt=tmp_path / "b.pt", max_minutes=1e-9, **kw)
    seen = []
    train(b, G, [case], rig, valid, torch.device("cpu"), ckpt=tmp_path / "b.pt",
          callback=lambda s, m: seen.append(s), callback_every=10, **kw)        # resumes after step 0
    # parallel CPU sums make two identical uninterrupted runs differ by ~1e-4 in some weights,
    # so compare at that level and on the predictions
    assert max(float((va - vb).abs().max()) for va, vb in zip(a.state_dict().values(), b.state_dict().values())) < 1e-3
    ea = evaluate(a, G, [case], valid, torch.device("cpu"))["mean_position_error_mm"]
    eb = evaluate(b, G, [case], valid, torch.device("cpu"))["mean_position_error_mm"]
    assert abs(ea - eb) < 1e-3 * max(ea, 1.0)
    assert seen == [9, 19]
