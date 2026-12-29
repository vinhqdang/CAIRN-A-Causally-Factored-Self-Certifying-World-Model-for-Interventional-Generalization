import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from cairn.envs.temporal_dbn import TemporalDBN
from cairn.temporal import (TemporalCairn, make_windows, structure_metrics,
                            _topo_order)

torch.set_num_threads(1)


def _random_acyclic_structure(model, rng):
    L, d, m = model.L, model.d, model.m
    A = (rng.random((L + 1, d, d)) < 0.4).astype(int)
    A[0] = np.triu(rng.random((d, d)) < 0.5, k=1).astype(int)  # acyclic by index
    for l in range(1, L + 1):
        np.fill_diagonal(A[l], 0)
    A[1] = np.maximum(A[1], np.eye(d, dtype=int))
    M = (rng.random((L, m, d)) < 0.4).astype(int)
    return A, M


def test_window_indexing_hand_built_series():
    d, m, L, T = 2, 1, 2, 6
    z = np.stack([np.array([10.0 * t, 10.0 * t + 1]) for t in range(T + 1)])
    a = np.array([[100.0 + t] for t in range(T)])
    dm = np.zeros((T, d))
    dm[2, 0] = 1.0  # z[3, 0] was intervened
    win = make_windows([{"z": z, "a": a, "do_mask": dm, "regime": 4}], L)
    assert win["x"].shape == (T - L + 1, d * (L + 1) + m * L)
    for row, s in enumerate(range(L, T + 1)):
        x = win["x"][row].numpy()
        expect = np.concatenate([z[s], z[s - 1], z[s - 2], [a[s - 1, 0]],
                                 [a[s - 2, 0]]])
        assert np.allclose(x, expect)
        assert np.allclose(win["y"][row].numpy(), z[s])
        assert np.allclose(win["w"][row].numpy(), 1 - dm[s - 1])
    assert int(win["regime"][0]) == 4
    assert win["w"][1, 0] == 0.0  # target s=3 for node 0 is intervened


def test_mask_correctness_masked_inputs_never_change_output():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    d, m, L = 5, 2, 2
    model = TemporalCairn(d, m, L=L, contemporaneous=True, hidden=16)
    x = torch.randn(300, d * (L + 1) + m * L)
    y = torch.randn(300, d)
    model._set_stats(x, y)
    A, M = _random_acyclic_structure(model, rng)
    model.set_structure(A, M)
    fixA, fixM = model.fixA.numpy(), model.fixM.numpy()
    base = model.predict(x)
    mask_in = model._mask_in(model.fixA, model.fixM)
    checked = 0
    for i in range(d):
        for c in range(model.D):
            if mask_in[i, c] == 0:
                xp = x.clone()
                xp[:, c] += 5.0  # perturb raw input column
                out = model.predict(xp)
                assert torch.equal(out[:, i], base[:, i]), (i, c)
                checked += 1
            else:
                xp = x.clone()
                xp[:, c] += 5.0
                if c != d + i:  # (self lag-1 may be diff-implied; no diff here)
                    assert not torch.equal(model.predict(xp)[:, i], base[:, i])
    assert checked > 0
    assert fixA.shape == (L + 1, d, d) and fixM.shape == (L, m, d)


def test_hard_structure_is_acyclic_and_cycles_rejected():
    torch.manual_seed(1)
    d = 8
    model = TemporalCairn(d, 3, L=2, contemporaneous=True)
    with torch.no_grad():
        model.logits_A.copy_(torch.randn_like(model.logits_A) * 5.0)
    A, M = model.hard_structure()
    order = _topo_order(A[0])  # raises if cyclic
    assert len(order) == d
    assert np.linalg.matrix_power(A[0], d).sum() == 0
    assert np.trace(A[0]) == 0
    cyc = np.zeros((2, 3, 3), dtype=int)
    cyc[0, 0, 1] = cyc[0, 1, 2] = cyc[0, 2, 0] = 1
    cyc[1] = np.eye(3, dtype=int)
    try:
        model.set_structure(cyc, np.zeros((1, 3, 3), dtype=int))
    except ValueError:
        pass
    else:
        raise AssertionError("cyclic structure was accepted")


def test_diff_vars_invariance_to_constant_shift():
    torch.manual_seed(2)
    rng = np.random.default_rng(2)
    d, m, L, k = 4, 2, 2, 1
    model = TemporalCairn(d, m, L=L, contemporaneous=True, hidden=16,
                          diff_vars=[k])
    x = torch.randn(400, d * (L + 1) + m * L) * 2.0 + 1.0
    y = torch.randn(400, d)
    model._set_stats(x, y)
    A, M = _random_acyclic_structure(model, rng)
    model.set_structure(A, M)
    c = 7.3
    xs = x.clone()
    for lag in range(L + 1):
        xs[:, lag * d + k] += c  # shift variable k at every lag
    q = model.predict(x)
    qs = model.predict(xs)
    assert torch.allclose(qs[:, k] - q[:, k], torch.full_like(q[:, k], c),
                          atol=1e-3)
    # Without diff_vars the same shift changes the output of the node.
    plain = TemporalCairn(d, m, L=L, contemporaneous=True, hidden=16)
    plain._set_stats(x, y)
    plain.set_structure(A, M)
    dq = plain.predict(xs)[:, k] - plain.predict(x)[:, k]
    assert not torch.allclose(dq, torch.full_like(dq, c), atol=1e-3)


def test_nodes_only_fitting_leaves_other_nodes_bit_identical():
    torch.manual_seed(3)
    rng = np.random.default_rng(3)
    env = TemporalDBN(d=6, m=2, L=2, n_contemp=2, seed=3)
    win = make_windows(env.dataset(4, 60, seed=3), 2)
    model = TemporalCairn(6, 2, L=2, contemporaneous=True, hidden=16)
    A, M = _random_acyclic_structure(model, rng)
    model.set_structure(A, M)
    names = ["W1", "b1", "W2", "b2", "W3", "b3"]
    before = {n: getattr(model, n).detach().clone() for n in names}
    sel = [2, 5]
    model.fit_mechanisms(win, steps=15, nodes=sel, batch=128, seed=1)
    others = [i for i in range(6) if i not in sel]
    changed_sel = False
    for n in names:
        now = getattr(model, n).detach()
        assert torch.equal(now[others], before[n][others]), n
        if not torch.equal(now[sel], before[n][sel]):
            changed_sel = True
    assert changed_sel


def test_rollout_shapes_and_do_values():
    torch.manual_seed(4)
    d, m, L = 4, 2, 2
    model = TemporalCairn(d, m, L=L, contemporaneous=True, hidden=16)
    model._set_stats(torch.randn(100, d * (L + 1) + m * L), torch.randn(100, d))
    A = np.zeros((L + 1, d, d), dtype=int)
    A[1] = np.eye(d, dtype=int)
    A[0, 0, 1] = 1
    model.set_structure(A, np.zeros((L, m, d), dtype=int))
    gen = torch.Generator().manual_seed(0)
    out = model.rollout(np.zeros((L, d)), np.zeros((L - 1, m)),
                        np.zeros((5, m)), n_samples=32, do={2: 0.75},
                        generator=gen)
    assert out.shape == (32, 5, d)
    assert torch.all(out[:, 0, 2] == 0.75)
    assert torch.isfinite(out).all()


def test_structure_metrics_basic():
    A = np.zeros((3, 4, 4), dtype=int)
    A[1] = np.eye(4, dtype=int)
    A[1, 0, 1] = 1
    A[2, 2, 3] = 1
    A[0, 1, 2] = 1
    M = np.zeros((2, 2, 4), dtype=int)
    M[0, 0, 1] = 1
    sm = structure_metrics(A, M, A, M)
    for key in ["lagged", "contemp", "action", "summary"]:
        assert sm[key]["f1"] == 1.0 and sm[key]["shd"] == 0
    # self lag-1 must not count in "lagged"; padding handles fewer lags
    A_small = A[:2].copy()  # drops the lag-2 edge 2 -> 3: one lagged FN
    sm2 = structure_metrics(A_small, M, A, M)
    assert sm2["lagged"]["fn"] == 1 and sm2["lagged"]["fp"] == 0
    assert sm2["contemp"]["f1"] == 1.0


def test_env_shapes_and_graph():
    env = TemporalDBN(d=5, m=2, L=1, n_contemp=0, seed=5)
    assert env.A_true.shape == (2, 5, 5)
    assert env.M_true.shape == (1, 2, 5)
    assert env.A_true[0].sum() == 0
    assert all(env.A_true[1, i, i] == 1 for i in range(5))
    ep = env.rollout(20, shift={"nodes": [1], "gain": 1.6, "start": 10}, p_do=0.3,
                     rng=np.random.default_rng(0))
    assert ep["z"].shape == (21, 5) and ep["a"].shape == (20, 2)
    assert ep["do_mask"].shape == (20, 5)
    eps = env.dataset(6, 10, regimes=[None, {"nodes": [0], "gain": -1.0}], seed=1)
    assert [e["regime"] for e in eps] == [0, 1, 0, 1, 0, 1]
    env2 = TemporalDBN(d=6, m=2, L=3, n_contemp=5, noise="laplace", seed=6)
    assert env2.A_true.shape == (4, 6, 6)
    order = _topo_order(env2.A_true[0])
    assert len(order) == 6
    assert env2.A_true[0].sum() == 5


def test_learning_sanity_structure_f1():
    torch.manual_seed(0)
    env = TemporalDBN(d=8, m=3, L=2, n_lag1=1, n_lag2=1, n_contemp=4, seed=0)
    win = make_windows(env.dataset(40, 100, p_do=0.05, seed=1), 2)
    val = make_windows(env.dataset(40, 100, p_do=0.05, seed=2), 2)
    model = TemporalCairn(8, 3, L=2, contemporaneous=True)
    model.fit_structure(win, steps=3000, lr_struct=3e-2)
    A, M = model.hard_structure()
    model.set_structure(A, M)
    model.fit_mechanisms(win, steps=3000)
    A2, M2 = model.prune(val, alpha=0.001)
    sm = structure_metrics(A2, M2, env.A_true, env.M_true)
    print("structure F1:", {k: round(v["f1"], 3) for k, v in sm.items()})
    assert sm["summary"]["f1"] > 0.5
    assert sm["contemp"]["f1"] > 0.3
