import types

import numpy as np
import torch

import experiments.closed_loop as CL
from cairn.baselines import cusum_path, tune_cusum
from cairn.edge_gate import PayoffBand, gate_weights
from cairn.temporal import TemporalCairn, make_windows
from experiments.closed_loop import (OFF, ON, Node, cusum1, cusum_first, losses, loop, rank,
                                     rls, stream)
from experiments.input_gate import Motor, Synthetic


def test_streams_carry_their_true_mean_and_faults():
    for S in (Synthetic("even", np.random.default_rng(0)), Motor(None)):
        a, b = S.faults[0], S.faults[-1]
        w, mean, sd = stream(S, np.random.default_rng(1), [a, b])
        r = (w["y"].numpy() - mean) / sd
        assert np.abs(r.mean(0)).max() < .05 and np.abs(r.std(0) - 1).max() < .03
        h, mh, _ = stream(S, np.random.default_rng(1), [])
        assert np.allclose(mean[:ON[0]], mh[:ON[0]])
        i = S.target(a)[0]
        assert np.abs(mean[ON[0]:OFF, i] - mh[ON[0]:OFF, i]).max() > .05


def test_rank_is_uniform_and_losses_match_the_definition():
    r = np.random.default_rng(2)
    u = rank(r.normal(size=2000), r.normal(size=20000), r)
    assert abs(u.mean() - .5) < .03 and 0 < u.min() and u.max() < 1
    assert np.isclose(losses(np.zeros((1, 7)), [1.])[0], .5)


def test_rls_uses_only_the_past():
    r = np.random.default_rng(7)
    n = 300
    q0, X, y = r.normal(size=(n, 7)), r.normal(size=(n, 2)), r.normal(size=n)
    base = rls(q0, np.ones(n), X, y, .99)
    for t in (0, 50, 200):
        y2 = y.copy()
        y2[t] += 5.
        new = rls(q0, np.ones(n), X, y2, .99)
        assert np.array_equal(base[:t + 1], new[:t + 1])
        assert not np.allclose(base[t + 1:], new[t + 1:])


def test_rls_recovers_a_linear_shift():
    r = np.random.default_rng(8)
    n = 3000
    X = np.clip(r.normal(size=(n, 1)), -4, 4)
    q0, sd0 = r.normal(size=(n, 7)), np.full(n, .5)
    y = q0[:, 3] + sd0 * (.3 + .8 * X[:, 0]) + .05 * r.normal(size=n)
    out = rls(q0, sd0, X, y, .999)
    pred = (out[:, 3] - q0[:, 3]) / sd0
    assert np.abs(pred[-500:] - (.3 + .8 * X[-500:, 0])).mean() < .05


def test_cusum_closed_form_is_cusum_path_and_restarts_from_zero():
    r = np.random.default_rng(9)
    x = r.normal(size=(1500, 2))
    th = tune_cusum([r.normal(size=(1000, 2)) for _ in range(10)], .95)
    p = cusum_path(x, th)
    for k in range(2):
        q = cusum1(x[:, k], th["abs_mean"][k], th["abs_sd"][k], th["scale"][:, k],
                   th["threshold"][k])
        assert np.allclose(q, p[:, k])
    z = r.normal(size=1500)
    z[:200] += 4.
    one = {k: (v[:, :1] if k == "scale" else v[:1]) for k, v in th.items()}
    full = cusum_path(z[:, None], one)[:, 0]
    assert full[300] > 1
    assert cusum_first(z[300:], th, 1., 0) > 50


def test_cusum_alarms_a_mean_shift():
    r = np.random.default_rng(10)
    th = tune_cusum([r.normal(size=(1000, 2)) for _ in range(20)], .95)
    x = r.normal(size=(2000, 2))
    x[1000:, 0] += 1.5
    assert 1000 <= cusum_first(x[:, 0], th, 1., 0) < 1100


def tiny_nodes(shift):
    """Two nodes of a small model, with every input an edge candidate, and a band
    over their no-signature payoffs."""
    r = np.random.default_rng(3)
    ep = {"z": r.normal(size=(1201, 2)), "a": r.normal(size=(1200, 1)),
          "do_mask": np.zeros((1200, 2)), "regime": 0}
    w = make_windows([ep], 1)
    torch.manual_seed(0)
    m = TemporalCairn(2, 1, L=1, hidden=16)
    A = np.ones((2, 2, 2), int)
    A[0] = 0
    m.set_structure(A, np.ones((1, 1, 2), int))
    m.fit_mechanisms(w, steps=50)
    pay = types.SimpleNamespace(eff=[([0, 1], None)] * 2, stat=[(np.zeros(2), np.ones(2))] * 2,
                                cut=lambda xs, i, idx: np.zeros((len(xs), len(idx))))
    y = m._std_y(w["x"], w["y"]).numpy() + shift
    nodes = [Node(m, pay, w, i, y) for i in range(2)]
    g = np.repeat([0, 1], 7)
    e = np.tile([0, 0] + [1] * 5, 2)
    G = r.uniform(-.5, .5, (6, 1200, 14))
    band = PayoffBand(g, gate_weights(g, e), life=4).fit(G[:3], G[3:])
    band.centre = np.full(14, .05)
    mon = types.SimpleNamespace(sorted=np.sort(r.uniform(size=(2000, 2)), axis=0))
    return nodes, band, mon


def test_no_signatures_never_uses_the_cut_effects(monkeypatch):
    monkeypatch.setattr(CL, "T", 1200)
    nodes, band, mon = tiny_nodes(3.)
    strip = lambda ev: [{k: v for k, v in e.items() if k != "seconds"} for e in ev]
    used, ev = loop(nodes, band, mon, "no signatures", 1, False)
    assert sum(len(e) for e in ev) > 0
    for n in nodes:
        n.C, n.G = np.full_like(n.C, np.nan), np.full_like(n.G, np.nan)
        n.stat = (np.full(2, np.nan), np.full(2, np.nan))
    used2, ev2 = loop(nodes, band, mon, "no signatures", 1, False)
    assert all(np.array_equal(a, b) for a, b in zip(used, used2))
    assert all(strip(a) == strip(b) for a, b in zip(ev, ev2))
