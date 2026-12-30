import numpy as np
from scipy.stats import norm

from cairn.edge_gate import (PayoffBand, edge_payoffs, gate_log_wealth, gate_weights,
                             mixture_log_wealth, pit_payoffs)
from cairn.egate_mixture import run_gate


def test_matches_the_ordinary_gate():
    U = np.random.default_rng(0).random((300, 3)) ** 1.1
    c, e = np.full((3, 2), .02), np.full((3, 2), .05)
    a = run_gate(U, "mixture", centre=c, eps=e)["log_wealth"]
    G = pit_payoffs(U).reshape(1, 300, 6)
    b = gate_log_wealth(mixture_log_wealth(G, c.ravel(), e.ravel()),
                        np.repeat(range(3), 2), np.full(6, .5))[0]
    assert np.abs(a - b).max() < 1e-10


def test_payoffs_are_bounded_and_centred_given_inputs():
    r = np.random.default_rng(1)
    g = edge_payoffs(r.random(200_000), np.full((200_000, 1), 3.), 0., 1.)
    assert np.abs(g).max() <= 1 and abs(g.mean()) < 5e-3


def _streams(rho, seed, E=100, T=1500):
    r = np.random.default_rng(seed)
    x = r.normal(size=(E, T))
    u = norm.cdf(rho * x + np.sqrt(1 - rho ** 2) * r.normal(size=(E, T)))
    return pit_payoffs(u), edge_payoffs(u, x[..., None], 0., 1.)


def test_edge_bets_see_a_change_that_keeps_the_pit_uniform():
    P, G = _streams(.5, 2)
    g3 = np.zeros(3, int)
    pit = gate_log_wealth(mixture_log_wealth(P), g3[:2], np.full(2, .5))
    both = gate_log_wealth(mixture_log_wealth(np.concatenate([P, G], -1)), g3,
                           gate_weights(g3, [0, 0, 1]))
    assert (pit.max((1, 2)) >= np.log(20)).mean() <= .1
    assert (both.max((1, 2)) >= np.log(20)).all()


def test_false_alarms_of_the_combined_gate():
    P, G = _streams(0., 3, E=400, T=600)
    g3 = np.zeros(3, int)
    W = gate_log_wealth(mixture_log_wealth(np.concatenate([P, G], -1)), g3,
                        gate_weights(g3, [0, 0, 1]))
    assert (W.max((1, 2)) >= np.log(20)).mean() <= .08


def test_weights_and_band():
    g, e = np.array([0, 0, 0, 0, 1, 1]), np.array([0, 0, 1, 1, 0, 0])
    w = gate_weights(g, e)
    assert np.allclose(w, [.25, .25, .25, .25, .5, .5])
    r = np.random.default_rng(4)
    H = pit_payoffs(r.random((40, 300, 2))).reshape(40, 300, 4)
    b = PayoffBand([0, 0, 1, 1], np.full(4, .5)).fit(H[:20], H[20:])
    assert b.certified and b.path(H[:3]).shape == (3, 300, 2)


def test_sparse_copies_are_few_and_nearly_as_fast():
    r = np.random.default_rng(5)
    G = np.clip(r.normal(0, .4, (30, 3000, 1)), -1, 1)
    G[:, 2000:] = np.clip(G[:, 2000:] + .25, -1, 1)
    full = mixture_log_wealth(G, eps=.03)
    sparse = mixture_log_wealth(G, eps=.03, life=4)
    t = [(w[..., 0] >= np.log(20)).argmax(1) for w in (full, sparse)]
    assert (np.median(t[0]) >= 2000) and np.median(t[1]) - np.median(t[0]) < 60


def test_gradient_effect_of_a_small_loss():
    import torch
    from cairn.diagnosis import edge_effects, gradient_effects
    from cairn.temporal import TemporalCairn, make_windows
    ep = {"z": r_(200, 2), "a": r_(199, 1), "do_mask": np.zeros((199, 2)), "regime": 0}
    w = make_windows([ep], 1)
    torch.manual_seed(0)
    m = TemporalCairn(2, 1, L=1, hidden=16)
    A = np.ones((2, 2, 2), int)
    A[0] = 0
    m.set_structure(A, np.ones((1, 1, 2), int))
    m.fit_mechanisms(w, steps=50)
    idx, _, q, sd = edge_effects(m, w["x"], 0)
    G = gradient_effects(m, w["x"], 0, idx)
    xs, mask, h = m._std_x(w["x"]), m._mask_in(*m._eval_masks()), 1e-2
    for c, j in enumerate(idx):
        up, dn = xs.clone(), xs.clone()
        up[:, j] *= 1 + h
        dn[:, j] *= 1 - h
        with torch.no_grad():
            fd = (m._mlp(up, mask) - m._mlp(dn, mask))[:, 0, 3].numpy() / (2 * h) / sd
        assert np.abs(fd - G[:, c]).max() < 2e-2


def test_band_path_with_life_is_the_mixture_with_life():
    G = np.clip(np.random.default_rng(6).normal(0, .4, (5, 1500, 2)), -1, 1)
    b = PayoffBand(np.zeros(2, int), np.full(2, .5), life=4)
    b.centre, b.scale, b.width = np.full(2, .02), np.full(2, .01), 2.
    h = b.halfwidth(b.width)
    want = gate_log_wealth(mixture_log_wealth(G, b.centre, h, 25, life=4), np.zeros(2, int),
                           np.full(2, .5)) / np.log(20)
    assert np.allclose(b.path(G), want, atol=1e-12)
    no_life = gate_log_wealth(mixture_log_wealth(G, b.centre, h, 25), np.zeros(2, int),
                              np.full(2, .5)) / np.log(20)
    assert not np.allclose(b.path(G), no_life)


def r_(*shape):
    return np.random.default_rng(shape[0]).normal(size=shape)
