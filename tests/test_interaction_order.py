"""The k-way interaction benchmark and the limits of a nominal band."""

import numpy as np
import pytest
from scipy.stats import norm

from cairn.edge_gate import PayoffBand
from experiments.interaction_order import Order, cube, quad


def test_low_order_bets_have_mean_zero_and_the_right_product_does_not():
    rng = np.random.default_rng(0)
    S = Order(3, rng)
    a = rng.normal(size=(200_000, 6))
    g = 2 * norm.cdf(-0.7 / .25 * S.term(a) + rng.normal(size=len(a))) - 1
    z = lambda h: abs((g * h).mean()) / ((g * h).std() / np.sqrt(len(g)))
    low = np.tanh(np.c_[a, quad(a)])
    assert max(z(low[:, j]) for j in range(low.shape[1])) < 5
    assert z(np.tanh(a[:, 0] * a[:, 1] * a[:, 2])) > 50


def test_fault_changes_only_the_interaction():
    S = Order(3, np.random.default_rng(1))
    h, f = (S.roll(300, np.random.default_rng(2), ("interaction", 0), k, 100)
            for k in (1.0, 0.3))
    assert np.allclose(h["y"][:99], f["y"][:99])
    assert not np.allclose(h["y"][101:], f["y"][101:])
    assert cube(np.ones((2, 3))).shape == (2, 10)


def test_a_payoff_mean_near_one_has_no_band():
    G = np.full((4, 50, 1), 0.97)
    with pytest.raises(ValueError):
        PayoffBand([0], [1.0]).fit(G, G)
