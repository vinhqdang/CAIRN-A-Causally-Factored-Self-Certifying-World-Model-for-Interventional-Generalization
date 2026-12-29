import math

import numpy as np

from cairn.tolerance import payoff_bias, payoff_tolerance


def test_bias_formula_matches_direct_simulation():
    r = np.random.default_rng(0)
    cal = np.sort(r.random(40))
    u, R = r.random(2_000_000), r.random(2_000_000)
    v = (np.searchsorted(cal, u) + R) / 41
    want = [np.mean(2 * v - 1), np.mean(6 * (v - 0.5) ** 2 - 0.5)]
    assert np.allclose(payoff_bias(cal)[0], want, atol=2e-3)


def test_tolerance_covers_and_is_tighter_than_dkw():
    n, beta = 500, 0.05
    eps = payoff_tolerance(n, beta)
    b = np.abs(payoff_bias(np.random.default_rng(9).random((8000, n)))).max(1)
    assert abs(np.mean(b > eps) - beta) < 0.01
    assert eps < 2 * math.sqrt(math.log(2 / beta) / (2 * n))


def test_tolerance_matches_the_normal_limit_of_the_location_payoff():
    # sqrt(n) b_1 -> N(0, 1/3); the joint quantile is at least the marginal.
    n = 2000
    lim = 1.96 * math.sqrt(1 / 3 / n)
    assert lim * 0.97 < payoff_tolerance(n) < lim * 1.15


def test_tuned_tolerance_is_the_smallest_quiet_one():
    from cairn.tolerance import tune_tolerance
    f = {0.1: 0.3, 0.2: 0.04, 0.3: 0.0}
    assert tune_tolerance(f.get) == 0.2
    assert tune_tolerance(lambda e: 1.0) == 0.3
