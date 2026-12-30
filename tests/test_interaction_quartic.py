"""Products of four inputs for the degree-four bets."""

import numpy as np

from experiments.interaction_quartic import quart


def test_all_products_of_four_with_repetition():
    X = np.random.default_rng(0).standard_normal((50, 7))
    Q = quart(X)
    assert Q.shape == (50, 210)  # C(7 + 3, 4)
    target = X[:, 1] * X[:, 2] * X[:, 3] * X[:, 4]
    assert np.isclose(Q, target[:, None]).all(0).sum() == 1
    assert np.isclose(Q, (X[:, 0] ** 4)[:, None]).all(0).sum() == 1
