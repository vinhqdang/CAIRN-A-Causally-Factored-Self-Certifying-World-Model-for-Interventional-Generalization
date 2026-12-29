"""Tests for cairn/stable_rca.py (StableRCA). Each CatBoost fit is capped at 60 iterations
here to keep the file well under 40 s; the library default is 200."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch

from cairn import stable_rca as S
from cairn.envs.temporal_dbn import TemporalDBN

torch.set_num_threads(1)


def _tabular_pair(seed=0, n=1200):
    """Chain X0 -> X1 -> X2 plus an independent X3. Anomaly: X1 is set to a new
    distribution (a do-style intervention), so X1's marginal shifts, X2's marginal shifts
    only through X1, and X3 is untouched."""
    rng = np.random.default_rng(seed)

    def draw(n, shift):
        x0 = rng.normal(0, 1, n)
        x1 = rng.normal(2.0, 1.0, n) if shift else 0.8 * x0 + rng.normal(0, 0.5, n)
        x2 = 0.9 * x1 + rng.normal(0, 0.4, n)
        x3 = rng.normal(0, 1, n)
        return np.column_stack([x0, x1, x2, x3])

    return draw(n, False), draw(n, True)


def test_tabular_root_cause_ranks_first_and_non_candidates_are_neg_inf():
    normal, anomalous = _tabular_pair(seed=0)
    scores, info = S.stable_rca(normal, anomalous, alpha=0.05, q=0.15, seed=0, iters=60,
                                return_info=True)
    assert scores.shape == (4,)
    assert 1 in info["candidates"]
    # X3 has no marginal shift, so it is not a candidate and must get -inf
    assert scores[3] == -np.inf
    # X0 is upstream and unchanged in distribution: never a candidate
    assert scores[0] == -np.inf
    assert int(np.argmax(scores)) == 1
    assert scores[1] > 0


def test_tabular_scores_are_deterministic_for_fixed_seed():
    normal, anomalous = _tabular_pair(seed=1, n=600)
    a = S.stable_rca(normal, anomalous, seed=2, iters=40)
    b = S.stable_rca(normal, anomalous, seed=2, iters=40)
    assert np.array_equal(a, b)


def test_weight_helpers_normalise_and_clip():
    w = S._normalize_weights(np.array([1.0, 2.0, 1e6, 1e-9]))
    assert np.isclose(w.mean(), 1.0)
    assert np.all(w > 0)
    assert w.max() < 20.0                  # the 1e6 ratio is clipped, not allowed to dominate


def test_srdo_weights_flag_dependence():
    """Independent predictors: SRDO weights are near constant. Correlated predictors: the
    weights must vary (they down-weight rows that the joint over-represents)."""
    rng = np.random.default_rng(0)
    n = 800
    Xi = rng.normal(size=(n, 3))
    x = rng.normal(size=n)
    Xc = np.column_stack([x, x + 0.1 * rng.normal(size=n), rng.normal(size=n)])
    wi = S._srdo_weights(Xi, np.random.default_rng(1), 60, 0)
    wc = S._srdo_weights(Xc, np.random.default_rng(1), 60, 0)
    assert wc.std() > 2.0 * wi.std()


def test_ts_root_cause_is_top_ranked_on_planted_intervention():
    env = TemporalDBN(d=5, m=2, L=1, n_lag2=0, n_contemp=0, seed=0)
    normal = env.dataset(8, 60, p_do=0.0, seed=0)
    k = 2
    rng = np.random.default_rng(100)
    anomalous = [env.rollout(60, p_do=1.0, do_nodes=[k], rng=rng)]
    scores, info = S.stable_rca_ts(normal, anomalous, L=1, seed=0, iters=60, return_info=True)
    assert scores.shape == (5,)
    assert k in info["candidates"]
    assert int(np.argmax(scores)) == k
    non = [i for i in range(5) if i not in info["candidates"]]
    assert all(scores[i] == -np.inf for i in non)
