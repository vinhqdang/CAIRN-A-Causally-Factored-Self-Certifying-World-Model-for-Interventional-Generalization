"""Tests for cairn/discovery_recent.py (SC3D, GS-SVAR, DOT).

Planted truth comes from ``cairn.envs.temporal_dbn.TemporalDBN``. Module-scoped fixtures run
each method once; the assertions reuse those outputs. Whole file runs in well under 40 s.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pytest
import torch

from cairn import discovery_recent as R
from cairn.envs.temporal_dbn import TemporalDBN
from cairn.temporal import structure_metrics

torch.set_num_threads(1)

SEED = 0


def _oracle(S_A, S_M, typ, truth, contemporaneous):
    """Best F1 over thresholds for one edge type (lagged, contemp, action)."""
    A_true, M_true = truth
    vals = np.unique(np.concatenate([S_A.ravel(), S_M.ravel()]))
    best, best_t = 0.0, None
    for th in vals[vals > 0]:
        A, M = R._binarize(S_A, S_M, contemporaneous, th, th)
        f1 = structure_metrics(A, M, A_true, M_true)[typ]["f1"]
        if f1 > best:
            best, best_t = f1, th
    return best, best_t


def _all_edges_f1(typ, truth, contemporaneous):
    A_true, M_true = truth
    L = A_true.shape[0] - 1
    d = A_true.shape[1]
    m = M_true.shape[1]
    A_all = np.ones((L + 1, d, d), dtype=int)
    if not contemporaneous:
        A_all[0] = 0
    M_all = np.ones((L, m, d), dtype=int)
    return structure_metrics(A_all, M_all, A_true, M_true)[typ]["f1"]


@pytest.fixture(scope="module")
def lagged_setup():
    env = TemporalDBN(d=4, m=2, L=1, n_lag2=0, n_contemp=0, seed=SEED)
    eps = env.dataset(20, 60, p_do=0.1, seed=SEED)
    return env, eps


@pytest.fixture(scope="module")
def rich_setup():
    env = TemporalDBN(d=4, m=2, L=2, n_lag2=1, n_contemp=2, seed=SEED)
    eps = env.dataset(20, 60, p_do=0.1, seed=SEED)
    return env, eps


@pytest.fixture(scope="module")
def sc3d_rich(rich_setup):
    env, eps = rich_setup
    return R.sc3d_scores(eps, 2, True, steps1=300, steps2=1200, obs_var=0.1, seed=SEED)


@pytest.fixture(scope="module")
def gs_rich(rich_setup):
    env, eps = rich_setup
    return R.gs_svar_scores(eps, 2, True, steps=3000, refit_steps=1000, seed=SEED)


@pytest.fixture(scope="module")
def dot_lag(lagged_setup):
    env, eps = lagged_setup
    return R.dot_scores(eps, 1, False, steps=300, seed=SEED)


# ---------------------------------------------------------------------------
# Shapes, DAG property, conventions
# ---------------------------------------------------------------------------

def test_scores_have_convention_shapes_and_are_nonnegative(sc3d_rich, gs_rich):
    for S_A, S_M in (sc3d_rich, gs_rich):
        assert S_A.shape == (3, 4, 4) and S_M.shape == (2, 2, 4)
        assert np.all(S_A >= 0) and np.all(S_M >= 0)
        assert np.all(np.diagonal(S_A[0]) == 0)


def test_state_graph_is_dag_even_at_zero_threshold(sc3d_rich, gs_rich):
    """A[0] is always acyclic: the greedy DAG never closes a cycle, even when every
    positive contemporaneous score is kept (thresh = 0)."""
    for S_A, S_M in (sc3d_rich, gs_rich):
        A, M = R._binarize(S_A, S_M, True, 0.0)
        assert R._is_acyclic(A[0])
        assert np.all(A[0] + A[0].T <= 1)                 # no 2-cycles, no double edges
        assert M.shape == (2, 2, 4)


def test_contemporaneous_false_gives_zero_A0(lagged_setup):
    env, eps = lagged_setup
    S_A, S_M = R.gs_svar_scores(eps, 1, False, steps=300, refit_steps=100, seed=SEED)
    assert np.all(S_A[0] == 0)
    A, M = R.gs_svar(eps, 1, False, steps=300, refit_steps=100, seed=SEED)
    assert A[0].sum() == 0
    S_A2, _ = R.sc3d_scores(eps, 1, False, steps1=100, steps2=200, seed=SEED)
    assert np.all(S_A2[0] == 0)


def test_dot_rejects_contemporaneous(lagged_setup):
    env, eps = lagged_setup
    with pytest.raises(ValueError):
        R.dot(eps, 1, True)


def test_dot_scores_normalised_per_target(dot_lag):
    S_A, S_M = dot_lag
    per_target = S_A[1:].sum(axis=(0, 1)) + S_M.sum(axis=(0, 1))
    assert np.allclose(per_target, 1.0, atol=1e-6)
    assert np.all(S_A[0] == 0)


def test_dot_topk_keeps_k_parents_per_target(dot_lag, lagged_setup):
    env, eps = lagged_setup
    A, M = R.dot(eps, 1, False, rule="topk", k=2, steps=300, seed=SEED)
    counts = A[1:].sum(axis=(0, 1)) + M.sum(axis=(0, 1))
    assert np.all(counts <= 2)
    assert counts.sum() > 0


def test_thresh_and_thresh_a_act_independently(sc3d_rich):
    S_A, S_M = sc3d_rich
    A_hi, M_lo = R._binarize(S_A, S_M, True, thresh=1e9, thresh_a=0.0)
    assert A_hi.sum() == 0                               # state edges all removed
    assert M_lo.sum() == (S_M > 0).sum()                 # action edges all kept


# ---------------------------------------------------------------------------
# Recovery against planted truth (oracle threshold, per edge type)
# ---------------------------------------------------------------------------

def test_sc3d_recovers_lagged_and_contemporaneous_structure(sc3d_rich, rich_setup):
    env, _ = rich_setup
    truth = (env.A_true, env.M_true)
    S_A, S_M = sc3d_rich
    f1_lag, _ = _oracle(S_A, S_M, "lagged", truth, True)
    f1_con, _ = _oracle(S_A, S_M, "contemp", truth, True)
    assert f1_lag > _all_edges_f1("lagged", truth, True) + 0.2
    assert f1_con > _all_edges_f1("contemp", truth, True) + 0.2
    assert f1_lag >= 0.6


def test_gs_svar_recovers_structure_beyond_all_edges(gs_rich, rich_setup):
    env, _ = rich_setup
    truth = (env.A_true, env.M_true)
    S_A, S_M = gs_rich
    f1_lag, _ = _oracle(S_A, S_M, "lagged", truth, True)
    f1_con, _ = _oracle(S_A, S_M, "contemp", truth, True)
    assert f1_lag > _all_edges_f1("lagged", truth, True) + 0.2
    assert f1_con > _all_edges_f1("contemp", truth, True)


def test_dot_recovers_lagged_and_action_edges(dot_lag, lagged_setup):
    env, _ = lagged_setup
    truth = (env.A_true, env.M_true)
    S_A, S_M = dot_lag
    f1_lag, _ = _oracle(S_A, S_M, "lagged", truth, False)
    f1_act, _ = _oracle(S_A, S_M, "action", truth, False)
    assert f1_lag > _all_edges_f1("lagged", truth, False) + 0.2
    assert f1_act > _all_edges_f1("action", truth, False)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

def test_seed_determinism_and_seed_sensitivity(lagged_setup):
    env, eps = lagged_setup
    a1 = R.dot_scores(eps, 1, False, steps=60, seed=3)
    a2 = R.dot_scores(eps, 1, False, steps=60, seed=3)
    a3 = R.dot_scores(eps, 1, False, steps=60, seed=4)
    assert np.array_equal(a1[0], a2[0]) and np.array_equal(a1[1], a2[1])
    assert not np.array_equal(a1[0], a3[0])
    g1 = R.gs_svar_scores(eps, 1, False, steps=200, refit_steps=50, seed=3)
    g2 = R.gs_svar_scores(eps, 1, False, steps=200, refit_steps=50, seed=3)
    assert np.array_equal(g1[0], g2[0])
    s1 = R.sc3d_scores(eps, 1, False, steps1=30, steps2=30, seed=3)
    s2 = R.sc3d_scores(eps, 1, False, steps1=30, steps2=30, seed=3)
    assert np.array_equal(s1[0], s2[0])


def test_sc3d_stage2_freeze_bookkeeping(rich_setup):
    env, eps = rich_setup
    _, _, info = R.sc3d_scores(eps, 2, True, steps1=60, steps2=120, obs_var=0.1, seed=SEED,
                               return_info=True)
    assert info["E_min"] == int(np.floor(0.5 * 2 * 4))     # eta(d=4) = 0.5, s_inst = 2
    assert info["stage1_kept"] > 0
