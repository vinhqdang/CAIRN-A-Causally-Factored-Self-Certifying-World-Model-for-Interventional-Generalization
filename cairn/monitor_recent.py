"""Recent (2025-2026) sequential-monitoring and root-cause baselines.

Two methods, each implemented from its paper's method description (the
conditional conformal test martingale of Shaer et al. runs from the authors'
code, see ``experiments/author_code.py``):

* ``watch`` -- weighted-conformal test martingale (Prinster et al., "WATCH:
  Adaptive Monitoring ... via Weighted-Conformal Martingales", arXiv:2505.04608). Randomized weighted-conformal p-values (Eq. 9) are fed to
  the betting martingale h_eps(p) = 1 + eps (p - 1/2), eps in {-1, 0, 1}, with the
  composite jumper strategy (Vovk et al. 2022) over the bettor. With covariates
  the weights are a density ratio estimated from the monitored covariates
  (see the ``watch`` docstring for what is and is not guaranteed).

* ``ts_dci`` -- time-series difference-graph root-cause analysis (Ruer et al.,
  "Root cause analysis via difference graph discovery from linear time-series
  data", arXiv:2608.21117). Tests, for each candidate lagged parent X of each
  variable Y, whether the coefficient of X in the regression of Y is the same
  in normal and anomalous regimes, under conditioning sets S (DCI style); a
  variable is a root cause when one of its incoming coefficients changed.

Every function is written for a per-column (one nonconformity score per
monitored mechanism) interface. Columns are independent, so the martingales are
vectorized over columns; this also lets the caller run many replicates at once.
"""

from __future__ import annotations

import bisect
import itertools
import math

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

__all__ = ["watch", "ts_dci"]


# --------------------------------------------------------------------------- #
# WATCH: weighted-conformal test martingale (arXiv:2505.04608)
# --------------------------------------------------------------------------- #

_JUMP_RATES = (1e-4, 1e-3, 0.01, 0.1, 1.0)   # composite jumper (paper appendix)
_EPS_VALUES = np.array([-1.0, 0.0, 1.0])


def _composite_jumper_logwealth(p: np.ndarray) -> np.ndarray:
    """Log wealth of the composite jumper betting on p-values (T, d) with
    h_eps(p) = 1 + eps (p - 1/2), eps in {-1, 0, 1}.

    Each jumper of rate J keeps a fraction (1 - J) of each bettor's capital and
    spreads J/3 uniformly over the three bettors before every bet. The composite is
    the uniform mixture over the jump rates. Returns (T, d) log wealth.
    """
    T, d = p.shape
    logs = []
    for J in _JUMP_RATES:
        q = np.full((3, d), 1.0 / 3.0)   # capital shares of the three bettors
        logW = np.zeros(d)
        out = np.empty((T, d))
        for t in range(T):
            h = 1.0 + _EPS_VALUES[:, None] * (p[t][None, :] - 0.5)   # (3, d)
            F = np.sum(q * h, axis=0)                                  # bet factor
            logW = logW + np.log(np.maximum(F, 1e-300))
            out[t] = logW
            c = q * h / np.maximum(F, 1e-300)
            q = (1.0 - J) * c + J / 3.0
        logs.append(out)
    # Uniform mixture over jump rates: log of the average of the wealths.
    return logsumexp(np.stack(logs, axis=0), axis=0) - math.log(len(_JUMP_RATES))


def _weighted_pvalues_at(bag, v_t, u_t, w_bag, w_test):
    """Randomized weighted-conformal p-value (Eq. 9) per column at one time step.

    bag (N, d) scores of the calibration bag, v_t (d,) test scores, u_t (d,) uniforms,
    w_bag (N,) unnormalized bag weights, w_test scalar test weight. Weights are
    normalized over the N + 1 points (bag and test point).
    """
    tot = w_bag.sum() + w_test
    wr = w_bag / tot
    wt = w_test / tot
    greater = wr @ (bag > v_t[None, :]).astype(float)
    ties = wr @ (bag == v_t[None, :]).astype(float)
    return greater + u_t * (ties + wt)


def _online_pvalues_unweighted(ref, stream, U):
    """Exact randomized conformal p-values against the growing bag ref + past stream.

    p_t = (#{bag > v_t} + U_t (#{bag = v_t} + 1)) / (|bag| + 1), bag = ref U stream[:t].
    Under the null (exchangeable scores) these are i.i.d. uniform (online compression
    model). Each column is one independent replicate.
    """
    T, d = stream.shape
    p = np.empty((T, d))
    for j in range(d):
        bag = sorted(ref[:, j].tolist())
        sj = stream[:, j].tolist()
        for t in range(T):
            v = sj[t]
            lo = bisect.bisect_left(bag, v)
            hi = bisect.bisect_right(bag, v)
            N = len(bag)
            p[t, j] = ((N - hi) + U[t, j] * ((hi - lo) + 1.0)) / (N + 1.0)
            bisect.insort(bag, v)
    return p


def _fixed_pvalues_unweighted(ref, stream, U):
    """Randomized conformal p-values against the fixed reference set only (NOT valid
    as a sequence: the p-values share the reference and are not i.i.d. given it)."""
    n, d = ref.shape
    T = stream.shape[0]
    p = np.empty((T, d))
    for j in range(d):
        s = np.sort(ref[:, j])
        lo = np.searchsorted(s, stream[:, j], side="left")
        hi = np.searchsorted(s, stream[:, j], side="right")
        p[:, j] = ((n - hi) + U[:, j] * ((hi - lo) + 1.0)) / (n + 1.0)
    return p


def watch(ref, stream, delta: float = 0.05, seed: int = 0, ref_x=None, stream_x=None,
          refit_every: int = 20, min_fit: int = 20, alpha: float | None = None,
          calibration: str = "online"):
    """WATCH weighted-conformal test martingale for each column of ``stream``.

    Calibration bag. ``calibration="online"`` (default, the paper's online weighted
    conformal p-values): the bag for time t is the reference set plus the past stream
    (ref U stream[:t]); under the null the scores are exchangeable and the p-values
    are i.i.d. uniform, so Ville's inequality applies. ``calibration="fixed"`` uses
    the reference set alone for every time step. That is the naive construction, and
    it is NOT valid: the p-values share the reference, so they are not i.i.d. given it
    (measured false-alarm rate about 0.075 at alpha = 0.05 with n = 1000, T = 2500).
    It is kept only to document that failure.

    Covariates. With ``ref_x`` (n, dx) and ``stream_x`` (T, dx) the weights are the
    density ratio g(x)/f(x) of the monitored covariates g over the reference
    covariates f, estimated by a logistic classifier (balanced classes, so its logit
    is the log density ratio) trained on reference covariates (label 0) versus past
    stream covariates (label 1). Reference bag points get weight g/f; stream bag points
    and the test point come from g and get weight 1 (the target is g). The classifier
    is refit every ``refit_every`` steps on stream_x[:t] only, and uniform reference
    weights are used until ``min_fit`` stream points exist, so every weight is a
    function of the past. This estimated ratio stands in for the oracle density ratio
    of the paper. In our covariate-shift check (score |eps| (1 + |x|), shift of 1 in x,
    n = 400, T = 400, 200 replicates) the false-alarm rate was about 0.075 at
    alpha = 0.05, against about 0.27 for the unweighted monitor; exact validity needs
    the true ratio and the paper's bag-sufficiency conditions.

    The alarm fires when the wealth reaches 1/alpha (alpha defaults to delta).

    Returns dict(log_wealth (T, d), alarm_time (d,) with -1 for none, pvalues (T, d)).
    """
    if calibration not in ("online", "fixed"):
        raise ValueError("calibration must be 'online' or 'fixed'")
    ref = np.asarray(ref, dtype=float)
    stream = np.asarray(stream, dtype=float)
    if ref.ndim == 1:
        ref = ref[:, None]
    if stream.ndim == 1:
        stream = stream[:, None]
    n, d = ref.shape
    T = stream.shape[0]
    if stream.shape[1] != d:
        raise ValueError("ref and stream must have the same number of columns")
    alpha = delta if alpha is None else alpha
    rng = np.random.default_rng(seed)
    U = rng.random((T, d))
    online = calibration == "online"

    if ref_x is None:
        if online:
            p = _online_pvalues_unweighted(ref, stream, U)
        else:
            p = _fixed_pvalues_unweighted(ref, stream, U)
    else:
        ref_x = np.asarray(ref_x, dtype=float)
        stream_x = np.asarray(stream_x, dtype=float)
        if stream_x.shape[0] != T or ref_x.shape[0] != n:
            raise ValueError("covariate arrays must match ref and stream lengths")
        p = np.empty((T, d))
        clf = None
        for t in range(T):
            if t >= min_fit and (clf is None or (t - min_fit) % refit_every == 0):
                X = np.concatenate([ref_x, stream_x[:t]])
                y = np.concatenate([np.zeros(n), np.ones(t)])
                clf = LogisticRegression(class_weight="balanced", max_iter=500).fit(X, y)
            # Target distribution = monitored covariates g. Reference points come from f
            # and are weighted by g/f; bag points that came from the stream and the test
            # point come from g and get weight 1.
            if clf is None:
                w_ref = np.ones(n)
            else:
                w_ref = np.exp(np.clip(clf.decision_function(ref_x), -20.0, 20.0))
            w_test = 1.0
            if online:
                w_bag = np.concatenate([w_ref, np.ones(t)])
            else:
                w_bag = w_ref
            bag = np.concatenate([ref, stream[:t]]) if online else ref
            p[t] = _weighted_pvalues_at(bag, stream[t], U[t], w_bag, w_test)
    p = np.clip(p, 1e-12, 1.0)
    logW = _composite_jumper_logwealth(p)
    fired = logW >= math.log(1.0 / alpha)
    alarm = np.where(fired.any(axis=0), fired.argmax(axis=0), -1)
    return {"log_wealth": logW, "alarm_time": alarm, "pvalues": p}


# --------------------------------------------------------------------------- #
# tsDCI root-cause analysis (arXiv:2608.21117)
# --------------------------------------------------------------------------- #

def _episode_design(ep, L):
    """Rows (targets, parents) for the transitions of one episode.

    Target z_{t+1}; parents z_{t+1-l} (l = 1..L) and exogenous actions a_{t+1-l}
    (l = 1..L). Actions are exogenous: they can be parents but never children.
    Within-step edges are not tested, although the original method allows them.
    """
    z = np.asarray(ep["z"], dtype=float)
    a = np.asarray(ep["a"], dtype=float)
    T = a.shape[0]
    rows = range(L, T)
    Y = np.stack([z[t + 1] for t in rows])
    cols = []
    names = []
    for l in range(1, L + 1):
        cols.append(np.stack([z[t + 1 - l] for t in rows]))
        names += [("z", j, l) for j in range(z.shape[1])]
        cols.append(np.stack([a[t + 1 - l] for t in rows]))
        names += [("a", k, l) for k in range(a.shape[1])]
    P = np.concatenate(cols, axis=1)
    return Y, P, names


def _moments(P, Y):
    P, Y = P - P.mean(0), Y - Y.mean(0)
    return P.T @ P, P.T @ Y, (Y * Y).sum(0), len(P)


def _first_coef(mom, idx):
    """OLS with intercept of every target on each regressor set (rows of idx).
    Returns coefficient and variance of the first regressor, (sets, targets)."""
    G, C, yy, n = mom
    inv = np.linalg.inv(G[idx[:, :, None], idx[:, None, :]])
    c = C[idx]                                    # (sets, q, targets)
    b = inv @ c
    rss = yy - (b * c).sum(1)
    s2 = rss / (n - idx.shape[1] - 1)
    return b[:, 0], s2 * inv[:, 0, 0][:, None]


def ts_dci(normal_episodes, anomalous_episode, L: int = 1, alpha: float = 0.05,
           max_cond: int = 2):
    """Root-cause analysis by changed incoming coefficients (tsDCI-style).

    For a target variable Y = z^k_{t+1} and a candidate parent X (a lagged state or
    lagged action), we test equality of the coefficient of X between the normal and the
    anomalous regime, in a regression of Y on X and a conditioning set S. The
    p-value of "X->Y unchanged" is the largest p-value over S, because DCI removes an
    edge as soon as one separating set makes the coefficients equal. S ranges over
    the empty set, all subsets of the other parents of size <= ``max_cond``, and the
    full remaining parent set (the bound on |S| is a speed trade-off; the paper does
    not bound it). The coefficient test is a two-sample z-test with OLS standard
    errors.

    Root decision: variable k is a root cause if its smallest "unchanged" p-value,
    Bonferroni-corrected over its candidate parents, is at most alpha. The ranking
    score is -log10 of the smallest uncorrected changed-coefficient p-value.

    Assumptions (from the paper): linear dynamics, causal sufficiency, stationarity,
    faithfulness of the difference graph. Instantaneous (lag-0) edges are not
    searched; contemporaneous dependence is outside this implementation.

    Parameters
    ----------
    normal_episodes : list of dicts with "z" (T+1, d) and "a" (T, m).
    anomalous_episode : one such dict.

    Returns dict(roots=set of int, score (d,), changed=list of (parent, child)).
    Parents are reported as ("z"|"a", index, lag).
    """
    if not normal_episodes:
        raise ValueError("need at least one normal episode")
    d = np.asarray(normal_episodes[0]["z"]).shape[1]
    YN, PN, names = [], [], None
    for ep in normal_episodes:
        Y, P, names = _episode_design(ep, L)
        YN.append(Y)
        PN.append(P)
    YN = np.concatenate(YN)
    PN = np.concatenate(PN)
    YA, PA, names_a = _episode_design(anomalous_episode, L)
    assert names_a == names
    n_par = PN.shape[1]
    score = np.zeros(d)
    roots = set()
    changed = []
    momN, momA = _moments(PN, YN), _moments(PA, YA)
    p_edge = np.zeros((n_par, d))                 # largest p-value over S
    for x in range(n_par):
        others = [j for j in range(n_par) if j != x]
        sizes = sorted(set(range(min(max_cond, len(others)) + 1))
                       | {len(others)})
        for size in sizes:
            idx = np.array([(x,) + c for c in
                            itertools.combinations(others, size)])
            bN, vN = _first_coef(momN, idx)
            bA, vA = _first_coef(momA, idx)
            z = (bN - bA) / np.sqrt(vN + vA)
            p_edge[x] = np.maximum(p_edge[x], (2.0 * norm.sf(np.abs(z))).max(0))
    for k in range(d):
        best_p = p_edge[:, k].min()
        score[k] = -np.log10(max(best_p, 1e-300))
        # Bonferroni over candidate parents for the root decision.
        if n_par * best_p <= alpha:
            roots.add(k)
            changed += [(names[x], k) for x in range(n_par)
                        if p_edge[x, k] <= alpha]
    return {"roots": roots, "score": score, "changed": changed}
