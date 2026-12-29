"""StableRCA root-cause scoring (arXiv 2606.05636), implemented from the method text.

Pipeline for every variable j:

1. Candidates: two-sample Kolmogorov-Smirnov test of normal vs anomalous marginals;
   j is a candidate when p <= alpha. Non-candidates score -inf.
2. Conditioning set: SRDO sample weights a_j(x) = p_prod(x) / p_joint(x) estimated on the
   normal training half (a classifier separates real predictors X_{-j} from
   column-wise resampled ones). A CatBoost regressor fitted with those weights ranks
   the predictors; the set S_j keeps predictors with importance > q * max importance.
3. Risks: a CatBoost regressor on S_j is refitted on the normal training half and its
   mean squared error is measured on the normal evaluation half (R_obs). The anomalous
   risk R_int_align uses importance weights w(x) = p_obs(x_S) / p_int(x_S) from a
   normal-vs-anomalous classifier on S_j (cross-fitted over two anomalous halves).
4. Score: RRV = (R_int_align - R_obs) / R_obs.

Deviations and choices (documented):

* Only continuous variables are handled (KS test, squared error); the chi-square
  branch for discrete variables of the paper is not implemented.
* Density ratios come from classifiers with balanced (SRDO) or prior-corrected (alignment)
  class weights. Weights are clipped to [1e-3, 1e3] before self-normalisation to mean one,
  then clipped at 10 times the mean and renormalised once more. This keeps a few extreme
  ratios from dominating the weighted risk.
* If no predictor passes the importance cut, the single most important predictor is used.
* CatBoost: at most ``iters`` iterations (default 200), depth 6 regressors and depth 4
  classifiers, ``thread_count=1``.
* ``stable_rca_ts`` applies the same procedure to a time series. Rows are windows
  (targets z_i(t) with lagged states, lagged actions and the other contemporaneous
  states as possible predictors). Normal rows where node i was intervened are excluded
  from node i's regression, and the two halves are contiguous in time; anomalous rows are kept because the anomaly is itself the
  intervention.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from cairn.discovery import _design


def _normalize_weights(w, clip_hi=10.0):
    w = np.clip(np.asarray(w, dtype=float), 1e-3, 1e3)
    w = w / w.mean()
    w = np.minimum(w, clip_hi * w.mean())
    return w / w.mean()


def _catboost_regressor(iters, seed):
    from catboost import CatBoostRegressor
    return CatBoostRegressor(iterations=iters, depth=6, learning_rate=0.1, loss_function="RMSE",
                             thread_count=1, verbose=False, random_seed=seed, allow_writing_files=False)


def _catboost_classifier(iters, seed):
    from catboost import CatBoostClassifier
    return CatBoostClassifier(iterations=iters, depth=4, learning_rate=0.1, thread_count=1,
                              verbose=False, random_seed=seed, allow_writing_files=False)


def _srdo_weights(X, rng, iters, seed):
    """SRDO independence weights a(x) = p_prod(x) / p_joint(x) at the rows of X.

    A classifier is trained to separate the real rows (label 1) from rows where every
    column is permuted independently (label 0). With balanced classes, P(real | x) = p/(p+q),
    so p_joint / p_prod = P / (1 - P) and a = (1 - P) / P."""
    n, k = X.shape
    Xp = np.column_stack([rng.permutation(X[:, c]) for c in range(k)])
    Z = np.vstack([X, Xp])
    y = np.concatenate([np.ones(n), np.zeros(n)]).astype(int)
    clf = _catboost_classifier(iters, seed)
    clf.fit(Z, y)
    P = np.clip(clf.predict_proba(X)[:, 1], 0.01, 0.99)
    return _normalize_weights((1.0 - P) / P)


def _alignment_weights(Xn_tr, Xa_eval, Xa_fit, rng, iters, seed):
    """Density ratio p_obs(x_S) / p_int(x_S) evaluated at the rows of Xa_eval, from a
    normal-vs-anomalous classifier trained on Xn_tr (label 0) and Xa_fit (label 1)."""
    Z = np.vstack([Xn_tr, Xa_fit])
    y = np.concatenate([np.zeros(len(Xn_tr)), np.ones(len(Xa_fit))]).astype(int)
    clf = _catboost_classifier(iters, seed)
    clf.fit(Z, y)
    P = np.clip(clf.predict_proba(Xa_eval)[:, 1], 1e-3, 1 - 1e-3)   # P(anomalous | x)
    prior = len(Xa_fit) / len(Xn_tr)                                  # n_int / n_obs
    return prior * (1.0 - P) / P


def _candidate_rrv(Xn, yn, Xa, ya, q, iters, seed, ordered=False):
    """RRV score of one candidate target. Xn/Xa: predictor matrices (normal, anomalous).
    ``ordered`` keeps time order in both splits, for autocorrelated rows."""
    rng = np.random.default_rng(seed)
    n = len(yn)
    perm = np.arange(n) if ordered else rng.permutation(n)
    tr, te = perm[: n // 2], perm[n // 2:]
    a = _srdo_weights(Xn[tr], rng, iters, seed)
    reg = _catboost_regressor(iters, seed)
    reg.fit(Xn[tr], yn[tr], sample_weight=a)
    imp = np.asarray(reg.get_feature_importance())
    if imp.size == 0:
        return -np.inf, np.array([], dtype=int)
    S = np.flatnonzero(imp > q * imp.max())
    if S.size == 0:
        S = np.array([int(np.argmax(imp))])

    reg2 = _catboost_regressor(iters, seed)
    reg2.fit(Xn[tr][:, S], yn[tr])
    err_obs = (reg2.predict(Xn[te][:, S]) - yn[te]) ** 2
    R_obs = float(err_obs.mean())

    na = len(ya)
    aperm = np.arange(na) if ordered else rng.permutation(na)
    halves = [aperm[: na // 2], aperm[na // 2:]]
    err_int = np.empty(na)
    w_int = np.empty(na)
    for h in range(2):
        ev = halves[h]
        fit = halves[1 - h]
        w_int[ev] = _alignment_weights(Xn[tr][:, S], Xa[ev][:, S], Xa[fit][:, S], rng, iters, seed)
        err_int[ev] = (reg2.predict(Xa[ev][:, S]) - ya[ev]) ** 2
    w_int = _normalize_weights(w_int)
    R_int = float(np.sum(w_int * err_int) / np.sum(w_int))
    if R_obs <= 0:
        return 0.0, S
    return (R_int - R_obs) / R_obs, S


def stable_rca(normal_X, anomalous_X, alpha=0.05, q=0.15, seed=0, columns=None, iters=200,
               return_info=False):
    """StableRCA scores for a tabular normal / anomalous pair.

    normal_X (n, p), anomalous_X (m, p). Returns scores (p,): RRV for candidates and -inf
    for variables whose marginal KS test is not significant at ``alpha``.
    ``columns`` (optional, length p) only labels the entries in ``info``.
    """
    Xn = np.asarray(normal_X, dtype=float)
    Xa = np.asarray(anomalous_X, dtype=float)
    p = Xn.shape[1]
    if Xa.shape[1] != p:
        raise ValueError("normal and anomalous data must have the same columns")
    if columns is not None and len(columns) != p:
        raise ValueError("columns must have length p")
    scores = np.full(p, -np.inf)
    cands = [j for j in range(p) if stats.ks_2samp(Xn[:, j], Xa[:, j]).pvalue <= alpha]
    selected = {}
    for j in cands:
        others = [k for k in range(p) if k != j]
        s, S = _candidate_rrv(Xn[:, others], Xn[:, j], Xa[:, others], Xa[:, j], q, iters, seed + j)
        scores[j] = s
        selected[j] = [others[k] for k in S]
    if return_info:
        names = list(columns) if columns is not None else list(range(p))
        return scores, {"candidates": cands, "selected": selected, "names": names}
    return scores


def _ts_matrices(episodes, L):
    """Per-target design: returns (Y (N,d), P_lag (N, L*d + L*m), others(i) -> columns)."""
    d = np.asarray(episodes[0]["z"]).shape[1]
    D = _design(episodes, L)
    m = np.asarray(episodes[0]["a"]).shape[1]
    n = D["Y"].shape[0]
    P_lag = np.concatenate([D["Zl"].reshape(n, -1), D["Al"].reshape(n, -1)], axis=1)
    return D["Y"], D["DO"], P_lag, d, m


def stable_rca_ts(normal_episodes, anomalous_episode, L=1, alpha=0.05, q=0.15, seed=0,
                  iters=200, return_info=False):
    """StableRCA for a time series: one score per node i (for the state z_i(t)).

    normal_episodes: list of episode dicts (``z``, ``a``, ``do_mask``); anomalous_episode:
    one episode dict (or a list, pooled). Candidates: KS test of z_i(t) marginals.
    Possible predictors of z_i(t): lagged states z(t-l), lagged actions a(t-l) for l=1..L,
    and the other contemporaneous states z_j(t), j != i. Returns scores (d,).
    """
    normal_episodes = list(normal_episodes)
    anomalous = [anomalous_episode] if isinstance(anomalous_episode, dict) else list(anomalous_episode)
    Yn, DOn, Pn, d, m = _ts_matrices(normal_episodes, L)
    Ya, _, Pa, _, _ = _ts_matrices(anomalous, L)
    scores = np.full(d, -np.inf)
    cands = [i for i in range(d)
             if stats.ks_2samp(Yn[:, i], Ya[:, i]).pvalue <= alpha]
    selected = {}
    for i in cands:
        others = [k for k in range(d) if k != i]
        Xn = np.concatenate([Pn, Yn[:, others]], axis=1)
        Xa = np.concatenate([Pa, Ya[:, others]], axis=1)
        keep = ~DOn[:, i]                                  # normal rows, node i not intervened
        s, S = _candidate_rrv(Xn[keep], Yn[keep, i], Xa, Ya[:, i], q, iters, seed + i,
                              ordered=True)
        scores[i] = s
        selected[i] = S
    if return_info:
        return scores, {"candidates": cands, "selected_cols": selected}
    return scores


__all__ = ["stable_rca", "stable_rca_ts"]
