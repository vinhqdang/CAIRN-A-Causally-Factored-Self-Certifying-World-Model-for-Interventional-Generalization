"""Tests for cairn/discovery.py (structure baselines) and cairn/representation.py.

Toy: linear SVAR with known graph (contemporaneous W0, lagged W_l, action effects G),
Laplace noise, optional do-interventions. Runs in well under 60 s.
"""

import numpy as np
import pytest
import torch

from cairn import discovery as D
from cairn import representation as R

torch.set_num_threads(1)


# ---------------------------------------------------------------------------
# Toy generators
# ---------------------------------------------------------------------------

def _random_graph(d, m, L, contemporaneous, rng, n_contemp=2, n_extra_lag=1):
    """Return Wt (L+1, d, d) with Wt[l, src, tgt] and G (m, d) (action lag 1 only)."""
    Wt = np.zeros((L + 1, d, d))
    if contemporaneous:
        perm = rng.permutation(d)
        pairs = [(perm[a], perm[b]) for a in range(d) for b in range(a + 1, d)]
        for k in rng.choice(len(pairs), size=min(n_contemp, len(pairs)), replace=False):
            s, t = pairs[k]
            Wt[0, s, t] = rng.choice([-1.0, 1.0]) * rng.uniform(0.4, 0.7)
    for i in range(d):
        Wt[1, i, i] = rng.choice([-1.0, 1.0]) * 0.5
        others = [j for j in range(d) if j != i]
        for j in rng.choice(others, size=n_extra_lag, replace=False):
            Wt[1, j, i] = rng.choice([-1.0, 1.0]) * rng.uniform(0.3, 0.5)
    if L >= 2:
        for i in rng.choice(d, size=d // 2, replace=False):
            j = rng.choice([x for x in range(d) if x != i])
            Wt[2, j, i] = rng.choice([-1.0, 1.0]) * rng.uniform(0.3, 0.4)
    G = np.zeros((m, d))
    for k in range(m):
        i = rng.choice(d)
        G[k, i] = rng.choice([-1.0, 1.0]) * rng.uniform(0.6, 1.0)
    return Wt, G


def _topo_order(W0):
    d = W0.shape[0]
    rem, order = list(range(d)), []
    while rem:
        for i in rem:
            if not any(W0[j, i] != 0 for j in rem if j != i):
                order.append(i)
                rem.remove(i)
                break
        else:
            raise ValueError("cyclic contemporaneous graph")
    return order


def _simulate(Wt, G, n_episodes, T, rng, p_do=0.0, noise=0.5):
    L = Wt.shape[0] - 1
    d = Wt.shape[1]
    m = G.shape[0]
    order = _topo_order(Wt[0])
    episodes = []
    for _ in range(n_episodes):
        z = np.zeros((T + 1, d))
        a = np.zeros((T, m))
        u = np.zeros(m)
        for t in range(T):
            u = 0.8 * u + 0.6 * rng.normal(size=m)
            a[t] = u
        do = np.zeros((T, d))
        for s in range(1, T + 1):
            for i in order:
                mean = sum(Wt[l, :, i] @ z[s - l] for l in range(1, L + 1) if s - l >= 0)
                mean = mean + Wt[0, :, i] @ z[s] + a[s - 1] @ G[:, i]
                val = mean + rng.laplace(scale=noise / np.sqrt(2))
                if p_do > 0 and rng.uniform() < p_do:
                    val = 2.0 * rng.normal()
                    do[s - 1, i] = 1.0
                z[s, i] = val
        episodes.append({"z": z, "a": a, "do_mask": do})
    return episodes


def _toy(d=4, m=2, L=2, contemporaneous=True, seed=0, n_episodes=20, T=100, p_do=0.02):
    rng = np.random.default_rng(seed)
    Wt, G = _random_graph(d, m, L, contemporaneous, rng, n_contemp=max(1, d // 2))
    eps = _simulate(Wt, G, n_episodes, T, rng, p_do=p_do)
    A_true = (Wt != 0).astype(int)
    M_true = np.zeros((L, m, d), dtype=int)
    M_true[0] = (G != 0).astype(int)          # action lag 1 only
    return eps, A_true, M_true


def _f1(est, true):
    e = np.asarray(est).astype(bool).ravel()
    t = np.asarray(true).astype(bool).ravel()
    tp = np.sum(e & t)
    fp = np.sum(e & ~t)
    fn = np.sum(~e & t)
    if tp == 0:
        return 0.0
    p = tp / (tp + fp)
    r = tp / (tp + fn)
    return float(2 * p * r / (p + r))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def test_design_indexing_matches_hand_built_series():
    d, m, L, T = 2, 1, 2, 4
    z = np.arange((T + 1) * d, dtype=float).reshape(T + 1, d) * 10 + np.arange(d)
    a = np.arange(T * m, dtype=float).reshape(T, m) + 100
    do = np.zeros((T, d))
    do[1, 0] = 1  # intervention on z[2, 0]
    ep = [{"z": z, "a": a, "do_mask": do}]
    D_ = D._design(ep, L)
    # targets z[s] for s = L..T
    assert np.array_equal(D_["Y"], z[L:])
    # lag 1 of target s is z[s-1], a[s-1]; lag 2 is z[s-2], a[s-2]
    assert np.array_equal(D_["Zl"][:, 0], z[L - 1:T])
    assert np.array_equal(D_["Zl"][:, 1], z[L - 2:T - 1])
    assert np.array_equal(D_["Al"][:, 0], a[L - 1:T])
    assert np.array_equal(D_["Al"][:, 1], a[L - 2:T - 1])
    # do mask at target s is do_mask[s-1]; the only intervened target is z[2, 0] (row s=2)
    assert D_["DO"][0, 0] and not D_["DO"][1:, 0].any()
    assert not D_["DO"][:, 1].any()


def test_greedy_dag_is_acyclic_and_respects_threshold():
    W = np.zeros((3, 3))
    W[0, 1] = 0.9
    W[1, 2] = 0.8
    W[2, 0] = 0.7          # would close a cycle 0->1->2->0
    W[0, 2] = 0.1          # below threshold
    A = D._greedy_dag(W, thresh=0.5)
    assert A.trace() == 0
    assert A[0, 1] == 1 and A[1, 2] == 1
    assert A[2, 0] == 0    # cycle-closing edge skipped
    assert A[0, 2] == 0    # below threshold


def test_direct_lingam_order_chain():
    rng = np.random.default_rng(0)
    n = 4000
    e0 = rng.laplace(size=n)
    e1 = rng.laplace(size=n)
    e2 = rng.laplace(size=n)
    x0 = e0
    x1 = 0.8 * x0 + e1
    x2 = 0.8 * x1 + e2
    order = D.direct_lingam_order(np.column_stack([x2, x0, x1]))  # columns: 0=x2, 1=x0, 2=x1
    # the root of the chain is x0 (column 1), then x1 (column 2), then x2 (column 0)
    assert order == [1, 2, 0]


# ---------------------------------------------------------------------------
# Structure discovery on the linear toy
# ---------------------------------------------------------------------------

def _check_shapes_and_priors(A, M, d, m, L, contemporaneous):
    assert A.shape == (L + 1, d, d)
    assert M.shape == (L, m, d)
    assert np.all(np.diagonal(A[0]) == 0)
    if not contemporaneous:
        assert A[0].sum() == 0
    for i in range(d):
        assert not _reaches_self(A[0], i), "contemporaneous graph has a cycle"


def _reaches_self(adj, i):
    d = adj.shape[0]
    seen = set()
    stack = [j for j in range(d) if adj[i, j]]
    while stack:
        u = stack.pop()
        if u == i:
            return True
        if u in seen:
            continue
        seen.add(u)
        stack.extend(j for j in range(d) if adj[u, j])
    return False


def _mean_f1(method, seeds, contemporaneous, d=4, m=2, L=2, **kw):
    """Average lagged / contemporaneous / action F1 over several toy seeds (the toy is
    a fresh random graph per seed). Returns dict of means and the per-seed lagged F1."""
    lag, con, act, per_seed = [], [], [], []
    for seed in seeds:
        eps, A_true, M_true = _toy(d=d, m=m, L=L, contemporaneous=contemporaneous, seed=seed)
        out = method(eps, L, contemporaneous, **kw)
        A, M = out[0], out[1]
        _check_shapes_and_priors(A, M, d, m, L, contemporaneous)
        f_lag = _f1(A[1:], A_true[1:])
        lag.append(f_lag)
        per_seed.append(f_lag)
        act.append(_f1(M, M_true))
        if contemporaneous:
            con.append(_f1(A[0], A_true[0]))
    return {"lag": float(np.mean(lag)), "contemp": float(np.mean(con)) if con else None,
            "action": float(np.mean(act)), "per_seed_lag": per_seed}


def test_pcmci_recovers_lagged_structure():
    r = _mean_f1(D.pcmci, seeds=[11, 12, 13], contemporaneous=False, alpha=0.01)
    assert r["lag"] >= 0.7, r
    assert r["action"] >= 0.6, r


def test_pcmci_plus_recovers_contemporaneous_structure():
    r = _mean_f1(D.pcmci, seeds=[11, 12, 13], contemporaneous=True, alpha=0.01)
    assert r["lag"] >= 0.6, r
    assert r["contemp"] >= 0.6, r


def test_pcmci_return_info_counts_undirected_links():
    eps, _, _ = _toy(d=4, m=2, L=2, contemporaneous=True, seed=11)
    A, M, info = D.pcmci(eps, L=2, contemporaneous=True, alpha=0.01, return_info=True)
    assert set(info) == {"n_undirected", "n_cycle_dropped"}
    assert info["n_undirected"] >= 0 and info["n_cycle_dropped"] >= 0


def test_varlingam_recovers_contemporaneous_and_lagged_structure():
    r = _mean_f1(D.varlingam, seeds=[11, 12, 13], contemporaneous=True, thresh=0.05)
    assert r["contemp"] >= 0.6, r
    assert r["lag"] >= 0.6, r


def test_varlingam_no_contemporaneous_fits_var_only():
    r = _mean_f1(D.varlingam, seeds=[11, 12], contemporaneous=False)
    assert r["lag"] >= 0.6, r


def test_dynotears_recovers_contemporaneous_and_lagged_structure():
    r = _mean_f1(D.dynotears, seeds=[11, 12], contemporaneous=True,
                 lambda_w=0.05, lambda_a=0.05, thresh=0.05)
    assert r["contemp"] >= 0.6, r
    assert r["lag"] >= 0.6, r


def test_granger_lasso_recovers_lagged_structure():
    r = _mean_f1(D.granger_lasso, seeds=[11, 12, 13], contemporaneous=False)
    assert r["lag"] >= 0.7, r


def test_neural_granger_prunes_and_returns_lagged_structure():
    eps, A_true, _ = _toy(d=4, m=2, L=2, contemporaneous=False, seed=11)
    A, M = D.neural_granger(eps, L=2, contemporaneous=False, steps=1500)
    _check_shapes_and_priors(A, M, 4, 2, 2, False)
    assert A[0].sum() == 0
    # group lasso must prune: not every lagged group survives
    assert A[1:].sum() < A[1:].size
    # Better than returning every lagged edge.
    assert _f1(A[1:], A_true[1:]) > _f1(np.ones_like(A_true[1:]), A_true[1:])


def test_every_method_returns_the_shape_convention_at_lag_one():
    eps, _, _ = _toy(d=3, m=1, L=1, contemporaneous=False, seed=12, n_episodes=8, T=40)
    for fn in (D.pcmci, D.granger_lasso, D.varlingam, D.dynotears, D.neural_granger):
        kw = {"steps": 20} if fn is D.neural_granger else {}
        A, M = fn(eps, 1, False, **kw)
        assert A.shape == (2, 3, 3) and M.shape == (1, 1, 3), fn.__name__


def test_rows_with_an_intervened_target_are_not_used():
    """One-step episodes: z[1] is only ever a target, never a parent, so the
    value set by an intervention must not change the result."""
    r = np.random.default_rng(0)
    eps = []
    for k in range(3000):
        z0, a = r.normal(size=3), r.normal(size=1)
        z1 = np.array([0.8 * z0[1], 0.8 * z0[2], 0.8 * a[0]]) + 0.3 * r.normal(size=3)
        do = np.zeros((1, 3), bool)
        do[0, 0] = k % 2 == 0
        eps.append({"z": np.stack([z0, z1]), "a": a[None], "do_mask": do, "regime": 0})

    def with_value(f):
        out = []
        for e in eps:
            z = e["z"].copy()
            if e["do_mask"][0, 0]:
                z[1, 0] = f(z)
            out.append({**e, "z": z})
        return out

    # The planted value follows z0[2], which is not a parent of node 0.
    planted, clean = with_value(lambda z: 5 * z[0, 2]), with_value(lambda z: z[1, 0])
    for fn, kw in ((D.granger_lasso, {}), (D.varlingam, {}), (D.dynotears, {}),
                   (D.neural_granger, {"steps": 300})):
        A, M = fn(planted, 1, False, **kw)
        B, N = fn(clean, 1, False, **kw)
        assert A[1, 1, 0] == 1, fn.__name__
        assert np.array_equal(A[:, :, 0], B[:, :, 0]), fn.__name__
        assert np.array_equal(M[:, :, 0], N[:, :, 0]), fn.__name__


# ---------------------------------------------------------------------------
# Representation
# ---------------------------------------------------------------------------

def _laplace_latent_toy(sys_seed, ep_seed, n_ep, T=100, d=4, p=8, m=2, gain=1.0, noise=0.4):
    rng_sys = np.random.default_rng(sys_seed)
    W = rng_sys.normal(size=(d, d)) * 0.3
    C = rng_sys.normal(size=(m, d)) * 0.8
    G = rng_sys.normal(size=(p, d))
    rng = np.random.default_rng(ep_seed)
    xs, as_, zs = [], [], []
    for _ in range(n_ep):
        z = np.zeros((T + 1, d))
        a = np.zeros((T, m))
        u = np.zeros(m)
        for t in range(T):
            u = 0.8 * u + 0.6 * rng.normal(size=m)
            a[t] = u
            eps = noise * rng.laplace(size=d) / np.sqrt(2)
            z[t + 1] = 0.5 * z[t] + np.tanh(gain * (z[t] @ W + a[t] @ C)) / gain + eps
        x = z @ G.T + 0.02 * rng.normal(size=(T + 1, p))
        xs.append(x)
        as_.append(a)
        zs.append(z)
    return xs, as_, zs


def test_pca_and_ica_levels_interface_and_shape():
    xs, as_, zs = _laplace_latent_toy(sys_seed=3, ep_seed=30, n_ep=10, T=60, gain=0.3)
    for mdl in (R.PCABaseline(), R.ICAOnLevels()):
        mdl.fit(xs, as_)
        zh = mdl.transform(xs[0])
        assert zh.shape == (xs[0].shape[0], mdl.d_hat)
        assert mdl.d_hat == 4


def test_mcc_hungarian_recovers_permutation_and_sign():
    rng = np.random.default_rng(0)
    z = rng.laplace(size=(500, 4))
    perm = [2, 0, 3, 1]
    z_hat = -z[:, perm] * 3.0 + 0.1 * rng.normal(size=(500, 4))
    score, p = R._mcc_perm(z_hat, z)
    assert score > 0.95
    assert list(p) == [1, 3, 0, 2]  # z_hat column j matches true i where perm[j] = i


def _innovation_and_pca_mcc(sys_seed, gain=1.0, noise=0.4):
    xs, as_, _ = _laplace_latent_toy(sys_seed=sys_seed, ep_seed=30, n_ep=40, gain=gain, noise=noise)
    txs, _, tzs = _laplace_latent_toy(sys_seed=sys_seed, ep_seed=31, n_ep=5, gain=gain, noise=noise)
    zt = np.concatenate(tzs)
    mdl = R.InnovationUnmixing(seed=0).fit(xs, as_)
    assert mdl.d_hat == 4
    zh = np.concatenate([mdl.transform(x) for x in txs])
    pca = R.PCABaseline().fit(xs, as_)
    zp = np.concatenate([pca.transform(x) for x in txs])
    return mdl.mcc(zh, zt)[0], pca.mcc(zp, zt)[0]


def test_innovation_unmixing_beats_pca_on_laplace_toy():
    """Laplace-noise, TemporalDBN-like toy (tanh dynamics, innovation scale 0.4).
    Measured MCC is about 0.76 here; PCA scores about 0.58."""
    m_innov, m_pca = _innovation_and_pca_mcc(sys_seed=3)
    assert m_innov > 0.6, m_innov
    assert m_innov > m_pca, (m_innov, m_pca)


def test_innovation_unmixing_recovers_latents():
    m_innov, _ = _innovation_and_pca_mcc(sys_seed=3, gain=0.3, noise=0.4)
    assert m_innov > 0.9, m_innov
