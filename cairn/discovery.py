"""Structure-discovery baselines for the temporal causal model (Module C).

Every function takes ``(episodes, L, contemporaneous, **hyper)`` and returns
``(A, M)`` in the repository convention:

* ``A[l, j, i] = 1``  : z^j_{t+1-l} -> z^i_{t+1}   (l = 0..L; l = 0 is contemporaneous,
                        zero diagonal, acyclic).
* ``M[l-1, k, i] = 1``: a^k_{t+1-l} -> z^i_{t+1}   (action lag l = 1..L).

Episodes are dicts ``{"z": (T+1, d), "a": (T, m), "do_mask": (T, d)}`` where
``do_mask[t, i] = 1`` means ``z[t+1, i]`` was set by an intervention.

Prior knowledge used by every method: nothing causes actions, and actions act
with at least one step of delay (action lag 1 is the first lag).

Intervention handling (the do-mask is used wherever the method permits):

* ``granger_lasso``, ``neural_granger``: per-node regressions drop the rows
  where node i was intervened from node i's regression (exact exclusion).
* ``dynotears``: per-equation weights; residuals of intervened rows get weight 0.
* ``varlingam``: the VAR is fitted per equation with the same exclusion; the
  DirectLiNGAM ordering and the B0 estimate use only rows with no intervention
  at any node (the LiNGAM step needs a complete residual matrix).
* ``pcmci`` / ``pcmci+``: tigramite's mask is per (time, variable). A row in
  which node i was intervened is masked for the column of node i, and ParCorr is
  built with ``mask_type="xyz"``, so a sample is dropped from every test in which
  node i is the target, a parent or a conditioning variable. This is conservative:
  more samples are removed than the exact per-node exclusion would need.

Methods that cannot model contemporaneous effects (``granger_lasso``,
``neural_granger``) ignore ``contemporaneous`` and return an empty A[0].
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.linalg import expm
from scipy.optimize import minimize
from sklearn.linear_model import LassoCV


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _dims(episodes):
    d = np.asarray(episodes[0]["z"]).shape[1]
    m = np.asarray(episodes[0]["a"]).shape[1]
    return d, m


def _design(episodes, L):
    """Pooled lagged design over all valid target steps s = L..T (target z[s]).

    Returns a dict with
      Y    (N, d)     targets z[s]
      Zl   (N, L, d)  Zl[:, l-1] = z[s-l]
      Al   (N, L, m)  Al[:, l-1] = a[s-l]
      DO   (N, d)     bool, do_mask at the target (do_mask[s-1])
    """
    if L < 1:
        raise ValueError("L must be >= 1")
    d, m = _dims(episodes)
    Ys, Zs, As, DOs = [], [], [], []
    for ep in episodes:
        z = np.asarray(ep["z"], dtype=float)
        a = np.asarray(ep["a"], dtype=float).reshape(len(ep["a"]), m)
        dm = np.asarray(ep["do_mask"], dtype=float)
        T = a.shape[0]
        if z.shape != (T + 1, d):
            raise ValueError("z must have shape (T+1, d)")
        if T < L:
            raise ValueError("episode shorter than L")
        s = np.arange(L, T + 1)
        Ys.append(z[s])
        Zs.append(np.stack([z[s - l] for l in range(1, L + 1)], axis=1))
        As.append(np.stack([a[s - l] for l in range(1, L + 1)], axis=1)
                  if m > 0 else np.zeros((len(s), L, 0)))
        DOs.append(dm[s - 1] > 0.5)
    return dict(Y=np.concatenate(Ys), Zl=np.concatenate(Zs),
                Al=np.concatenate(As), DO=np.concatenate(DOs))


def _lag_matrix(D):
    """Columns [z lag1 (d) | ... | z lagL (d) | a lag1 (m) | ... | a lagL (m)]."""
    n = D["Y"].shape[0]
    return np.concatenate([D["Zl"].reshape(n, -1), D["Al"].reshape(n, -1)], axis=1)


def _standardize(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (X - mu) / sd, mu, sd


def _split_lag_coef(coef, d, m, L):
    """coef: (L*d + L*m, ...) in _lag_matrix layout -> (z part (L,d,...), a part (L,m,...))."""
    cz = coef[: L * d].reshape((L, d) + coef.shape[1:])
    ca = coef[L * d:].reshape((L, m) + coef.shape[1:])
    return cz, ca


def _greedy_dag(W, thresh):
    """Keep entries |W[j,i]| > thresh, adding in decreasing magnitude and skipping any
    edge that closes a directed cycle. Returns a 0/1 int matrix (zero diagonal)."""
    d = W.shape[0]
    out = np.zeros((d, d), dtype=int)
    cand = [(abs(W[j, i]), j, i) for j in range(d) for i in range(d)
            if j != i and abs(W[j, i]) > thresh]
    cand.sort(reverse=True)
    for _, j, i in cand:
        # adding j -> i closes a cycle iff i already reaches j
        if not _reaches(out, i, j):
            out[j, i] = 1
    return out


def _reaches(adj, src, dst):
    d = adj.shape[0]
    seen = np.zeros(d, dtype=bool)
    stack = [src]
    while stack:
        u = stack.pop()
        if u == dst:
            return True
        if seen[u]:
            continue
        seen[u] = True
        stack.extend(np.flatnonzero(adj[u]).tolist())
    return False


def _empty(L, d, m):
    return np.zeros((L + 1, d, d), dtype=int), np.zeros((L, m, d), dtype=int)


# ---------------------------------------------------------------------------
# PCMCI / PCMCI+ (tigramite, ParCorr)
# ---------------------------------------------------------------------------

def pcmci(episodes, L, contemporaneous, alpha=0.01, pc_alpha=0.2,
          return_info=False):
    """PCMCI (contemporaneous=False) or PCMCI+ (contemporaneous=True) with ParCorr.

    alpha: significance level. PCMCI: MCI-phase level (tigramite ``alpha_level``).
           PCMCI+: tigramite uses one level for all phases, so ``alpha`` is passed as
           its ``pc_alpha``.
    pc_alpha: PC1 screening level for PCMCI (tigramite default 0.2); unused by PCMCI+.
    Undirected contemporaneous links (PCMCI+ 'o-o' / 'x-x') are oriented from the
    lower to the higher variable index; if that orientation would close a cycle
    with the already-oriented links, the edge is dropped (see info).
    info keys: n_undirected (contemporaneous pairs left undirected by PCMCI+),
    n_cycle_dropped.
    """
    import tigramite.data_processing as pp
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.pcmci import PCMCI
    from tigramite.pcmciplus import PCMCIplus

    d, m = _dims(episodes)
    N = d + m
    tau_min = 0 if contemporaneous else 1

    data, mask = {}, {}
    for k, ep in enumerate(episodes):
        z = np.asarray(ep["z"], dtype=float)
        a = np.asarray(ep["a"], dtype=float).reshape(-1, m)
        dm = np.asarray(ep["do_mask"], dtype=float)
        T = a.shape[0]
        arr = np.zeros((T + 1, N))
        arr[:, :d] = z
        arr[:T, d:] = a                          # a[t] sits in row t: lag 1 for z[t+1]
        msk = np.zeros((T + 1, N), dtype=bool)
        msk[T, d:] = True                        # no action after the last step
        msk[1:, :d] = dm > 0.5                   # z[s] intervened <=> do_mask[s-1]
        data[k] = arr
        mask[k] = msk

    dataframe = pp.DataFrame(data, mask=mask, analysis_mode="multiple",
                             var_names=[f"z{i}" for i in range(d)] + [f"a{k}" for k in range(m)])

    # Link assumptions: nothing points into actions; actions only at lags >= 1;
    # z-parents at lag 0 (contemporaneous) only if requested.
    la = {}
    for j in range(N):
        la[j] = {}
        if j >= d:
            continue
        for i in range(d):
            for lag in range(tau_min, L + 1):
                if lag == 0:
                    if i != j:
                        la[j][(i, 0)] = "o?o"
                else:
                    la[j][(i, -lag)] = "-?>"
        for k in range(m):
            for lag in range(1, L + 1):
                la[j][(d + k, -lag)] = "-?>"

    if contemporaneous:
        # PCMCI+ in tigramite has a single significance level (pc_alpha) for both phases.
        pcmci_obj = PCMCIplus(dataframe=dataframe, cond_ind_test=ParCorr(significance="analytic", mask_type="xyz"),
                              verbosity=0)
        res = pcmci_obj.run_pcmciplus(tau_min=0, tau_max=L, pc_alpha=alpha,
                                      link_assumptions=la)
    else:
        pcmci_obj = PCMCI(dataframe=dataframe, cond_ind_test=ParCorr(significance="analytic", mask_type="xyz"),
                          verbosity=0)
        res = pcmci_obj.run_pcmci(tau_min=1, tau_max=L, pc_alpha=pc_alpha,
                                  link_assumptions=la, alpha_level=alpha)
    graph = res["graph"]

    A, M = _empty(L, d, m)
    info = {"n_undirected": 0, "n_cycle_dropped": 0}
    for l in range(1, L + 1):
        A[l, :d, :d] = (graph[:d, :d, l] == "-->").astype(int)
        M[l - 1, :, :] = (graph[d:, :d, l] == "-->").astype(int)

    if contemporaneous:
        pairs, directed = [], []
        for i in range(d):
            for j in range(i + 1, d):
                gij, gji = graph[i, j, 0], graph[j, i, 0]
                if gij == "-->":
                    directed.append((i, j))
                elif gji == "-->":
                    directed.append((j, i))
                elif gij in ("o-o", "x-x") or gji in ("o-o", "x-x"):
                    pairs.append((i, j))
        # Conflicting orientation rules can leave a directed cycle: keep the
        # stronger edges and drop the ones that would close it.
        val = np.abs(res["val_matrix"][:, :, 0])
        for i, j in sorted(directed, key=lambda e: -val[e]):
            if _reaches(A[0], j, i):
                info["n_cycle_dropped"] += 1
            else:
                A[0, i, j] = 1
        info["n_undirected"] = len(pairs)
        for i, j in pairs:
            if _reaches(A[0], j, i):
                info["n_cycle_dropped"] += 1
            else:
                A[0, i, j] = 1
    if return_info:
        return A, M, info
    return A, M


# ---------------------------------------------------------------------------
# VARLiNGAM (own implementation)
# ---------------------------------------------------------------------------

_K1, _K2, _GAM = 79.047, 7.4129, 0.37457


def _entropy_approx(u):
    """Hyvarinen (1998) maximum-entropy approximation of differential entropy
    for a standardized 1-D sample."""
    return ((1 + np.log(2 * np.pi)) / 2
            - _K1 * (np.mean(np.log(np.cosh(u))) - _GAM) ** 2
            - _K2 * (np.mean(u * np.exp(-u ** 2 / 2))) ** 2)


def _std1(u):
    u = u - u.mean()
    s = u.std()
    return u / (s if s > 1e-12 else 1.0)


def direct_lingam_order(E):
    """DirectLiNGAM causal ordering (Shimizu et al. 2011) with the pairwise
    likelihood-ratio measure of Hyvarinen & Smith (2013).

    For candidate i and other remaining j, D(i,j) = [H(x_i) + H(r_{j|i})] -
    [H(x_j) + H(r_{i|j})] equals I(x_i, r_{j|i}) - I(x_j, r_{i|j}). An exogenous
    variable has D(i,j) <= 0 for all j, so the root is argmin_i sum_j max(0, D)^2.
    """
    X = _std1_cols(np.asarray(E, dtype=float))
    remaining = list(range(X.shape[1]))
    order = []
    while len(remaining) > 1:
        pen = np.zeros(len(remaining))
        for a_idx, i in enumerate(remaining):
            xi = X[:, i]
            Hi = _entropy_approx(xi)
            for j in remaining:
                if j == i:
                    continue
                xj = X[:, j]
                rho = float(np.mean(xi * xj))
                r_j_i = _std1(xj - rho * xi)
                r_i_j = _std1(xi - rho * xj)
                D = (Hi + _entropy_approx(r_j_i)) - (_entropy_approx(xj) + _entropy_approx(r_i_j))
                pen[a_idx] += max(0.0, D) ** 2
        pick = remaining[int(np.argmin(pen))]
        order.append(pick)
        remaining.remove(pick)
        xp = X[:, pick]
        for j in remaining:
            X[:, j] = _std1(X[:, j] - np.mean(X[:, j] * xp) * xp)
    order.extend(remaining)
    return order


def _std1_cols(E):
    E = E - E.mean(axis=0)
    s = E.std(axis=0)
    return E / np.where(s < 1e-12, 1.0, s)


def varlingam(episodes, L, contemporaneous, thresh=0.05, thresh_a=None,
              return_info=False):
    """VARLiNGAM: VAR(L) with exogenous actions on standardized data, then DirectLiNGAM
    on the VAR residuals. Structural matrices B_l = (I - B0) Phi_l, Gamma_l = (I - B0) Psi_l.
    Entries with |coef| > thresh are kept. With contemporaneous=False the reduced-form
    VAR coefficients are thresholded directly (no B0 step).
    """
    ta = thresh if thresh_a is None else thresh_a   # action edges
    d, m = _dims(episodes)
    D = _design(episodes, L)
    Ys, mu_y, sd_y = _standardize(D["Y"])
    X = _lag_matrix(D)
    Xs, _, _ = _standardize(X)
    n = Ys.shape[0]
    Xd = np.concatenate([np.ones((n, 1)), Xs], axis=1)

    C = np.zeros((Xd.shape[1], d))
    for i in range(d):
        r = ~D["DO"][:, i]
        C[:, i] = np.linalg.lstsq(Xd[r], Ys[r, i], rcond=None)[0]
    E = Ys - Xd @ C                              # VAR residuals (all rows)
    Phi_z, Psi_a = _split_lag_coef(C[1:], d, m, L)   # (L,d_src,d_tgt), (L,m,d_tgt)

    A, M = _empty(L, d, m)
    info = {"n_complete_rows": 0}
    if not contemporaneous:
        for l in range(L):
            A[l + 1, :, :] = (np.abs(Phi_z[l]) > thresh).astype(int)
            M[l, :, :] = (np.abs(Psi_a[l]) > ta).astype(int)
        return (A, M, info) if return_info else (A, M)

    complete = ~D["DO"].any(axis=1)
    Ec = E[complete]
    info["n_complete_rows"] = int(complete.sum())
    order = direct_lingam_order(Ec)
    Ecs = _std1_cols(Ec)
    B0 = np.zeros((d, d))                        # B0[i, j]: j -> i
    for p, i in enumerate(order):
        if p == 0:
            continue
        pre = order[:p]
        coef = np.linalg.lstsq(Ecs[:, pre], Ecs[:, i], rcond=None)[0]
        B0[i, pre] = coef
    IminusB = np.eye(d) - B0
    # structural coefficients B_l = (I - B0) Phi_l, Gamma_l = (I - B0) Psi_l; rows = target
    Bz = np.stack([IminusB @ Phi_z[l].T for l in range(L)])     # (L, tgt, src)
    Ba = np.stack([IminusB @ Psi_a[l].T for l in range(L)])     # (L, tgt, m)
    A[0] = _greedy_dag(B0.T, thresh)            # B0.T[j, i]: j -> i
    for l in range(L):
        A[l + 1] = (np.abs(Bz[l].T) > thresh).astype(int)       # [src, tgt]
        M[l] = (np.abs(Ba[l].T) > ta).astype(int)           # [k, tgt]
    if return_info:
        return A, M, info
    return A, M


# ---------------------------------------------------------------------------
# DYNOTEARS (own implementation: linear SVAR, L1, NOTEARS acyclicity)
# ---------------------------------------------------------------------------

def _notears_h(W):
    E = expm(W * W)
    h = np.trace(E) - W.shape[0]
    grad = E.T * 2.0 * W
    return h, grad


def dynotears(episodes, L, contemporaneous, lambda_w=0.05, lambda_a=0.05, thresh=0.05,
              h_tol=1e-8, rho_max=1e12, max_outer=30, max_inner=500, return_info=False,
              thresh_a=None):
    """DYNOTEARS (Pamfil et al. 2020) on standardized data.

    Loss = 1/(2n) sum_{t,i} w_ti (y_ti - (Y W0 + X Theta)_ti)^2 + lambda_w (|W0| + |Theta_z|)_1
           + lambda_a |Theta_a|_1, subject to h(W0)=tr(exp(W0 o W0)) - d = 0 when contemporaneous.
    w_ti = 0 for rows where node i was intervened. Solved with the NOTEARS augmented
    Lagrangian and L-BFGS-B on split (positive / negative) variables.
    """
    ta = thresh if thresh_a is None else thresh_a   # action edges
    d, m = _dims(episodes)
    D = _design(episodes, L)
    Ys, _, _ = _standardize(D["Y"])
    Xs, _, _ = _standardize(_lag_matrix(D))
    n, p = Xs.shape
    Wt = (~D["DO"]).astype(float)

    nW = d * d
    nT = p * d
    P = nW + nT
    # bounds: positive/negative parts; diagonal of W0 (and W0 itself if not contemporaneous) fixed at 0
    ub = np.full(2 * P, np.inf)
    lb = np.zeros(2 * P)
    fixed = np.zeros(P, dtype=bool)
    diag_idx = [i * d + i for i in range(d)]
    fixed[diag_idx] = True
    if not contemporaneous:
        fixed[:nW] = True
    ub[:P][fixed] = 0.0
    ub[P:][fixed] = 0.0
    bounds = list(zip(lb, ub))

    # L1 weights: lambda_w on W0 and on z-lag coefficients, lambda_a on action coefficients.
    # Theta is (p, d) row-major, so the action rows are the last m*L rows of each column block.
    act_rows = np.zeros((p, d), dtype=bool)
    act_rows[L * d:, :] = True
    lam_vec = np.concatenate([np.full(nW, lambda_w),
                              np.where(act_rows.reshape(-1), lambda_a, lambda_w)])

    def unpack(theta):
        th = theta[:P] - theta[P:]
        return th[:nW].reshape(d, d), th[nW:].reshape(p, d)

    def objective(theta, alpha, rho):
        W0, Th = unpack(theta)
        R = Ys - Ys @ W0 - Xs @ Th
        Rw = Wt * R
        loss = 0.5 / n * np.sum(Rw * R)
        g0 = -(Ys.T @ Rw) / n
        gT = -(Xs.T @ Rw) / n
        g = np.concatenate([g0.reshape(-1), gT.reshape(-1)])
        h, gh = (_notears_h(W0) if contemporaneous else (0.0, np.zeros((d, d))))
        coef = alpha + rho * h
        g[:nW] += coef * gh.reshape(-1)
        g[fixed] = 0.0
        pen = np.sum(lam_vec * (theta[:P] + theta[P:]))
        f = loss + pen + alpha * h + 0.5 * rho * h * h
        grad = np.concatenate([g + lam_vec, -g + lam_vec])
        return f, grad

    theta = np.zeros(2 * P)
    alpha, rho = 0.0, 1.0
    n_outer = 0
    h_val = 0.0
    if contemporaneous:
        h_prev = np.inf
        for n_outer in range(1, max_outer + 1):
            res = minimize(objective, theta, args=(alpha, rho), jac=True, method="L-BFGS-B",
                           bounds=bounds, options={"maxiter": max_inner})
            theta = res.x
            W0, _ = unpack(theta)
            h_val, _ = _notears_h(W0)
            if abs(h_val) <= h_tol or rho > rho_max:
                break
            alpha += rho * h_val
            if h_val > 0.25 * h_prev:
                rho *= 10.0
            h_prev = h_val
    else:
        res = minimize(objective, theta, args=(0.0, 0.0), jac=True, method="L-BFGS-B",
                       bounds=bounds, options={"maxiter": max_inner})
        theta = res.x

    W0, Th = unpack(theta)
    A, M = _empty(L, d, m)
    if contemporaneous:
        A[0] = _greedy_dag(W0, thresh)
    for l in range(L):
        A[l + 1] = (np.abs(Th[l * d:(l + 1) * d]) > thresh).astype(int)
        M[l] = (np.abs(Th[L * d + l * m: L * d + (l + 1) * m]) > ta).astype(int)
    info = {"h": float(h_val), "outer_iters": n_outer}
    if return_info:
        return A, M, info
    return A, M


# ---------------------------------------------------------------------------
# Granger-Lasso (per-node LassoCV on lags)
# ---------------------------------------------------------------------------

def granger_lasso(episodes, L, contemporaneous=False, thresh=0.05, cv=3, seed=0,
                  thresh_a=None):
    """Per-node LassoCV of z^i_{t+1} on all lagged z and a (standardized); an edge
    is kept when |coef| > thresh. No contemporaneous effects (A[0] stays empty)."""
    ta = thresh if thresh_a is None else thresh_a   # action edges
    d, m = _dims(episodes)
    D = _design(episodes, L)
    Ys, _, _ = _standardize(D["Y"])
    Xs, _, _ = _standardize(_lag_matrix(D))
    A, M = _empty(L, d, m)
    for i in range(d):
        r = ~D["DO"][:, i]
        reg = LassoCV(cv=cv, random_state=seed, max_iter=10000)
        reg.fit(Xs[r], Ys[r, i])
        cz, ca = _split_lag_coef(reg.coef_, d, m, L)
        for l in range(L):
            A[l + 1, :, i] = (np.abs(cz[l]) > thresh).astype(int)
            M[l, :, i] = (np.abs(ca[l]) > ta).astype(int)
    return A, M


# ---------------------------------------------------------------------------
# Neural Granger (cMLP, Tank et al. 2021) with group lasso + proximal step
# ---------------------------------------------------------------------------

def neural_granger(episodes, L, contemporaneous=False, lam=0.05, steps=3000, hidden=10,
                   step_size=0.05, thresh=1e-8, seed=0, ridge=0.01):
    """cMLP (Tank et al. 2021): one MLP per target node over all lagged inputs, group lasso
    with one group per input column (variable, lag) = norm of that column of the first layer
    across hidden units. Optimised by full-batch proximal gradient descent (ISTA with
    Nesterov momentum): gradient step on the smooth loss, then group soft-thresholding with
    threshold step_size * lam, so inactive groups become exactly zero. The per-node loss
    excludes the rows where that node was intervened. No contemporaneous effects
    (A[0] stays empty).
    """
    d, m = _dims(episodes)
    D = _design(episodes, L)
    Ys, _, _ = _standardize(D["Y"])
    Xs, _, _ = _standardize(_lag_matrix(D))
    n, P = Xs.shape
    g = torch.Generator().manual_seed(seed)
    X = torch.tensor(Xs, dtype=torch.float64)
    Y = torch.tensor(Ys, dtype=torch.float64)
    wmask = torch.tensor((~D["DO"]).astype(float), dtype=torch.float64).T   # (d, n)
    cnt = wmask.sum(dim=1).clamp_min(1.0)
    init = _init_first_layer(d, hidden, P, g)
    params = {
        "W": torch.from_numpy(np.asarray(init, dtype=np.float64)).clone(),
        "b1": torch.zeros(d, hidden, dtype=torch.float64),
        "W2": torch.randn(d, hidden, generator=g, dtype=torch.float64) / np.sqrt(hidden),
        "b2": torch.zeros(d, dtype=torch.float64),
    }
    cur = {k: v.clone().requires_grad_(True) for k, v in params.items()}
    prev = {k: v.clone() for k, v in params.items()}
    t_k = 1.0

    def smooth_loss(p):
        pre = torch.einsum("bp,nhp->nbh", X, p["W"]) + p["b1"][:, None, :]
        out = torch.einsum("nbh,nh->nb", torch.tanh(pre), p["W2"]) + p["b2"][:, None]
        err = (out - Y.T) ** 2                                              # (d, n)
        # Ridge on the output layer: without it a node can shrink the first
        # layer and grow the second, which cancels the group penalty.
        return ((err * wmask).sum(dim=1) / cnt).sum() \
            + ridge * (p["W2"] ** 2).sum()

    for _ in range(steps):
        loss = smooth_loss(cur)
        grads = torch.autograd.grad(loss, list(cur.values()))
        new = {}
        with torch.no_grad():
            for (k, v), gr in zip(cur.items(), grads):
                new[k] = v - step_size * gr
            gn = new["W"].norm(dim=1, keepdim=True)                         # (d, 1, P)
            scale = torch.clamp(1.0 - step_size * lam / gn.clamp_min(1e-300), min=0.0)
            new["W"] = new["W"] * scale
        t_next = 0.5 * (1 + np.sqrt(1 + 4 * t_k * t_k))
        mom = (t_k - 1) / t_next
        with torch.no_grad():
            nxt = {k: new[k] + mom * (new[k] - prev[k]) for k in new}
        prev = {k: new[k].detach().clone() for k in new}
        cur = {k: v.clone().requires_grad_(True) for k, v in nxt.items()}
        t_k = t_next
    with torch.no_grad():
        gn = prev["W"].norm(dim=1).numpy()                                  # (d, P)
    cz = gn[:, : L * d].reshape(d, L, d)                                    # [target, lag, src]
    ca = gn[:, L * d:].reshape(d, L, m)
    A, M = _empty(L, d, m)
    for l in range(L):
        A[l + 1] = (cz[:, l, :] > thresh).T.astype(int)                     # [src, tgt]
        M[l] = (ca[:, l, :] > thresh).T.astype(int)                         # [k, tgt]
    return A, M


def _init_first_layer(d, hidden, P, g):
    """Uniform(-1/sqrt(P), 1/sqrt(P)) first-layer init for d independent node MLPs."""
    u = torch.rand(d, hidden, P, generator=g, dtype=torch.float64)
    return (2 * u - 1) / np.sqrt(P)


__all__ = ["pcmci", "varlingam", "dynotears", "granger_lasso", "neural_granger",
           "direct_lingam_order"]
