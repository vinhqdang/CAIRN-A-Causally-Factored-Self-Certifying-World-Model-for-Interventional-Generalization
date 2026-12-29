"""Innovation-based unmixing of observations into latent state coordinates (Module C).

Observations x_t in R^p are assumed to be an (unknown) mixing of latent states:
x_t = G z_t (+ small noise). Given a set of episodes, the representation is found by

  (i)   PCA on pooled observations, keeping d_hat components (d_ratio: largest
        eigenvalue-ratio gap among the first min(p,T)//2 eigenvalues; d_parallel:
        parallel analysis, both exposed, d_ratio is used unless var_threshold is set);
  (ii)  a one-step predictor of the PC scores from (scores_t, a_t) (small torch MLP),
        with out-of-fold residuals from 2-fold cross-fitting over episodes;
  (iii) FastICA (logcosh) on those residuals, with several random restarts and the
        restart of highest non-Gaussianity kept. The ICA unmixing composed with the
        PCA projection is the representation W_unmix. Applied to the PC scores of
        the levels it yields z_hat, which is scaled to unit variance.

Because innovations are G times the latent noise while levels are G times the state,
the same linear unmixing that whitens the innovations recovers the state.

Baselines with the same fit/transform interface: PCABaseline (PCA scores, no dynamics)
and ICAOnLevels (FastICA on the PC scores of levels, no dynamics).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import FastICA

_GAUSS_LOGCOSH = 0.37456710  # E[log cosh(N(0,1))]


def _pooled_pca(X):
    """Return (mu, eigvals desc, eigvecs columns) of the sample covariance of X."""
    mu = X.mean(axis=0)
    Xc = X - mu
    cov = Xc.T @ Xc / max(1, Xc.shape[0] - 1)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    return mu, vals[order], vecs[:, order]


def ratio_gap_dimension(eigvals, T):
    """Largest eigenvalue-ratio gap lambda_k / lambda_{k+1}, with the gap position k
    searched among the first K = max(2, min(p,T)//2) eigenvalues (k = 1..K, and
    lambda_{K+1} is used when it exists). Returns k, i.e. the number of components."""
    p = len(eigvals)
    K = min(p - 1, max(2, min(p, T) // 2))
    if K < 1:
        return 1
    lam = np.maximum(np.asarray(eigvals, dtype=float), 1e-12)
    ratios = lam[:K] / lam[1:K + 1]
    return int(np.argmax(ratios)) + 1


def parallel_analysis_dimension(X, n_reps=20, quantile=0.95, seed=0):
    """Horn's parallel analysis on the correlation matrix: number of leading observed
    eigenvalues above the given quantile of eigenvalues of Gaussian data of the same size."""
    n, p = X.shape
    Xs = (X - X.mean(axis=0)) / np.where(X.std(axis=0) < 1e-12, 1.0, X.std(axis=0))
    obs = np.sort(np.linalg.eigvalsh(Xs.T @ Xs / (n - 1)))[::-1]
    rng = np.random.default_rng(seed)
    null = np.empty((n_reps, p))
    for r in range(n_reps):
        G = rng.normal(size=(n, p))
        null[r] = np.sort(np.linalg.eigvalsh(G.T @ G / (n - 1)))[::-1]
    thr = np.quantile(null, quantile, axis=0)
    k = 0
    for o, t in zip(obs, thr):
        if o > t:
            k += 1
        else:
            break
    return max(1, k)


def _non_gaussianity(S):
    """Sum over components of (E[log cosh s] - E[log cosh nu])^2 for unit-variance S."""
    lc = np.mean(np.log(np.cosh(np.clip(S, -50, 50))), axis=0)
    return float(np.sum((lc - _GAUSS_LOGCOSH) ** 2))


def _mcc_perm(z_hat, z_true):
    """Mean absolute correlation under the Hungarian assignment, and the permutation:
    perm[i] = column of z_hat matched to true dimension i."""
    d_true = z_true.shape[1]
    Zh = (z_hat - z_hat.mean(0)) / np.where(z_hat.std(0) < 1e-12, 1.0, z_hat.std(0))
    Zt = (z_true - z_true.mean(0)) / np.where(z_true.std(0) < 1e-12, 1.0, z_true.std(0))
    C = np.abs(Zt.T @ Zh) / Zh.shape[0]               # (d_true, d_hat)
    rows, cols = linear_sum_assignment(-C)
    perm = np.full(d_true, -1, dtype=int)
    perm[rows] = cols
    score = float(np.mean(C[rows, cols]))
    return score, perm


class _ScoreMLP(nn.Module):
    """Small MLP with a linear skip connection: f(x) = Linear(x) + MLP(x)."""

    def __init__(self, d_in, d_out, hidden=32):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, d_out))

    def forward(self, x):
        return self.lin(x) + self.net(x)


def _fit_predictor(F, Y, ep, steps, lr, hidden, seed, batch=512):
    """Minibatch Adam with cosine decay on the one-step squared error."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    net = _ScoreMLP(F.shape[1], Y.shape[1], hidden)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    Ft = torch.tensor(F, dtype=torch.float32)
    Yt = torch.tensor(Y, dtype=torch.float32)
    for _ in range(steps):
        idx = torch.randint(len(Ft), (min(batch, len(Ft)),), generator=gen)
        opt.zero_grad()
        ((net(Ft[idx]) - Yt[idx]) ** 2).mean().backward()
        opt.step()
        sched.step()
    net.eval()
    return net


class InnovationUnmixing:
    """Latent-state representation from observations and actions (see module docstring).

    Parameters
    ----------
    var_threshold : float or None. If given, d_hat is the number of PCs whose share of
        the total variance is >= var_threshold (overrides d_ratio); otherwise d_ratio.
    hidden, steps, lr : predictor MLP width, Adam steps and initial learning rate.
    rounds : number of residual-whitening refits of the predictor.
    n_ica_restarts : number of random FastICA restarts (highest non-Gaussianity kept).
    seed : base random seed.

    Attributes after fit: d_hat, d_ratio, d_parallel, mu_ (p,), pcs_ (p, d_hat),
    score_mu_, score_sd_ (d_hat,) standardization of PC scores, ica_ (FastICA on the
    predictor residuals), W_unmix (d_hat, d_hat) = ica_.components_,
    scale_ (d_hat,), ica_non_gauss_.
    """

    def __init__(self, var_threshold=None, hidden=64, steps=2000, lr=3e-3,
                 n_ica_restarts=5, seed=0, rounds=3):
        self.var_threshold = var_threshold
        self.hidden = hidden
        self.steps = steps
        self.rounds = rounds
        self.lr = lr
        self.n_ica_restarts = n_ica_restarts
        self.seed = seed

    def _scores(self, x):
        """PC scores of observations, standardized by the training score statistics."""
        S = (np.asarray(x, dtype=float) - self.mu_) @ self.pcs_
        return (S - self.score_mu_) / self.score_sd_

    def _unmixed(self, x):
        Sn = self._scores(x)
        return (Sn - self.ica_.mean_) @ self.W_unmix.T

    def fit(self, xs, as_):
        if len(xs) != len(as_):
            raise ValueError("xs and as_ must have the same length")
        xs = [np.asarray(x, dtype=float) for x in xs]
        as_ = [np.asarray(a, dtype=float) for a in as_]
        X_all = np.concatenate(xs, axis=0)
        T = int(np.median([a.shape[0] for a in as_]))
        self.mu_, vals, vecs = _pooled_pca(X_all)
        p = X_all.shape[1]
        self.d_ratio = ratio_gap_dimension(vals, T)
        self.d_parallel = parallel_analysis_dimension(X_all, seed=self.seed)
        if self.var_threshold is not None:
            share = vals / np.sum(vals)
            self.d_hat = max(1, min(p, int(np.sum(share >= self.var_threshold))))
        else:
            self.d_hat = self.d_ratio
        d = self.d_hat
        self.pcs_ = vecs[:, :d]

        raw = [(x - self.mu_) @ self.pcs_ for x in xs]
        S_all = np.concatenate(raw, axis=0)
        self.score_mu_ = S_all.mean(axis=0)
        self.score_sd_ = S_all.std(axis=0) + 1e-12
        scores = [(S - self.score_mu_) / self.score_sd_ for S in raw]

        # (ii) one-step predictor (scores_t, a_t) -> scores_{t+1}; out-of-fold residuals
        # from 2-fold cross-fitting over episodes (episode k goes to fold k % 2).
        F_list, Y_list, ep_list = [], [], []
        for k, (S, a) in enumerate(zip(scores, as_)):
            F_list.append(np.concatenate([S[:-1], a], axis=1))
            Y_list.append(S[1:])
            ep_list.append(np.full(S.shape[0] - 1, k))
        F = np.concatenate(F_list)
        Yt = np.concatenate(Y_list)
        ep = np.concatenate(ep_list)
        fold = ep % 2
        if len(xs) < 2:
            raise ValueError("cross-fitting needs at least 2 episodes")
        # The latent-to-score map is ill conditioned, so a squared error in
        # score units ignores directions in which innovations are small.
        # Each round therefore refits in coordinates that whiten the
        # residual of the previous round (Gaussian likelihood with an
        # unrestricted covariance, by block ascent).
        R = np.eye(d)
        for it in range(self.rounds):
            resid = np.zeros_like(Yt)
            # The target is the increment, so the skip layer starts close.
            Yw = (Yt - F[:, :d]) @ R.T
            Fw = np.concatenate([F, F[:, :d] @ R.T], axis=1)
            fsd = Fw.std(0) + 1e-12
            ysd = Yw.std(0) + 1e-12
            for f in (0, 1):
                tr, te = fold != f, fold == f
                net = _fit_predictor((Fw / fsd)[tr], (Yw / ysd)[tr], ep[tr],
                                     self.steps, self.lr, self.hidden,
                                     self.seed + f)
                with torch.no_grad():
                    pred = net(torch.tensor((Fw / fsd)[te],
                                            dtype=torch.float32)).numpy()
                resid[te] = (Yw[te] - pred * ysd) @ np.linalg.inv(R).T
            val, vec = np.linalg.eigh(np.cov(resid.T).reshape(d, d))
            R = (vec / np.sqrt(np.maximum(val, 1e-12))).T
        self.resid_ = resid

        # (iii) FastICA on the out-of-fold residuals; restarts, keep most non-Gaussian
        best, best_score = None, -np.inf
        for r in range(self.n_ica_restarts):
            ica = FastICA(n_components=d, fun="logcosh", max_iter=2000, tol=1e-5,
                          whiten="unit-variance", random_state=self.seed + 1000 + r)
            ica.fit(resid)
            score = _non_gaussianity(ica.transform(resid))
            if score > best_score:
                best, best_score = ica, score
        self.ica_ = best
        self.ica_non_gauss_ = best_score
        # components_ maps raw residuals to sources (whitening included).
        self.W_unmix = best.components_

        Z_train = np.concatenate([(S - best.mean_) @ self.W_unmix.T for S in scores])
        self.scale_ = Z_train.std(axis=0) + 1e-12
        return self

    def transform(self, x):
        """Observations (T+1, p) -> z_hat (T+1, d_hat), scaled to unit variance on the fit data."""
        return self._unmixed(x) / self.scale_

    @staticmethod
    def mcc(z_hat, z_true):
        return _mcc_perm(np.asarray(z_hat, float), np.asarray(z_true, float))


class PCABaseline:
    """PCA scores (same d_hat rule as InnovationUnmixing), unit-variance scaled. No dynamics."""

    def __init__(self, var_threshold=None, seed=0):
        self.var_threshold = var_threshold
        self.seed = seed

    def fit(self, xs, as_):
        X_all = np.concatenate([np.asarray(x, float) for x in xs], axis=0)
        T = int(np.median([np.asarray(a).shape[0] for a in as_]))
        mu, vals, vecs = _pooled_pca(X_all)
        self.d_ratio = ratio_gap_dimension(vals, T)
        self.d_parallel = parallel_analysis_dimension(X_all, seed=self.seed)
        if self.var_threshold is not None:
            self.d_hat = max(1, int(np.sum(vals / np.sum(vals) >= self.var_threshold)))
        else:
            self.d_hat = self.d_ratio
        self.mu_, self.pcs_ = mu, vecs[:, : self.d_hat]
        self.scale_ = (np.concatenate([self._scores(x) for x in xs]).std(0) + 1e-12)
        return self

    def _scores(self, x):
        return (np.asarray(x, float) - self.mu_) @ self.pcs_

    def transform(self, x):
        return self._scores(x) / self.scale_

    @staticmethod
    def mcc(z_hat, z_true):
        return _mcc_perm(np.asarray(z_hat, float), np.asarray(z_true, float))


class ICAOnLevels(PCABaseline):
    """FastICA (logcosh, best of several restarts) on the PC scores of the levels. No dynamics,
    so it can only unmix the marginal distribution of the observations."""

    def __init__(self, var_threshold=None, n_ica_restarts=5, seed=0):
        super().__init__(var_threshold=var_threshold, seed=seed)
        self.n_ica_restarts = n_ica_restarts

    def fit(self, xs, as_):
        super().fit(xs, as_)
        S = np.concatenate([self._scores(x) for x in xs], axis=0)
        best, best_score = None, -np.inf
        for r in range(self.n_ica_restarts):
            ica = FastICA(n_components=self.d_hat, fun="logcosh", max_iter=2000, tol=1e-5,
                          whiten="unit-variance", random_state=self.seed + 2000 + r)
            ica.fit(S)
            score = _non_gaussianity(ica.transform(S))
            if score > best_score:
                best, best_score = ica, score
        self.ica_ = best
        self.scale_ = (np.concatenate([self._src(x) for x in xs]).std(0) + 1e-12)
        return self

    def _src(self, x):
        return self.ica_.transform(self._scores(x))

    def transform(self, x):
        return self._src(x) / self.scale_


__all__ = ["InnovationUnmixing", "PCABaseline", "ICAOnLevels", "ratio_gap_dimension",
           "parallel_analysis_dimension"]
