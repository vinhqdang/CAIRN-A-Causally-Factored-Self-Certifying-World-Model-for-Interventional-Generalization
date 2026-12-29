"""Adapters for code published by the authors of four baselines.

The repositories are not part of this project; the first two carry no licence
that allows redistribution.  Clone them and point CAIRN_EXTERNAL at the
folder that holds them:

    git clone https://github.com/shaersh/cctm            (commit a9feb79)
    git clone https://github.com/DMIRLAB-Group/idol      (commit 1a997f0)
    git clone https://github.com/CIPHOD/pyCIPHOD
    git clone https://github.com/aaronhan223/watch

``conditional_ctm`` is Shaer et al. (arXiv:2602.13848), ``IDOL`` is Li et al.
(ICLR 2025), ``ts_dci`` is Ruer et al. (arXiv:2608.21117), and ``watch`` is
Prinster et al. (ICML 2025).  Hyperparameters are those of the published
scripts except where a docstring says otherwise.
"""

from __future__ import annotations

import contextlib
import importlib
import os
import sys
import types
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
import torch

from cairn.representation import PCABaseline, _mcc_perm

EXT = os.environ.get("CAIRN_EXTERNAL", os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..",
    "external"))


def _use(*path):
    p = os.path.abspath(os.path.join(EXT, *path))
    if not os.path.isdir(p):
        raise FileNotFoundError(f"{p} not found, see {__file__}")
    if p not in sys.path:
        sys.path.append(p)


def _load(name, *path):
    """Import a module of one repository.  Two of them have a top-level
    module "utils", so the search path and that name are used only here."""
    if name in sys.modules:
        return sys.modules[name]
    p = os.path.abspath(os.path.join(EXT, *path))
    if not os.path.isdir(p):
        raise FileNotFoundError(f"{p} not found, see {__file__}")
    other = sys.modules.pop("utils", None)
    sys.path.insert(0, p)
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(p)
        sys.modules.pop("utils", None)
        if other is not None:
            sys.modules["utils"] = other


def conditional_ctm(ref, stream, ci_delta=0.1, D=0.5, C=0.05, smooth=1e-6,
                    margin=None):
    """log wealth (T, d) of the authors' CondCTM, one test per column.
    Defaults are the settings of the authors' synthetic experiments.
    ``margin`` (scalar or one value per column) replaces the DKW band where it
    is larger; the test itself is unchanged."""
    CondCTM = _load("cond_ctm", "cctm").CondCTM
    out = np.empty(np.shape(stream))
    for j in range(out.shape[1]):
        t = CondCTM(ci_delta, ref[:, j], D=D, C=C, smooth_param=smooth)
        if margin is not None:
            e = max(float(np.broadcast_to(margin, out.shape[1])[j]),
                    float(t.interval_eps))
            t.interval_eps = t.repr_eps = e
            t.optim = type(t.optim)(e, D)
        # Same function as theirs, by binary search instead of a full scan.
        s = np.sort(ref[:, j])
        t.cal_ecdf = lambda x, s=s: np.searchsorted(s, x, "right") / len(s)
        out[:, j] = np.cumsum(np.log([t.step(float(x))[0]
                                      for x in stream[:, j]]))
    return out


class IDOL(PCABaseline):
    """Authors' IDOL module, trained on windows of six steps as in their
    data. The number of epochs is chosen on held-out seeds, because our
    training set is far smaller than theirs.  It has no input for actions, so with ``actions=True`` the action
    is appended to the observation and the latent state, and the latents
    that match the actions are dropped after training."""

    def __init__(self, epochs=30, lr=1e-3, beta=3e-3, gamma=1e-2, theta=1e-4,
                 hidden=128, length=6, batch=64, actions=True, seed=0):
        super().__init__(seed=seed)
        self.cfg = dict(lr=lr, beta=beta, gamma=gamma, theta=theta,
                        hidden_dim=hidden)
        self.epochs, self.length, self.batch = epochs, length, batch
        self.actions, self.seed = actions, seed

    def _obs(self, x, a):
        x = (np.asarray(x) - self.mx) / self.sx
        if not self.actions:
            return x
        a = (np.asarray(a) - self.ma) / self.sa
        return np.concatenate([x, np.concatenate([a, a[-1:]])], 1)

    def fit(self, xs, as_):
        _use("idol", "IDOL_synthetic")
        warnings.filterwarnings("ignore")
        from IDOL.modules.instantaneous import InstantaneousProcess
        super().fit(xs, as_)                      # only to choose d_hat
        X, A = np.concatenate(xs), np.concatenate(as_)
        self.mx, self.sx = X.mean(0), X.std(0)
        self.ma, self.sa = A.mean(0), A.std(0)
        O = [self._obs(x, a) for x, a in zip(xs, as_)]
        n = self.length
        W = torch.tensor(np.concatenate(
            [np.lib.stride_tricks.sliding_window_view(o[:-1], n, 0)[::n]
             .transpose(0, 2, 1) for o in O]), dtype=torch.float32)
        k = self.d_hat + (A.shape[1] if self.actions else 0)
        torch.manual_seed(self.seed)
        self.net = InstantaneousProcess(
            input_dim=W.shape[2], z_dim=k, z_dim_fix=k, z_dim_change=0, lag=1,
            nclass=1, embedding_dim=2, **self.cfg)
        opt = self.net.configure_optimizers()[0][0]
        m = self.net
        for _ in range(self.epochs):
            for ix in torch.randperm(len(W)).split(self.batch):
                f = m.forward({"xt": W[ix], "yt": None})
                sp, rec, kn, kf = m.loss_function(*f[:5], None)
                loss = rec + m.beta * kn + m.gamma * kf + m.theta * sp
                opt.zero_grad()
                loss.backward()
                opt.step()
        Z = np.concatenate([self._latent(o) for o in O])
        self.keep = np.arange(k)
        if self.actions:
            U = np.concatenate([np.concatenate([a, a[-1:]]) for a in as_])
            _, perm = _mcc_perm(Z, U)
            self.keep = np.setdiff1d(self.keep, np.asarray(perm))
        self.mz, self.sz = Z[:, self.keep].mean(0), Z[:, self.keep].std(0)
        return self

    @torch.no_grad()
    def _latent(self, o):
        return self.net.net(torch.tensor(o, dtype=torch.float32))[1].numpy()

    def transform(self, x, a=None):
        # Without the action the encoder gets its mean, which is zero.
        a = np.tile(self.ma, (len(x) - 1, 1)) if a is None else a
        return (self._latent(self._obs(x, a))[:, self.keep] - self.mz) \
            / self.sz


def _moments(df):
    X = df.to_numpy(float)
    X = X - X.mean(0)
    return X.T @ X, len(X), {c: i for i, c in enumerate(df.columns)}


def _ols(mom, y, preds):
    """Residual variance, dof, and (coefficient, standard error) of preds[0]
    in the regression of y on preds with intercept."""
    S, n, ix = mom
    j, P = ix[y], [ix[p] for p in preds]
    dof = n - len(P) - 1
    if not P:
        return S[j, j] / dof, dof, None
    inv = np.linalg.pinv(S[np.ix_(P, P)])
    b = inv @ S[P, j]
    s2 = max(S[j, j] - b @ S[P, j], 0.0) / dof
    return s2, dof, (b[0], np.sqrt(s2 * inv[0, 0]))


def ts_dci(normal, anomalous, L=1, sparsity=0.05, max_set=2, fast=True):
    """Authors' TsDCI on episode dicts; returns {"score": (d,), "roots"}.

    Their search over conditioning sets is exponential in the number of
    lagged variables, so we allow sets of at most ``max_set`` variables and,
    in addition, the full set.  ``fast`` computes their regression statistics
    from covariance matrices instead of refitting from the raw rows; the
    p-values are the same.  Actions enter as lagged variables only.

    Their output is a set of root causes, the targets of oriented edges.  We
    order it by the smallest |z| that an incoming edge reached over all
    conditioning sets, i.e. by the strength with which it was kept.
    """
    _use("pyCIPHOD", "src")
    from pyciphod.causal_discovery.difference import ts_diff_constraint_based \
        as T
    from pyciphod.utils.time_series.data_format import DTimeVar
    d, m = normal[0]["z"].shape[1], normal[0]["a"].shape[1]
    cols = [DTimeVar(f"z{i:02d}", -l) for l in range(L + 1)
            for i in range(d)] \
        + [DTimeVar(f"a{k:02d}", -l) for l in range(1, L + 1)
           for k in range(m)]

    def frame(eps):
        X = []
        for e in eps:
            s = np.arange(L, len(e["a"]) + 1)
            X.append(np.concatenate(
                [e["z"][s - l] for l in range(L + 1)]
                + [e["a"][s - l] for l in range(1, L + 1)], 1))
        return pd.DataFrame(np.concatenate(X), columns=cols)

    f1, f2 = frame(normal), frame([anomalous])
    M1, M2 = _moments(f1), _moments(f2)
    kept = {}

    class Test(T.LinearRegressionCoefficientEqualityTest):
        def get_pvalue(self, df1, df2):
            pr = [self.x] + list(self.cond_list or [])
            (b1, s1), (b2, s2) = (_ols(M, self.y, pr)[2] for M in (M1, M2))
            z = abs(b1 - b2) / np.sqrt(s1 ** 2 + s2 ** 2)
            e = frozenset((self.x, self.y))
            kept[e] = min(kept.get(e, np.inf), z)
            if not fast:
                return super().get_pvalue(df1, df2)
            return 2 * (1 - T.stats.norm.cdf(z))

    class Bounded(T.TsDCI):
        def _powerset(self, nodes, max_set_size=None):
            nodes = sorted(nodes)
            for k in range(max_set + 1):
                yield from combinations(nodes, k)
            yield tuple(nodes)

        def _ols_residual_variance(self, df, target, regressors):
            if not fast:
                return super()._ols_residual_variance(df, target, regressors)
            return _ols(M1 if df is self._df1 else M2, target,
                        list(regressors))[:2]

    g = Bounded(sparsity=sparsity, eq_test=Test).run(f1, f2)
    score = np.full(d, -np.inf)
    for u, v in g.get_directed_edges():
        i = int(v.name[1:])
        score[i] = max(score[i], kept[frozenset((u, v))])
    return {"score": score, "roots": np.flatnonzero(np.isfinite(score))}


def composite_jumper(p):
    """Log wealth of the authors' composite_jumper_martingale.  The same
    recursion, rescaled at each step, because theirs overflows on long
    streams with a strong shift."""
    J = np.array([1e-4, 1e-3, 1e-2, 0.1, 1.0])[:, None]
    e = np.array([-1.0, 0.0, 1.0])
    S, C, base, out = np.full((5, 3), 1 / 3), 1.0, 0.0, np.empty(len(p))
    for t, v in enumerate(p):
        S = ((1 - J) * S + J / 3 * C) * (1 + (v - 0.5) * e)
        C = S.sum() / 5
        base += np.log(C)
        out[t] = base
        S, C = S / C, 1.0
    return out


def _watch_modules():
    """Their modules import a data-set downloader that is not needed here."""
    sys.modules.setdefault("ucimlrepo", types.SimpleNamespace(
        fetch_ucirepo=None))
    p_values = _load("p_values", "watch", "src")
    martingales = _load("martingales", "watch", "src")
    # Prediction-set quantiles do not enter the p-values and are slow.
    p_values.weighted_quantile = lambda *a: 0.0
    p_values.calculate_p_values_and_quantiles = lambda s, *a: (
        p_values.calculate_p_values(s), 0.0, 0.0)
    return p_values, martingales


def watch(ref, stream, train_x, ref_x, stream_x, seed=0, sched=1000):
    """Authors' WATCH, method "fixed_cal_dyn" of their tabular experiments,
    and their unweighted conformal test martingale, method "none".

    ref (n, k), stream (T, k): nonconformity scores, one test per column; the
    covariates are shared by all columns.  An unweighted martingale on the
    nearest-neighbour distance of the covariates to ``train_x`` decides when
    weighting starts; it needs wealth 100 or Shiryaev-Roberts statistic
    ``sched``, whichever comes first (the paper's rule; their script starts
    weighting only if the second one is first).  From then on the calibration set is
    fixed and weighted by an online logistic density ratio.  Martingales start
    at deployment.  Returns {"watch", "watch_unweighted"} -> log wealth (T, k)
    and the covariate alarm "x_alarm".
    """
    P, M = _watch_modules()
    from sklearn.neighbors import NearestNeighbors
    state = np.random.get_state()
    np.random.seed(seed)
    n, (T, k) = len(ref), stream.shape
    args = types.SimpleNamespace(alpha=0.1, cs_type="abs")
    out = {m: np.empty((T, k)) for m in ("watch", "watch_unweighted")}

    def wealth(p):
        return composite_jumper(p[n:])

    with open(os.devnull, "w") as f, contextlib.redirect_stdout(f):
        nn = NearestNeighbors(n_neighbors=1).fit(train_x)
        dist = nn.kneighbors(np.concatenate([ref_x, stream_x]))[0][:, 0]
        _, m, _, a = M.composite_jumper_martingale(
            P.calculate_p_values(dist)[n:], return_alarm=True)
        b = M.shiryaev_roberts_procedure(m, sched, return_alarm=True)[3]
        start = min([t for t in (a, b) if t is not None], default=T)
        if start < T - 1:
            W = P.online_lik_ratio_estimates_window_ahead(
                ref_x, stream_x[:1], stream_x, adapt_start=n + start,
                classifier="LR", len_w_ahead=1)
        for j in range(k):
            s = np.concatenate([ref[:, j], stream[:, j]])
            p = P.calculate_p_values(s)
            out["watch_unweighted"][:, j] = wealth(p)
            if start < T - 1:
                p = P.calculate_weighted_p_values_and_quantiles(
                    args, s, W, n, n + start, n + start, "fixed_cal_dyn")[0]
            out["watch"][:, j] = wealth(p)
    np.random.set_state(state)
    out["x_alarm"] = start if start < T else -1
    return out
