"""Edge-level diagnosis of a fitted :class:`TemporalCairn` node.

For node i with active inputs j, the sensitivity of the predicted median to
input j is

    C_j(x) = (median(x) - median(x with input j masked)) / sd(x),

in standardised units, with sd(x) = |q_{.9} - q_{.1}| / 2 + 1e-3.  The
alternative for edge j is xi = Phi^{-1}(u) = b - kappa C_j + s e, e ~ N(0, 1),
with prior s^2 ~ InvGamma(2, 2) and (b, kappa) | s^2 ~ N(0, s^2 I).  Its
evidence against xi ~ N(0, 1) is available in closed form (normal-inverse-gamma
regression) from the sufficient statistics of each edge, so batch and
one-by-one updates agree.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.special import gammaln, logsumexp
from scipy.stats import norm

from cairn.quantile import TAUS

_CLIP = 8.0
_U_CLIP = 1e-4
_S2_FLOOR = 1e-4
_EFFECT_TOL = 1e-6


def _as_2d(x) -> torch.Tensor:
    x = x.float() if torch.is_tensor(x) else torch.as_tensor(np.asarray(x), dtype=torch.float32)
    if x.ndim == 1:
        x = x.unsqueeze(0)
    return x


@torch.no_grad()
def edge_effects(model, x, node: int):
    """Sensitivities of one node's median to its active inputs.

    Returns (inputs, C, q, sd): ``inputs`` the flat indices of the active
    inputs with |C| > 1e-6 somewhere in x, C (N, J) their clipped effects,
    q (N, 7) the standardised quantiles and sd (N,) the standardised scale.
    """
    x = _as_2d(x)
    xs = model._std_x(x)
    A, M = model._eval_masks()
    mask_in = model._mask_in(A, M)
    q = model._mlp(xs, mask_in)[:, node]
    med = q[:, 3]
    sd = (q[:, 5] - q[:, 1]).abs() / 2.0 + 1e-3
    parents = [j for j in range(mask_in.shape[1]) if mask_in[node, j] > 0.5]
    C = np.empty((x.shape[0], len(parents)))
    for col, j in enumerate(parents):
        mm = mask_in.clone()
        mm[node, j] = 0.0
        C[:, col] = ((med - model._mlp(xs, mm)[:, node, 3]) / sd).numpy()
    C = np.clip(C, -_CLIP, _CLIP)
    keep = np.abs(C).max(axis=0) > _EFFECT_TOL if C.shape[1] else np.zeros(0, bool)
    inputs = [j for j, k in zip(parents, keep) if k]
    return inputs, C[:, keep], q.numpy().astype(float), sd.numpy().astype(float)


def gradient_effects(model, x, node: int, inputs) -> np.ndarray:
    """First-order effect x_j dm/dx_j / sd of each listed input on the median
    of one node, in standardised units and clipped like ``edge_effects``.  It is
    the limit of a small loss of gain about the training mean, and one backward
    pass gives it for all inputs at once.  Returns (N, len(inputs))."""
    x = _as_2d(x)
    with torch.enable_grad():
        xs = model._std_x(x).detach().clone().requires_grad_(True)
        q = model._mlp(xs, model._mask_in(*model._eval_masks()))[:, node]
        g, = torch.autograd.grad(q[:, 3].sum(), xs)
    sd = (q[:, 5] - q[:, 1]).abs().detach() / 2.0 + 1e-3
    G = (g * xs).detach()[:, list(inputs)] / sd[:, None]
    return np.clip(G.numpy().astype(float), -_CLIP, _CLIP)


def input_name(model, index: int):
    """("state", lag, var) or ("action", lag, var) for a flat input index."""
    d, m, L = model.d, model.m, model.L
    j = int(index)
    if not 0 <= j < d * (L + 1) + m * L:
        raise IndexError("input index out of range")
    if j < d * (L + 1):
        lag, var = divmod(j, d)
        return ("state", lag, var)
    lag, k = divmod(j - d * (L + 1), m)
    return ("action", lag + 1, k)


def to_original(model, q_std, x, node: int) -> np.ndarray:
    """Standardised quantiles of ``node`` (N, 7) in original units."""
    x = _as_2d(x)
    z1 = x[:, model.d:2 * model.d][:, node].numpy().astype(float)
    return (np.asarray(q_std, float) * float(model.sd_y[node]) + float(model.mu_y[node])
            + float(model.diff[node]) * z1[:, None])


class EdgeDiagnosis:
    """Closed-form edge evidence for J candidate edges of one node.

    ``update(u, C)`` accumulates the sufficient statistics of every batch;
    ``C`` holds the sensitivities of the candidates (see :func:`edge_effects`).
    """

    def __init__(self, n_edges: int, a0: float = 2.0, b0: float = 2.0,
                 vb: float = 1.0, vk: float = 1.0):
        if int(n_edges) < 1:
            raise ValueError("n_edges must be >= 1")
        if a0 <= 1.0 or b0 <= 0.0 or vb <= 0.0 or vk <= 0.0:
            raise ValueError("prior parameters out of range (a0 > 1 required)")
        self.J = int(n_edges)
        self.a0, self.b0 = float(a0), float(b0)
        self.P0 = np.diag([1.0 / vb, 1.0 / vk])
        self.n = 0
        self.S1 = 0.0
        self.S2 = 0.0
        self.SC = np.zeros(self.J)
        self.SCC = np.zeros(self.J)
        self.SCX = np.zeros(self.J)

    def update(self, u, C):
        """Accumulate PIT values u (N,) and candidate sensitivities C (N, J)."""
        u = np.asarray(u, dtype=float).reshape(-1)
        C = np.asarray(C, dtype=float)
        if C.ndim == 1 and self.J == 1:
            C = C[:, None]
        if C.shape != (u.size, self.J):
            raise ValueError("C must have shape (len(u), n_edges)")
        if not np.all(np.isfinite(u)):
            raise ValueError("PIT values must be finite")
        if not np.all(np.isfinite(C)):
            raise ValueError("edge effects must be finite")
        xi = norm.ppf(np.clip(u, _U_CLIP, 1.0 - _U_CLIP))
        C = np.clip(C, -_CLIP, _CLIP)
        self.n += u.size
        self.S1 += float(xi.sum())
        self.S2 += float(xi @ xi)
        self.SC += C.sum(axis=0)
        self.SCC += (C * C).sum(axis=0)
        self.SCX += xi @ C
        return self

    def _closed(self):
        """Per edge: log evidence, log max likelihood, posterior mean (b, kappa), scale."""
        n, J = float(self.n), self.J
        logdet0 = np.linalg.slogdet(self.P0)[1]
        le, lm = np.zeros(J), np.zeros(J)
        mean, scale = np.zeros((J, 2)), np.zeros(J)
        an = self.a0 + n / 2.0
        for j in range(J):
            # X = [1, -C_j]: X'X and X'y from the sufficient statistics.
            G = np.array([[n, -self.SC[j]], [-self.SC[j], self.SCC[j]]])
            r = np.array([self.S1, -self.SCX[j]])
            Pn = self.P0 + G
            m = np.linalg.solve(Pn, r)
            bn = self.b0 + 0.5 * (self.S2 - r @ m)
            le[j] = (0.5 * (logdet0 - np.linalg.slogdet(Pn)[1])
                     + self.a0 * np.log(self.b0) - an * np.log(bn)
                     + gammaln(an) - gammaln(self.a0) + 0.5 * self.S2)
            th = np.linalg.pinv(G) @ r
            rss = max(self.S2 - th @ r, 0.0)
            s2 = max(rss / n, _S2_FLOOR) if n > 0 else _S2_FLOOR
            lm[j] = -0.5 * n * np.log(s2) - rss / (2.0 * s2) + 0.5 * self.S2
            mean[j] = m
            scale[j] = np.sqrt(bn / (an - 1.0))
        return le, lm, mean, scale

    @property
    def log_evidence(self) -> np.ndarray:
        """(J,) closed-form marginal likelihood relative to N(0, 1)."""
        return self._closed()[0]

    @property
    def log_max(self) -> np.ndarray:
        """(J,) maximised likelihood (s^2 >= 1e-4) relative to N(0, 1)."""
        return self._closed()[1]

    @property
    def posterior(self):
        """(mean (J, 2) of (b, kappa), scale (J,) = sqrt(b_n / (a_n - 1)))."""
        _, _, mean, scale = self._closed()
        return mean, scale

    @property
    def weights(self) -> np.ndarray:
        """Softmax of the log evidence over the candidates."""
        le = self.log_evidence
        return np.exp(le - logsumexp(le))

    @property
    def best(self) -> int:
        """Index of the candidate with the largest evidence."""
        return int(np.argmax(self.log_evidence))

    def confidence_set(self, delta: float = 0.05) -> list[int]:
        """Candidates with log_max_j >= log(mean_k exp(log_evidence_k)) + log(delta)."""
        if not 0.0 < delta < 1.0:
            raise ValueError("delta must lie in (0, 1)")
        le = self.log_evidence
        thr = logsumexp(le) - np.log(self.J) + np.log(delta)
        lm = self.log_max
        return [j for j in range(self.J) if lm[j] >= thr]


def average_shapes(diags, delta: float = 0.05):
    """Diagnosis when the shape of a change is not known.

    ``diags`` holds one :class:`EdgeDiagnosis` per shape (e.g. the learned
    effect and the input itself) on the same samples and candidates.  Every
    pair (edge, shape) is a hypothesis.  Returns the (J,) log evidence of the
    edges, averaged over the shapes, and the edges kept in the confidence set:
    those with at least one shape whose maximised likelihood reaches ``delta``
    times the mean evidence of all pairs.
    """
    if len({d.J for d in diags}) != 1 or len({d.n for d in diags}) != 1:
        raise ValueError("the shapes must share samples and candidates")
    le = np.array([d.log_evidence for d in diags])
    lm = np.array([d.log_max for d in diags]).max(axis=0)
    thr = logsumexp(le) - np.log(le.size) + np.log(delta)
    return (logsumexp(le, axis=0) - np.log(len(diags)),
            [j for j in range(le.shape[1]) if lm[j] >= thr])


_Z90 = 1.2815515655446004


def repair_quantiles(diag: EdgeDiagnosis, q, sd, C) -> np.ndarray:
    """Repaired standardised quantiles (N, 7):

        sum_j w_j [median + sd / z (b_j - kappa_j C_j) + s_j (q - median)],

    with z the 0.9 quantile of N(0,1), since ``sd`` is half of the 10-90%
    range while b_j and kappa_j are in units of the normal scores, w_j the
    evidence weights and (b_j, kappa_j, s_j) the posterior mean and
    scale of edge j.  Ablations: C = zeros (N, 1) with a one-edge diagnosis
    gives a repair without edges; C = standardised inputs gives linear features.
    """
    q = np.asarray(q, dtype=float)
    sd = np.asarray(sd, dtype=float).reshape(-1)
    C = np.asarray(C, dtype=float)
    if C.ndim == 1:
        C = C[:, None]
    if q.ndim != 2 or q.shape[1] != 7 or sd.size != q.shape[0] or C.shape != (q.shape[0], diag.J):
        raise ValueError("q (N, 7), sd (N,) and C (N, J) do not match")
    if not (np.all(np.isfinite(q)) and np.all(np.isfinite(sd)) and np.all(np.isfinite(C))):
        raise ValueError("inputs must be finite")
    Cc = np.clip(C, -_CLIP, _CLIP)
    mean, scale = diag.posterior
    w = diag.weights
    med = q[:, 3:4]
    shift = sd[:, None] / _Z90 * (mean[:, 0][None, :] - mean[:, 1][None, :] * Cc)  # (N, J)
    return med + (shift @ w)[:, None] + float(w @ scale) * (q - med)


def repair_average(diags, q, sd, Cs) -> np.ndarray:
    """``repair_quantiles`` averaged over shapes: one diagnosis per shape on the
    same samples and the effects ``Cs`` of that shape on the new inputs, weighted
    by the evidence of every pair of an edge and a shape."""
    le = np.array([logsumexp(d.log_evidence) for d in diags])
    w = np.exp(le - logsumexp(le))
    return sum(a * repair_quantiles(d, q, sd, C) for a, d, C in zip(w, diags, Cs))


def _pinball(q, y) -> float:
    e = np.asarray(y, float)[:, None] - np.asarray(q, float)
    t = TAUS.numpy().astype(float)
    return float(np.mean(np.maximum(t * e, (t - 1.0) * e)))


def _rows(windows: dict, a: int, b: int, n: int) -> dict:
    return {k: (v[a:b] if torch.is_tensor(v) and v.shape[0] == n else v)
            for k, v in windows.items()}


def _refit(model, windows: dict, node: int, steps: int, lr: float, seed: int) -> None:
    model.fit_mechanisms(windows, steps=steps, lr=lr, reinit=False, nodes=[node], seed=seed)


def select_repair(model, fit: dict, node: int, u, steps: int = 400, lr: float = 1e-3,
                  holdout: float = 0.25, seed: int = 0) -> dict:
    """Choose between the closed-form repair and a gradient refit of one node.

    ``fit`` holds the buffer windows (x, y, w) and ``u`` the node's PIT values
    on those rows.  Both candidates are fitted on the first (1 - holdout) of
    the buffer and scored by pinball loss on the rest; the winner is then
    applied to the whole buffer.  Model parameters are restored when the
    closed form wins.  Returns the choice, both held-out losses and the
    diagnosis of the current mechanisms on the whole buffer.
    """
    u = np.asarray(u, dtype=float).reshape(-1)
    N = u.size
    if fit["x"].shape[0] != N:
        raise ValueError("u and the buffer must have the same number of rows")
    if not 0.0 < holdout < 1.0:
        raise ValueError("holdout must lie in (0, 1)")
    k = N - int(round(holdout * N))
    if k < 10 or N - k < 10:
        raise ValueError("buffer too short for a held-out split")
    x = fit["x"]
    y = fit["y"][:, node].numpy().astype(float)
    inputs, C, q, sd = edge_effects(model, x, node)
    if not inputs:
        raise ValueError("node has no active edge effects")

    orig = [p.detach().clone() for p in model._mech_params()]

    diag_tr = EdgeDiagnosis(len(inputs)).update(u[:k], C[:k])
    rep_tr = repair_quantiles(diag_tr, q[k:], sd[k:], C[k:])
    loss_cf = _pinball(to_original(model, rep_tr, x[k:], node), y[k:])

    _refit(model, _rows(fit, 0, k, N), node, steps, lr, seed)
    with torch.no_grad():
        q_rf = model.predict(x[k:])[:, node].numpy().astype(float)
    loss_rf = _pinball(q_rf, y[k:])
    with torch.no_grad():
        for p, o in zip(model._mech_params(), orig):
            p.copy_(o)

    diag = EdgeDiagnosis(len(inputs)).update(u, C)
    if loss_rf < loss_cf:
        _refit(model, fit, node, steps, lr, seed)
        choice = "refit"
    else:
        choice = "closed_form"
    return dict(choice=choice, loss_closed_form=loss_cf, loss_refit=loss_rf,
                diagnosis=diag, inputs=inputs)
