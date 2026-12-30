"""Scoring of edge diagnosis and repair, shared by the experiments.

Every attribution method sees the same PITs and the same candidate edges, the
learned parents of the alarming node.  They differ only in the regressor and
in the statistic:

* ``mix``       evidence averaged over the two shapes below;
* ``cut``       evidence with the learned effect of cutting an edge;
* ``linear``    the same evidence with the standardized input instead;
* ``ols``       largest |t| in a joint regression of the normal scores on the
                inputs, i.e. a re-estimated linear effect per input;
* ``quad``      evidence of a group holding only He2 of each input, the
                nonlinear change of one input (no learned mechanism used);
* ``poly``      as ``quad`` with the Hermite columns He1, He2, He3;
* ``pairs``     as ``poly`` with He1, He2 and the products with every other
                candidate;
* ``gam``       partial F test, per input, of its Hermite columns in a joint
                regression on all inputs' Hermite columns.
* ``gain``      evidence of a multiplicative change of one input's distance
                from a reference (its mean or raw zero) by a gain g, with the
                learned mechanism otherwise unchanged; the predicted shift of
                the normal scores is averaged over the gains and references.
"""

from __future__ import annotations

import json
import sys
from collections import Counter

import numpy as np
import torch
from scipy import stats
from scipy.special import gammaln, logsumexp
from scipy.stats import norm

from cairn.diagnosis import (EdgeDiagnosis, average_shapes, edge_effects, repair_quantiles,
                             select_repair)
from cairn.nominal_band import _WIDTHS, _monotone_losses, crc_select

BUFFERS = (50, 100, 200, 400)
ADDED = ("mix", "mix_covered", "mix_size", "quad", "poly", "pairs", "gam", "gain")
METHODS = ("mix", "cut", "linear", "ols", "quad", "poly", "pairs", "gam", "gain")
GAINS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.25, 1.5, 2.0, 3.0)
_Z90 = float(norm.ppf(0.9))
_SCORE_CLIP = float(norm.ppf(1.0 - 1e-4))  # largest normal score the PITs can give
_TAU = torch.tensor([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])


def regressors(model, x, node):
    idx, C, q, sd = edge_effects(model, x, node)
    X = model._std_x(torch.as_tensor(x)).numpy()[:, idx]
    return list(idx), np.asarray(C), X, np.asarray(q), np.asarray(sd)


def hermite(x):
    """(N, 3) columns x, He2(x), He3(x) of the input clipped to [-4, 4],
    normalised to unit variance under N(0, 1)."""
    x = np.clip(np.asarray(x, dtype=float).reshape(-1), -4.0, 4.0)
    return np.c_[x, (x ** 2 - 1) / np.sqrt(2), (x ** 3 - 3 * x) / np.sqrt(6)]


def group_log_evidence(y, B, a0=2.0, b0=2.0):
    """log marginal likelihood relative to N(0, 1) of y = b + B w + s e, with
    s^2 ~ InvGamma(a0, b0) and (b, w) | s^2 ~ N(0, s^2 diag(1, 1/K, ..., 1/K)),
    K = B.shape[1].  Same closed form as ``EdgeDiagnosis._closed``."""
    y = np.asarray(y, dtype=float).reshape(-1)
    B = np.asarray(B, dtype=float)
    if B.ndim == 1:
        B = B[:, None]
    n, K = B.shape
    X = np.c_[np.ones(n), B]
    P0 = np.diag(np.r_[1.0, np.full(K, float(K))])
    Pn = P0 + X.T @ X
    r = X.T @ y
    bn = b0 + 0.5 * (y @ y - r @ np.linalg.solve(Pn, r))
    an = a0 + n / 2.0
    return float(0.5 * (np.linalg.slogdet(P0)[1] - np.linalg.slogdet(Pn)[1])
                 + a0 * np.log(b0) - an * np.log(bn)
                 + gammaln(an) - gammaln(a0) + 0.5 * (y @ y))


def _rss(X, y):
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    return float(np.sum((y - X @ coef) ** 2)), np.linalg.matrix_rank(X)


def partial_f(y, groups):
    """log p-values of the F test for dropping each group from the least
    squares fit of y on an intercept and all groups.  Rank deficiency is
    handled through the rank differences; a group with numerator df 0 or
    residual df < 1 gets log p = 0."""
    y = np.asarray(y, dtype=float).reshape(-1)
    G = [np.asarray(g, dtype=float).reshape(y.size, -1) for g in groups]
    cols = [np.ones((y.size, 1))] + G
    full = np.concatenate(cols, axis=1)
    rss_f, rk_f = _rss(full, y)
    df2 = y.size - rk_f
    out = np.zeros(len(G))
    for g in range(len(G)):
        keep = [c for c in range(len(cols)) if c != g + 1]
        rss_r, rk_r = _rss(np.concatenate([cols[c] for c in keep], axis=1), y)
        df1 = rk_f - rk_r
        if df1 < 1 or df2 < 1:
            continue
        F = max(rss_r - rss_f, 0.0) / df1 / max(rss_f / df2, 1e-300)
        out[g] = stats.f.logsf(F, df1, df2)
    return out


@torch.no_grad()
def gain_shifts(model, x, node, idx, gains=GAINS):
    """(N, J, H) predicted shifts of the normal score of ``node`` if input
    idx[j] is replaced by c + g (x - c), for every gain g and both references
    c (H = 2 len(gains): the training mean, then raw zero).  The shift is
    z90 (m_new - m) / sd clipped to the range of the normal scores, as in
    ``edge_effects``; only the node's own network is evaluated."""
    x = torch.as_tensor(x, dtype=torch.float32)
    xs = model._std_x(x)
    A, M = model._eval_masks()
    mask_in = model._mask_in(A, M)
    q = model._mlp(xs, mask_in)[:, node]
    m0 = q[:, 3]
    sd = (q[:, 5] - q[:, 1]).abs() / 2.0 + 1e-3
    out = np.zeros((x.shape[0], len(idx), 2 * len(gains)))
    for col, j in enumerate(idx):
        mu, s = float(model.mu_x[j]), float(model.sd_x[j])
        h = 0
        for g in gains:
            # about the mean: g xs; about raw zero: g xs + (g - 1) mu / s
            for xn in (g * xs[:, j], g * xs[:, j] + (g - 1.0) * mu / s):
                xm = xs.clone()
                xm[:, j] = xn
                m_new = model._mlp(xm, mask_in)[:, node, 3]
                shift = _Z90 * (m_new - m0) / sd
                out[:, col, h] = shift.clamp(-_SCORE_CLIP, _SCORE_CLIP).numpy()
                h += 1
    return out


def gain_log_evidence(y, D, a0=2.0, b0=2.0):
    """(J,) log evidence relative to N(0, 1) of the normal scores y under the
    gain hypotheses D (N, J, H), averaged over H.  For each hypothesis the
    model is y - D = b + s e with s^2 ~ InvGamma(a0, b0) and b | s^2 ~
    N(0, s^2); the closed form uses only sum(y - D) and sum((y - D)^2).  The
    constant 0.5 sum(y^2) uses the original y, so the values are comparable
    with the other evidences."""
    y = np.asarray(y, dtype=float).reshape(-1)
    D = np.asarray(D, dtype=float)
    if D.ndim != 3 or D.shape[0] != y.size:
        raise ValueError("D must have shape (len(y), J, H)")
    n = float(y.size)
    R = y[:, None, None] - D
    S1, S2 = R.sum(axis=0), (R * R).sum(axis=0)  # (J, H)
    bn = b0 + 0.5 * (S2 - S1 ** 2 / (n + 1.0))
    an = a0 + n / 2.0
    le = (-0.5 * np.log(n + 1.0) + a0 * np.log(b0) - an * np.log(bn)
          + gammaln(an) - gammaln(a0) + 0.5 * float(y @ y))
    return logsumexp(le, axis=1) - np.log(D.shape[2])


def attribute(model, x, u, node, true_input, buffers=BUFFERS):
    """x (T, D) raw inputs, u (T,) recalibrated PITs since the alarm (or the
    start of the buffer).  Rows ``{n, J, <method>: hit, <method>_covered,
    <method>_size}``; the true input counts as missed when pruned."""
    if not len(edge_effects(model, x[:2], node)[0]):
        return []  # a mechanism without inputs has no edge to blame
    idx, C, X, _, _ = regressors(model, x, node)
    y = norm.ppf(np.clip(u, 1e-4, 1 - 1e-4))
    G = gain_shifts(model, x[:min(max(buffers), len(u))], node, idx)
    rows = []
    for n in buffers:
        n = min(n, len(u))
        if n < 10:
            continue
        r = {"n": n, "J": len(idx), "present": true_input in idx}
        shapes = []
        for k, F in (("cut", C), ("linear", X)):
            dg = EdgeDiagnosis(len(idx))
            shapes.append(dg)
            dg.update(u[:n], F[:n])
            cs = [idx[j] for j in dg.confidence_set(0.05)]
            r[k] = bool(idx[int(dg.best)] == true_input)
            r[k + "_covered"] = bool(true_input in cs)
            r[k + "_size"] = len(cs)
        le, cs = average_shapes(shapes)
        r["mix"] = bool(idx[int(np.argmax(le))] == true_input)
        r["mix_covered"] = bool(true_input in [idx[j] for j in cs])
        r["mix_size"] = len(cs)
        Z = np.c_[np.ones(n), X[:n]]
        V = np.linalg.pinv(Z.T @ Z)
        b = V @ Z.T @ y[:n]
        t = np.abs(b[1:]) / np.sqrt(np.maximum(np.diag(V)[1:], 1e-12))
        r["ols"] = bool(idx[int(np.argmax(t))] == true_input)
        # Nonlinear changes of each input, without the learned mechanism.
        Xc = np.clip(X[:n], -4.0, 4.0)
        H = [hermite(X[:n, j]) for j in range(len(idx))]
        ev = {"quad": [group_log_evidence(y[:n], h[:, 1]) for h in H],
              "poly": [group_log_evidence(y[:n], h) for h in H],
              "pairs": [group_log_evidence(
                  y[:n], np.c_[h[:, 0], h[:, 1],
                               Xc[:, j:j + 1] * np.delete(Xc, j, axis=1)])
                  for j, h in enumerate(H)]}
        for k in ("quad", "poly", "pairs"):
            r[k] = bool(idx[int(np.argmax(ev[k]))] == true_input)
        lp = partial_f(y[:n], H)
        r["gam"] = bool(idx[int(np.argmin(lp))] == true_input)
        r["gain"] = bool(idx[int(np.argmax(gain_log_evidence(y[:n], G[:n])))] == true_input)
        rows.append(r)
    return rows


def merge_attribution(path, res, new_keys=ADDED):
    """Attribution-only rerun: the stored file must agree with ``res`` on
    every key it holds (rows, and top-level precision and recall).  If so the
    ``new_keys`` of each row are written into the stored rows; otherwise the
    differences are printed and the process exits with status 1."""
    with open(path) as fh:
        old = json.load(fh)
    A, B = old["attribution"], res["attribution"]
    if len(A) != len(B):
        sys.exit(f"{path}: {len(A)} stored rows, {len(B)} recomputed; not written")
    top = [k for k in ("precision", "recall") if old[k] != res[k]]
    keys, bad = Counter(), 0
    for a, b in zip(A, B):
        d = [k for k in a if a[k] != b.get(k, object())]
        bad += bool(d)
        keys.update(d)
    if bad or top:
        sys.exit(f"{bad} of {len(A)} attribution rows differ, keys {dict(keys)}; "
                 f"top level differs: {top}; not written")
    for a, b in zip(A, B):
        a.update({k: b[k] for k in new_keys})
    with open(path, "w") as fh:
        json.dump(old, fh)
    print(f"checked {len(A)} rows, all stored keys identical; wrote {list(new_keys)} to {path}")


def pinball(q, y):
    e = torch.as_tensor(y, dtype=torch.float32)[:, None] \
        - torch.as_tensor(np.asarray(q), dtype=torch.float32)
    return float(torch.maximum(_TAU * e, (_TAU - 1) * e).mean())


def repair_curve(model, fit, ev, u, node, seed=0,
                 buffers=(50, 100, 200, 400, 1000)):
    """Held-out pinball loss of the node after repair on the first n samples
    of ``fit``; u: recalibrated PITs of the node on ``fit``."""
    idx, C, X, _, _ = regressors(model, fit["x"], node)
    _, Ce, qe, se = edge_effects(model, ev["x"], node)
    # The kept edges are decided on the buffer, never on the test episodes.
    ide = list(edge_effects(model, ev["x"], node)[0])
    Ce = np.stack([Ce[:, ide.index(j)] if j in ide else np.zeros(len(se))
                   for j in idx], 1)
    Xe = model._std_x(ev["x"]).numpy()[:, idx]
    ye = model._std_y(ev["x"], ev["y"])[:, node]
    out = {"stale": pinball(qe, ye), "n": []}
    forms = {"cut": (C, Ce), "linear": (X, Xe),
             "noedge": (np.zeros((len(C), 1)), np.zeros((len(Ce), 1)))}
    for k in (*forms, "refit", "select", "chose_refit"):
        out[k] = []
    for n in buffers:
        n = min(n, len(u))
        out["n"].append(n)
        for k, (F, Fe) in forms.items():
            dg = EdgeDiagnosis(F.shape[1])
            dg.update(u[:n], F[:n])
            out[k].append(pinball(repair_quantiles(dg, qe, se, Fe), ye))
        sub = {k: v[:n] if hasattr(v, "__len__") and len(v) == len(u) else v
               for k, v in fit.items()}
        old = [p.detach().clone() for p in model._mech_params()]
        model.fit_mechanisms(sub, steps=400, lr=1e-3, reinit=False,
                             nodes=[node], seed=seed)
        out["refit"].append(pinball(edge_effects(model, ev["x"], node)[2], ye))
        _restore(model, old)
        ch = select_repair(model, sub, node, u[:n], seed=seed)["choice"]
        _restore(model, old)
        out["chose_refit"].append(ch == "refit")
        out["select"].append(out["refit" if ch == "refit" else "cut"][-1])
    return out


@torch.no_grad()
def _restore(model, old):
    for p, o in zip(model._mech_params(), old):
        p.copy_(o)


def episode_scale(paths, alpha=0.05):
    """Threshold multiple under which a further exchangeable nominal episode
    alarms (any gate) with probability at most alpha: conformal order
    statistic of the episode maxima.  Also returns whether m is large enough
    for that statement."""
    m = np.sort([float(np.max(p)) for p in paths])
    k = int(np.ceil((1 - alpha) * (len(m) + 1)))
    ok = k <= len(m)
    return max(1.0, float(np.nextafter(m[min(k, len(m)) - 1], np.inf))), ok


GATE_Z = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0)


def gate_thresholds(fit, cal, alpha=0.05, floor=0.1):
    """One threshold multiple per gate, chosen as the nominal bands are: the
    mean and the spread of the episode maxima from ``fit``, one width z for all
    gates from ``cal`` by conformal risk control.  Returns (multiples (d,), z,
    certified)."""
    m = np.array([np.max(p, 0) for p in fit])
    mu, sd = m.mean(0), m.std(0, ddof=1)
    c = [np.maximum(mu + z * sd, floor) for z in GATE_Z]
    raw = np.array([[bool((np.max(p, 0) >= ci).any()) for p in cal]
                    for ci in c], float)
    k, ok = crc_select(_monotone_losses(raw).sum(1), len(cal), alpha)
    return c[k], GATE_Z[k], ok


def fit_margins(path, stats, cal, widths, alpha=0.05):
    """Per-score margins |mean| + z spread for a test ``path(u, margin)``; z by
    conformal risk control on the episodes ``cal``."""
    mu, sd = stats
    raw = np.array([[bool((path(u, mu + z * sd) >= 1).any()) for u in cal]
                    for z in widths], float)
    k, ok = crc_select(_monotone_losses(raw).sum(1), len(cal), alpha)
    return mu + widths[k] * sd, widths[k], ok
