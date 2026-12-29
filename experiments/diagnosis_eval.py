"""Scoring of edge diagnosis and repair, shared by the experiments.

Every attribution method sees the same PITs and the same candidate edges, the
learned parents of the alarming node.  They differ only in the regressor and
in the statistic:

* ``cut``       evidence with the learned effect of cutting an edge;
* ``linear``    the same evidence with the standardized input instead;
* ``ols``       largest |t| in a joint regression of the normal scores on the
                inputs, i.e. a re-estimated linear effect per input.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.stats import norm

from cairn.diagnosis import (EdgeDiagnosis, edge_effects, repair_quantiles,
                             select_repair)
from cairn.nominal_band import _WIDTHS, _monotone_losses, crc_select

BUFFERS = (50, 100, 200, 400)
METHODS = ("cut", "linear", "ols")
_TAU = torch.tensor([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])


def regressors(model, x, node):
    idx, C, q, sd = edge_effects(model, x, node)
    X = model._std_x(torch.as_tensor(x)).numpy()[:, idx]
    return list(idx), np.asarray(C), X, np.asarray(q), np.asarray(sd)


def attribute(model, x, u, node, true_input, buffers=BUFFERS):
    """x (T, D) raw inputs, u (T,) recalibrated PITs since the alarm (or the
    start of the buffer).  Rows ``{n, J, <method>: hit, <method>_covered,
    <method>_size}``; the true input counts as missed when pruned."""
    if not len(edge_effects(model, x[:2], node)[0]):
        return []  # a mechanism without inputs has no edge to blame
    idx, C, X, _, _ = regressors(model, x, node)
    y = norm.ppf(np.clip(u, 1e-4, 1 - 1e-4))
    rows = []
    for n in buffers:
        n = min(n, len(u))
        if n < 10:
            continue
        r = {"n": n, "J": len(idx), "present": true_input in idx}
        for k, F in (("cut", C), ("linear", X)):
            dg = EdgeDiagnosis(len(idx))
            dg.update(u[:n], F[:n])
            cs = [idx[j] for j in dg.confidence_set(0.05)]
            r[k] = bool(idx[int(dg.best)] == true_input)
            r[k + "_covered"] = bool(true_input in cs)
            r[k + "_size"] = len(cs)
        Z = np.c_[np.ones(n), X[:n]]
        V = np.linalg.pinv(Z.T @ Z)
        b = V @ Z.T @ y[:n]
        t = np.abs(b[1:]) / np.sqrt(np.maximum(np.diag(V)[1:], 1e-12))
        r["ols"] = bool(idx[int(np.argmax(t))] == true_input)
        rows.append(r)
    return rows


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
