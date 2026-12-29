"""Recent monitoring baselines on the same model and data.

Conditional CTM and WATCH (both the authors' code) replace only the gate: they
see the PITs of the same fitted mechanisms and the same held-out nominal set.
WATCH also gets the mechanism inputs as covariates.  Each is run on the signed
PIT and on its distance from 1/2 (location and scale), and the two wealths are
averaged, which mirrors the two payoffs of the e-gate.  The DKW level of
conditional CTM is 0.05 per score.
"""

from __future__ import annotations

import numpy as np

from experiments.author_code import conditional_ctm, watch


def _scores(ref_u, u):
    return (np.concatenate([v, np.abs(v - 0.5)], 1) for v in (ref_u, u))


def ctm_margin_path(ref_u, u, margin, delta=0.05):
    """Conditional CTM with a wider margin than its DKW band, one value for
    all scores or one per score (2 d)."""
    R, S = _scores(ref_u, u)
    lw = conditional_ctm(R, S, ci_delta=0.05, margin=margin)
    d = np.shape(u)[1]
    return (np.logaddexp(lw[:, :d], lw[:, d:]) - np.log(2)) / np.log(1 / delta)


def nominal_margins(ref_u, episodes):
    """Mean and spread over episodes of the average centred score, the
    quantity that the margin of conditional CTM has to cover."""
    m = []
    for u in episodes:
        R, S = _scores(ref_u, u)
        m.append([np.mean(np.searchsorted(np.sort(R[:, j]), S[:, j], "right"))
                  / len(R) - 0.5 for j in range(R.shape[1])])
    m = np.array(m)
    return np.abs(m.mean(0)), m.std(0, ddof=1)


def gate_paths(ref_u, u, train_x, ref_x, x, delta=0.05, seed=0, drop=()):
    """ref_u (n, d), u (T, d): raw PITs; train_x, ref_x, x: inputs of the
    mechanisms, without the columns in ``drop``. Returns wealth / threshold
    paths."""
    keep = np.setdiff1d(np.arange(ref_x.shape[1]), drop)
    mu, sd = train_x[:, keep].mean(0), train_x[:, keep].std(0) + 1e-6
    tx, rx, sx = ((v[:, keep] - mu) / sd for v in (train_x, ref_x, x))
    d = u.shape[1]
    R, S = _scores(ref_u, u)
    lw = watch(R, S, tx, rx, sx, seed=seed)
    lw["cctm"] = conditional_ctm(R, S, ci_delta=0.05)
    return {k: (np.logaddexp(lw[k][:, :d], lw[k][:, d:]) - np.log(2))
            / np.log(1 / delta) for k in ("cctm", "watch",
                                          "watch_unweighted")}
