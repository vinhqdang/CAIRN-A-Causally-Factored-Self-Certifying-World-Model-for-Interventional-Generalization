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


def gate_paths(ref_u, u, train_x, ref_x, x, delta=0.05, seed=0, drop=()):
    """ref_u (n, d), u (T, d): raw PITs; train_x, ref_x, x: inputs of the
    mechanisms, without the columns in ``drop``. Returns wealth / threshold
    paths."""
    keep = np.setdiff1d(np.arange(ref_x.shape[1]), drop)
    mu, sd = train_x[:, keep].mean(0), train_x[:, keep].std(0) + 1e-6
    tx, rx, sx = ((v[:, keep] - mu) / sd for v in (train_x, ref_x, x))
    d = u.shape[1]
    R, S = (np.concatenate([v, np.abs(v - 0.5)], 1) for v in (ref_u, u))
    lw = watch(R, S, tx, rx, sx, seed=seed)
    lw["cctm"] = conditional_ctm(R, S, ci_delta=0.05)
    return {k: (np.logaddexp(lw[k][:, :d], lw[k][:, d:]) - np.log(2))
            / np.log(1 / delta) for k in ("cctm", "watch",
                                          "watch_unweighted")}
