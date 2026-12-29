"""Recent monitoring baselines on the same model and data.

Conditional CTM (the authors' code) and WATCH replace only the gate: they see
the PITs of the same fitted mechanisms and the same held-out nominal set.
WATCH also gets the mechanism inputs as covariates for its likelihood-ratio
weights.  Each is run on the signed PIT and on its distance from 1/2 (location
and scale), and the two wealths are averaged, which mirrors the two payoffs of
the e-gate.  The DKW level of conditional CTM is 0.05 per score.
"""

from __future__ import annotations

import numpy as np

from cairn.monitor_recent import watch
from experiments.author_code import conditional_ctm


def gate_paths(ref_u, u, ref_x, x, delta=0.05, seed=0, drop=()):
    """ref_u (n, d), u (T, d): raw PITs; ref_x, x: inputs of the mechanisms,
    without the columns in ``drop``. Returns wealth / threshold paths."""
    keep = np.setdiff1d(np.arange(ref_x.shape[1]), drop)
    mu, sd = ref_x[:, keep].mean(0), ref_x[:, keep].std(0) + 1e-6
    rx, sx = (ref_x[:, keep] - mu) / sd, (x[:, keep] - mu) / sd
    out = {}
    for name, fn in (
            ("cctm", lambda r, s: conditional_ctm(r, s, ci_delta=0.05)),
            ("watch", lambda r, s: watch(r, s, delta=delta, seed=seed,
                                         ref_x=rx, stream_x=sx)
             ["log_wealth"]),
            # Without covariates it is an online conformal test martingale.
            ("watch_unweighted", lambda r, s: watch(
                r, s, delta=delta, seed=seed)["log_wealth"])):
        lw = [fn(f(ref_u), f(u))
              for f in (lambda v: v, lambda v: np.abs(v - 0.5))]
        out[name] = (np.logaddexp(*lw) - np.log(2)) / np.log(1 / delta)
    return out
