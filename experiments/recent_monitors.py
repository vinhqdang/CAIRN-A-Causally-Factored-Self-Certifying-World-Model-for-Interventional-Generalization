"""Recent monitoring and root-cause baselines on the same model and data.

Conditional CTM (the authors' code) and WATCH replace only the gate: they see
the PITs of the same fitted mechanisms and the same held-out nominal set.
WATCH also gets the mechanism inputs as covariates for its likelihood-ratio
weights.  Each is run on the signed PIT and on its distance from 1/2 (location
and scale), and the two wealths are averaged, which mirrors the two payoffs of
the e-gate.  The DKW level of conditional CTM is 0.05 per score.

StableRCA and tsDCI are offline.  They are given the true change time and the
whole post-change window, which no online detector has, and return a ranking.
"""

from __future__ import annotations

import numpy as np

from cairn.monitor_recent import ts_dci, watch
from cairn.stable_rca import stable_rca_ts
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


def _increments(e, diff):
    """Drifting variables enter as increments, as in the other models."""
    z = np.asarray(e["z"], float)
    y = z[1:].copy()
    y[:, diff] = z[1:, diff] - z[:-1, diff]
    return {"z": y, "a": np.asarray(e["a"], float)[1:],
            "do_mask": np.asarray(e["do_mask"])[1:]}


def rca_scores(normal, anomalous, diff, L=1, seed=0):
    diff = np.asarray(diff, int)
    nor = [_increments(e, diff) for e in normal]
    ano = _increments(anomalous, diff)
    return {"stable_rca": stable_rca_ts(nor, ano, L=L, alpha=0.001,
                                        seed=seed),
            "ts_dci": ts_dci(nor, ano, L=L)["score"]}


def top1(scores, shifted):
    return {k: bool(np.isfinite(v).any() and int(np.argmax(v)) in shifted)
            for k, v in scores.items()}
