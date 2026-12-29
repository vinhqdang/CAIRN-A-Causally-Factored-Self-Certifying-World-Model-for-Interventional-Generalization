"""Offline root-cause analysis on the wind-tunnel and HalfCheetah streams.

StableRCA (from its paper) and tsDCI (authors' code) are given the true
change time and the whole post-change window, which no online detector has,
and return a ranking of the variables.  They do not use a fitted CAIRN model.

    python experiments/offline_rca.py --data wind_multi --seed 0
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cairn.stable_rca import stable_rca_ts
from experiments.author_code import ts_dci


def increments(e, diff):
    """Drifting variables enter as increments, as in the other models."""
    z = np.asarray(e["z"], float)
    y = z[1:].copy()
    y[:, diff] = z[1:, diff] - z[:-1, diff]
    return {"z": y, "a": np.asarray(e["a"], float)[1:],
            "do_mask": np.asarray(e["do_mask"])[1:]}


def streams(data, seed):
    """Yields normal episodes, post-change episode, shifted set, diff."""
    if data == "halfcheetah":
        from experiments import halfcheetah as X

        def ep(k, **kw):
            return X.H.rollout(1000, seed=100_000 * (seed + 1) + k, **kw)

        normal = [ep(200 + k) for k in range(5)]
        # Positions integrate the velocities within the same step.  The model
        # is told that order; these methods get the velocities alone, which
        # is easier for them than all 17 variables.
        vel = np.setdiff1d(np.arange(len(X.H.STATE)), X.DIFF)

        def keep(e):
            return {"z": e["z"][:, vel], "a": e["a"],
                    "do_mask": e["do_mask"][:, vel]}

        for f in range(6):
            for r in range(2):
                e = ep(500 + 10 * f + r, fault=f, gain=0.3, start=X.PRE)
                post = {q: v[X.PRE:] for q, v in e.items()
                        if q in ("z", "a", "do_mask")}
                yield [keep(n) for n in normal], keep(post), \
                    [int(np.flatnonzero(vel == X.H.VEL[f])[0])], []
        return
    from experiments import wind_tunnel as X
    test = X.W.load({"wind_single": "multi", "wind_multi": "single"}[data])
    normal = [X.cut(test[0], 4400, 7400)]
    for e in test[1:]:
        if e["targets"]:
            yield normal, X.cut(e, 0, X.POST), sorted(e["shifted"]), X.DIFF


def run(data, seed):
    rows = []
    for normal, post, shifted, diff in streams(data, seed):
        diff = np.asarray(diff, int)
        nor = [increments(e, diff) for e in normal]
        ano = increments(post, diff)
        r = {"shifted": [int(i) for i in shifted]}
        dci = ts_dci(nor, ano)
        for k, v in (("stable_rca", stable_rca_ts(nor, ano, alpha=0.001,
                                                  seed=seed)),
                     ("ts_dci", dci["score"])):
            r[k] = {"top1": bool(np.isfinite(v).any()
                                 and int(np.argmax(v)) in shifted),
                    "score": [float(x) if np.isfinite(x) else None
                              for x in v]}
        r["ts_dci"]["n_roots"] = len(dci["roots"])
        rows.append(r)
    return {"data": data, "seed": seed, "streams": rows}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=("wind_multi", "wind_single",
                                       "halfcheetah"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    o = run(a.data, a.seed)
    p = os.path.join(os.path.dirname(__file__), "..", "results",
                     f"rca_{a.data}_seed{a.seed}.json")
    with open(p, "w") as f:
        json.dump(o, f)
    print(a.data, a.seed, {k: round(float(np.mean(
        [r[k]["top1"] for r in o["streams"]])), 3)
        for k in ("stable_rca", "ts_dci")}, "mean tsDCI set size",
        np.mean([r["ts_dci"]["n_roots"] for r in o["streams"]]))
