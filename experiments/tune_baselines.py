"""Choose the threshold / penalty of every structure learner on seeds that
are not used for reporting.  Writes results/discovery_tuning.json."""

import json
import os
import sys

# One BLAS thread per worker; must be set before numpy is imported.
os.environ["OMP_NUM_THREADS"] = "1"

from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cairn import discovery as disc
from cairn import discovery_recent as recent
from cairn.envs.temporal_dbn import TemporalDBN
from cairn.temporal import structure_metrics
from experiments.causal_discovery import D, M, SET

T = (0.01, 0.02, 0.05, 0.1, 0.2)
TA = (0.002, 0.005, 0.01, 0.02, 0.05)
GRID = {
    "pcmci": [dict(alpha=a) for a in (1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 0.01, 0.05)],
    "varlingam": [dict(thresh=t, thresh_a=u) for t in T for u in TA],
    "dynotears": [dict(lambda_w=l, lambda_a=l, thresh=t, thresh_a=u)
                  for l in (0.001, 0.01, 0.05) for t in T for u in TA],
    "granger_lasso": [dict(thresh=t, thresh_a=u) for t in T for u in TA],
    "neural_granger": [dict(lam=l, ridge=r, steps=1500)
                       for l in (0.001, 0.003, 0.01, 0.03, 0.1)
                       for r in (0.1, 0.3, 1.0)],
}
# Methods that expose edge scores: one fit, then a sweep over thresholds.
SCORED = {
    "sc3d": ([dict()], (0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3)),
    "gs_svar": ([dict(), dict(tau_start=1.0)],
                (0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3)),
    "dot": ([dict(), dict(steps=2000),
             dict(d_model=64, n_layers=4, steps=2000, batch=256, lr=1e-3)], (0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2)),
}
LAGGED_ONLY = ("granger_lasso", "neural_granger", "dot")
SEEDS = (4, 5, 6)


def job(x):
    import torch
    torch.set_num_threads(1)
    setting, name, k, seed = x
    cfg = SET[setting]
    L, con = cfg["L"], cfg["n_contemp"] > 0
    env = TemporalDBN(d=D, m=M, n_lag2=1 if L > 1 else 0, seed=seed, **cfg)
    data = env.dataset(40, 100, p_do=0.1, seed=seed + 1000)
    ks = ["lagged", "action"] + (["contemp"] if con and name not in LAGGED_ONLY
                                 else [])

    def f1(A, Mk):
        g = structure_metrics(A, Mk, env.A_true, env.M_true)
        return float(np.mean([g[q]["f1"] for q in ks]))

    if name in SCORED:
        con = con and name not in LAGGED_ONLY
        S = getattr(recent, name + "_scores")(data, L, con,
                                              **SCORED[name][0][k])
        T_ = SCORED[name][1]
        return x, [f1(*recent._binarize(*S, con, t, u)) for t in T_
                   for u in T_]
    return x, f1(*getattr(disc, name)(data, L, con, **GRID[name][k])[:2])


if __name__ == "__main__":
    names = sys.argv[1].split(",") if len(sys.argv) > 1 else list(GRID) + list(SCORED)
    jobs = [(s, n, k, sd) for s in SET for n in names
            for k in range(len(SCORED[n][0] if n in SCORED else GRID[n]))
            for sd in SEEDS]
    with Pool(3) as p:
        R = p.map(job, jobs, chunksize=1)
    path = os.path.join(os.path.dirname(__file__), "..", "results",
                        "discovery_tuning.json")
    best = json.load(open(path)) if os.path.exists(path) else {}
    for s in SET:
        for n in names:
            cfgs = SCORED[n][0] if n in SCORED else GRID[n]
            sc = np.concatenate([np.atleast_1d(np.mean(
                [v for x, v in R if x[:3] == (s, n, k)], axis=0))
                for k in range(len(cfgs))])
            grid = cfgs if n not in SCORED else [
                dict(c, thresh=t, thresh_a=u) for c in cfgs
                for t in SCORED[n][1] for u in SCORED[n][1]]
            b = int(np.argmax(sc))
            best.setdefault(s, {})[n] = {"params": grid[b], "f1": sc[b]}
            print(s, n, grid[b], round(sc[b], 3),
                  "worst", round(min(sc), 3), flush=True)
    json.dump(best, open(path, "w"), indent=1)
