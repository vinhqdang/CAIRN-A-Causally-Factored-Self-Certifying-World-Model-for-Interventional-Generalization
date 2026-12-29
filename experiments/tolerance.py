"""Exact payoff tolerance and age mixture against the conditional conformal
test martingale of Shaer et al., run with the authors' code.

    python experiments/tolerance.py --case 0     (one case; 8 cases)

Each replicate has its own reference set of n draws from N(0, 1).  The
stream follows the same law until step nu and N(shift, sd^2) afterwards.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cairn.egate_mixture import run_gate
from cairn.tolerance import payoff_tolerance
from experiments.author_code import conditional_ctm

N, R, POST, DELTA, BETA = 1000, 400, 3000, 0.05, 0.05
CASES = [(0, 0, 1), (0.2, 0, 1), (0.3, 0, 1), (0.5, 0, 1), (0.2, 2000, 1),
         (0.3, 2000, 1), (0.5, 2000, 1), (0, 2000, 1.5)]


def run(case):
    shift, nu, sd = CASES[case]
    r = np.random.default_rng(100 + case)
    ref = r.standard_normal((N, R))
    x = r.standard_normal((nu + POST, R))
    x[nu:] = shift + sd * x[nu:]
    s = np.sort(ref, 0)
    k = np.stack([np.searchsorted(s[:, j], x[:, j]) for j in range(R)], 1)
    u = (k + r.random(x.shape)) / (N + 1)
    dkw = 3 * (np.sqrt(np.log(2 / BETA) / (2 * N)) + 1 / (N + 1))
    eps = payoff_tolerance(N, BETA)
    lw = {"shaer": conditional_ctm(ref, x, ci_delta=BETA)}
    for name, kind, e in (("dkw_mixture", "mixture", dkw),
                          ("exact_single", "single", eps),
                          ("exact_mixture", "mixture", eps)):
        lw[name] = run_gate(u, kind, delta=DELTA, eps=e, grid=50)["log_wealth"]
    out = {"shift": shift, "nu": nu, "sd": sd, "n": N, "reps": R,
           "eps_dkw": dkw, "eps_exact": eps, "methods": {}}
    for name, w in lw.items():
        hit = w >= np.log(1 / DELTA)
        t = np.where(hit.any(0), hit.argmax(0), np.inf)
        ok = t >= nu
        d = np.where(ok, t - nu, np.inf)          # early alarms count as misses
        med = float(np.median(d))
        out["methods"][name] = {
            "false": (float(np.mean(t < nu)) if nu else
                      None if shift else float(np.mean(np.isfinite(t)))),
            "power": float(np.mean(np.isfinite(d))),
            "delay": med if np.isfinite(med) else None}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", type=int, required=True)
    a = ap.parse_args()
    o = run(a.case)
    p = os.path.join(os.path.dirname(__file__), "..", "results",
                     f"tolerance_case{a.case}.json")
    with open(p, "w") as f:
        json.dump(o, f)
    print(o["shift"], o["nu"], o["sd"], o["methods"])
