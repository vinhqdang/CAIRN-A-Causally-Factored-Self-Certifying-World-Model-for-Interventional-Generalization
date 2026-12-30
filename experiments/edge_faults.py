"""Which edge broke?  Attribution and repair when one edge of a nonlinear
mechanism loses 70% of its strength.

    python experiments/edge_faults.py --kind even --seed 0

kinds: monotone (tanh effects), even (1 - cos, no linear trace),
interaction (a product of two parents).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cairn.monitor import Monitor
from cairn.temporal import TemporalCairn, make_windows
from experiments.diagnosis_eval import (ADDED, GRADIENT, REPAIR_ADDED, REPAIR_GRADIENT,
                                        attribute, merge_attribution, repair_curve)

D, M, NPAR, KEEP = 6, 2, 3, 0.3


class System:
    def __init__(self, kind, rng):
        self.kind = kind
        self.par = [rng.choice([j for j in range(D + M) if j != i], NPAR,
                               replace=False) for i in range(D)]
        self.W = rng.uniform(.5, .9, (D, NPAR)) * rng.choice([-1, 1],
                                                             (D, NPAR))

    def drive(self, i, x):
        W = self.W[i]
        if self.kind == "monotone":
            return .6 * np.tanh(W * x).sum()
        if self.kind == "even":
            return .6 * (W * (1 - np.cos(1.5 * x))).sum()
        return .6 * (np.tanh(W[2] * x[2]) + W[0] * np.tanh(1.5 * x[0] * x[1]))

    def rollout(self, T, rng, fault=None):
        """fault = (node, position of the weakened parent)."""
        z = np.zeros((T + 1, D))
        z[0] = rng.normal(0, .5, D)
        a, ac = np.zeros((T, M)), rng.normal(0, 1, M)
        for t in range(T):
            ac = .6 * ac + .8 * rng.normal(0, 1, M)
            a[t], v = ac, np.r_[z[t], ac]
            for i in range(D):
                x = v[self.par[i]].copy()
                if fault and i == fault[0]:
                    x[fault[1]] *= KEEP
                z[t + 1, i] = .4 * z[t, i] + self.drive(i, x) \
                    + .25 * rng.normal()
        return {"z": z, "a": a, "do_mask": np.zeros((T, D)), "regime": 0}


def run(kind, seed, steps, attribution_only=False):
    rng = np.random.default_rng([seed, 77])
    S = System(kind, rng)
    ep = lambda T, f=None: make_windows([S.rollout(T, rng, f)], 1)
    tr = make_windows([S.rollout(500, rng) for _ in range(20)], 1)
    va = ep(2000)
    torch.manual_seed(seed)
    m = TemporalCairn(D, M, L=1, hidden=64)
    m.fit_structure(tr, steps=steps, gamma=2e-4, seed=seed)
    m.set_structure(*m.hard_structure())
    A, Mk = m.prune(va, seed=seed)
    m.fit_mechanisms(tr, steps=steps, seed=seed)
    At, Mt = np.zeros_like(A), np.zeros_like(Mk)
    for i in range(D):
        At[1, i, i] = 1
        for j in S.par[i]:
            if j < D:
                At[1, j, i] = 1
            else:
                Mt[0, j - D, i] = 1
    P = np.r_[A[1].ravel(), Mk[0].ravel()] > 0
    G = np.r_[At[1].ravel(), Mt[0].ravel()] > 0
    out = {"kind": kind, "seed": seed, "precision": float(G[P].mean()),
           "recall": float(P[G].mean()), "attribution": [], "repair": []}
    mon = Monitor(m, ep(2000), seed)
    for i in range(D):
        for p in range(NPAR):
            j = S.par[i][p]
            w = ep(1000, (i, p))
            u = mon.pits(w)[:, i]
            tgt = int(D + j if j < D else 2 * D + j - D)
            for r in attribute(m, w["x"], u, i, tgt, gradient=True):
                out["attribution"].append({"node": i, "edge": p, **r})
            ev = ep(2000, (i, p))  # drawn in both modes, keeps the stream
            out["repair"].append(repair_curve(m, w, ev, u, i, seed,
                                              refit=not attribution_only, gradient=True))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="even",
                    choices=["monotone", "even", "interaction"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--attribution-only", action="store_true",
                    help="skip repair; add the new attribution keys to the "
                         "stored results after checking the old ones agree")
    a = ap.parse_args()
    torch.set_num_threads(1)
    res = run(a.kind, a.seed, a.steps, a.attribution_only)
    p = os.path.join(os.path.dirname(__file__), "..", "results",
                     f"edgefault_{a.kind}_seed{a.seed}.json")
    if a.attribution_only:
        merge_attribution(p, res, ADDED + GRADIENT, REPAIR_ADDED + REPAIR_GRADIENT)
    else:
        with open(p, "w") as f:
            json.dump(res, f)
    print(a.kind, a.seed, "graph P/R", round(res["precision"], 2),
          round(res["recall"], 2))
    for n in (50, 100, 200, 400):
        R = [r for r in res["attribution"] if r["n"] == n]
        print(n, {k: round(float(np.mean([r[k] for r in R])), 2) for k in
                  ("cut", "linear", "ols", *ADDED, "cut_covered", "cut_size")})
    if res["repair"]:
        for k in ("cut", "linear", "noedge", "refit", "select", "gain"):
            if k in res["repair"][0]:
                print(k, np.mean([r[k] for r in res["repair"]], 0).round(4))
        print("stale", round(np.mean([r["stale"] for r in res["repair"]]), 4))
