"""Which motor broke?  Attribution and repair when one gain of a two-motor
housing (two DC motors, one thermal model each) is faulty.

    python experiments/motor_faults.py --graph learned --seed 0

State z = [i1, w1, T1, i2, w2, T2] (current, speed, temperature above
ambient); actions a = [V1, L1, V2, L2] (voltage, measured load torque).
Each of the 12 faults (6 per motor) multiplies one gain of one motor.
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

D, M = 6, 4
BURN = 100
SCALE = np.array([1.5, 0.5, 1.5, 0.5])          # V1, L1, V2, L2
HEALTHY = {"gV": 1.0, "gE": 1.0, "gK": 1.0, "gH": 1.0, "gC": 1.0, "gX": 1.0}

# name, gain multiplied, factor, node (state key), true parent (key)
FAULT_SPECS = (
    ("drive", "gV", 0.3, "I", "V"),
    ("backemf", "gE", 0.3, "I", "W"),
    ("torque", "gK", 0.3, "W", "I"),
    ("heating", "gH", 3.0, "T", "I"),
    ("cooling", "gC", 0.3, "T", "W"),
    ("coupling", "gX", 0.3, "T", "To"),
)


def motor_index(m):
    """Indices in the z/a layout for motor m (0 or 1)."""
    s = 3 * m
    return {"I": s, "W": s + 1, "T": s + 2, "To": 3 * (1 - m) + 2,
            "V": D + 2 * m, "L": D + 2 * m + 1}


def true_parents():
    """Lag-1 state parents and action parents of every state node (self
    edges included)."""
    par = {}
    for m in (0, 1):
        k = motor_index(m)
        par[k["I"]] = [k["I"], k["V"], k["W"]]
        par[k["W"]] = [k["W"], k["I"], k["L"]]
        par[k["T"]] = [k["T"], k["I"], k["W"], k["To"]]
    return par


def fault_list():
    out = []
    for m in (0, 1):
        k = motor_index(m)
        for name, gain, factor, node, parent in FAULT_SPECS:
            out.append({"name": name, "motor": m + 1, "gain": gain,
                        "factor": factor, "node": k[node],
                        "parent": k[parent]})
    return out


def step(z, act, G, rng):
    """One transition z_t -> z_{t+1}; all right-hand sides use z_t."""
    n = rng.normal(size=D)
    new = np.empty(D)
    for m in (0, 1):
        s, o = 3 * m, 3 * (1 - m)
        i, w, T = z[s], z[s + 1], z[s + 2]
        V, L = act[2 * m], act[2 * m + 1]
        g = G[m]
        new[s] = .6 * i + .5 * g["gV"] * V - .25 * g["gE"] * w \
            + .08 * n[s]
        new[s + 1] = .7 * w + .5 * g["gK"] * i - .4 * L + .08 * n[s + 1]
        new[s + 2] = .8 * T + .25 * g["gH"] * i ** 2 \
            - .12 * g["gC"] * min(abs(w), 3) * T \
            + .08 * g["gX"] * z[o + 2] + .05 * n[s + 2]
    return new


def rollout(T, rng, fault=None):
    """BURN healthy steps, then T recorded steps; the fault (a dict from
    fault_list) is present in every recorded transition."""
    G = [dict(HEALTHY), dict(HEALTHY)]
    Gf = [dict(HEALTHY), dict(HEALTHY)]
    if fault:
        Gf[fault["motor"] - 1][fault["gain"]] *= fault["factor"]
    z = np.zeros(D)
    ar = rng.normal(0, 1, M)
    Z, a = np.zeros((T + 1, D)), np.zeros((T, M))
    for t in range(BURN + T):
        act = SCALE * ar
        if t >= BURN:
            Z[t - BURN], a[t - BURN] = z, act
        z = step(z, act, G if t < BURN else Gf, rng)
        ar = .8 * ar + .6 * rng.normal(0, 1, M)
    Z[T] = z
    return {"z": Z, "a": a, "do_mask": np.zeros((T, D)), "regime": 0}


def run(seed, steps, graph, attribution_only=False):
    rng = np.random.default_rng([seed, 78])
    ep = lambda T, f=None: make_windows([rollout(T, rng, f)], 1)
    tr = make_windows([rollout(500, rng) for _ in range(20)], 1)
    va = ep(2000)
    At, Mt = np.zeros((2, D, D), int), np.zeros((1, M, D), int)
    for i, pars in true_parents().items():
        for j in pars:
            if j < D:
                At[1, j, i] = 1
            else:
                Mt[0, j - D, i] = 1
    torch.manual_seed(seed)
    m = TemporalCairn(D, M, L=1, hidden=64)
    if graph == "known":
        A, Mk = At, Mt
        m.set_structure(A, Mk)
    else:
        m.fit_structure(tr, steps=steps, gamma=2e-4, seed=seed)
        m.set_structure(*m.hard_structure())
        A, Mk = m.prune(va, seed=seed)
    m.fit_mechanisms(tr, steps=steps, seed=seed)
    P = np.r_[A[1].ravel(), Mk[0].ravel()] > 0
    G = np.r_[At[1].ravel(), Mt[0].ravel()] > 0
    out = {"kind": "motor", "graph": graph, "seed": seed, "precision": float(G[P].mean()),
           "recall": float(P[G].mean()), "attribution": [], "repair": []}
    mon = Monitor(m, ep(2000), seed)
    for f in fault_list():
        i, j = f["node"], f["parent"]
        assert j in true_parents()[i]
        w = ep(1000, f)
        u = mon.pits(w)[:, i]
        tgt = int(D + j if j < D else 2 * D + j - D)
        for r in attribute(m, w["x"], u, i, tgt, gradient=True):
            out["attribution"].append({"fault": f["name"],
                                       "motor": f["motor"], "node": i,
                                       "edge": j, **r})
        ev = ep(2000, f)  # drawn in both modes, keeps the stream
        out["repair"].append({"fault": f["name"], "motor": f["motor"],
                              **repair_curve(m, w, ev, u, i, seed,
                                             refit=not attribution_only, gradient=True)})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--graph", default="learned", choices=["learned", "known"],
                    help="known: parents taken from the motor equations")
    ap.add_argument("--attribution-only", action="store_true",
                    help="skip repair; add the new attribution keys to the "
                         "stored results after checking the old ones agree")
    a = ap.parse_args()
    torch.set_num_threads(1)
    res = run(a.seed, a.steps, a.graph, a.attribution_only)
    p = os.path.join(os.path.dirname(__file__), "..", "results",
                     f"motorfault_{a.graph}_seed{a.seed}.json")
    if a.attribution_only:
        merge_attribution(p, res, ADDED + GRADIENT, REPAIR_ADDED + REPAIR_GRADIENT)
    else:
        with open(p, "w") as f:
            json.dump(res, f)
    print("motor", a.graph, a.seed, "graph P/R", round(res["precision"], 2),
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
    names = [f["name"] for f in fault_list()[:len(FAULT_SPECS)]]
    for n in (100, 400):
        for name in names:
            R = [r for r in res["attribution"]
                 if r["n"] == n and r["fault"] == name]
            print("hit", n, name,
                  {k: round(float(np.mean([r[k] for r in R])), 2)
                   for k in ("cut", "linear", "ols", *ADDED)})
