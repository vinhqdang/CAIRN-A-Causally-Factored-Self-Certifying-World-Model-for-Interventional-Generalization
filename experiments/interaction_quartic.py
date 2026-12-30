"""Degree-four polynomial bets on the benchmark of interaction_order.py.

    python experiments/interaction_quartic.py --order 4 --seed 20 [--out results]

Repeats a run of interaction_order.py with the same random draws and adds one
variant, the cubic bets plus all products of four inputs.  The alarms of the
cut signature and of the cubic bets are recomputed and must agree with
results/order_k*_seed*.json.  Also stored: the number of bets of each family,
the time per step for its payoffs and for its gate, and the correlation of the
betting feature tanh((C - mean) / spread) with the true effect.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cairn.edge_gate import PayoffBand, edge_payoffs, gate_weights, pit_payoffs
from cairn.monitor import Monitor
from experiments import input_gate as IG
from experiments import interaction_order as IO

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
CHUNK = 10


def quart(X):
    """Products of four columns of X (N, J), repetitions included."""
    J = X.shape[1]
    Q = [X[:, a] * X[:, b] * X[:, c] * X[:, d] for a in range(J)
         for b in range(a, J) for c in range(b, J) for d in range(c, J)]
    return np.stack(Q, 1)


class Features:
    """Edge payoffs of the single node for one family of bets."""

    def __init__(self, pay, cal, kind):
        self.pay, self.kind, self.m = pay, kind, pay.m
        self.idx = pay.eff[0][0]
        if kind == "quartic":
            C = quart(self.inputs(cal))
            self.stat = C.mean(0), C.std(0)

    def inputs(self, w):
        return np.clip(self.m._std_x(w["x"]).numpy()[:, self.idx], -4, 4)

    def __call__(self, w, u):
        if self.kind == "cut":
            return edge_payoffs(u, self.pay.cut(self.m._std_x(w["x"]), 0, self.idx),
                                *self.pay.stat[0])
        X = self.inputs(w)
        mu, sd = self.pay.cstat[0]
        F = [X, IO.quad(X), (IO.cube(X) - mu) / sd]
        if self.kind == "quartic":
            F.append((quart(X) - self.stat[0]) / self.stat[1])
        return edge_payoffs(u, np.concatenate(F, 1), 0., 1.)


def run(k, seed, steps):
    # The same draws, in the same order, as in interaction_order.run.
    rng = np.random.default_rng([seed, 90, k])
    S = IO.Order(k, rng)
    m = IG.train("order", S, rng, seed, steps)
    cal = S.roll(2000, rng)
    mon = Monitor(m, cal, seed)
    pay = IO.Payoffs(m, mon, cal, S)
    H = [S.roll(IO.T, rng) for _ in range(IO.NFIT + IO.NCAL)]
    tests = [S.roll(IO.T, rng) for _ in range(IO.NNULL)]
    for keep in IO.KEEPS:
        tests += [S.roll(IO.T, rng, S.faults[0], keep, IO.PRE) for _ in range(IO.N_TEST)]
    U = [mon.pits(w)[:, 0] for w in H + tests]
    out = {"order": k, "seed": seed, "alarms": {}, "info": {}}
    for kind in ("cut", "cubic", "quartic"):
        f = Features(pay, cal, kind)
        t0 = time.perf_counter()
        E = [f(w, u) for w, u in zip(H + tests, U)]
        t1 = time.perf_counter()
        G = [np.c_[pit_payoffs(u), e] for u, e in zip(U, E)]
        n = E[0].shape[1]
        g, e = np.zeros(n + 2, int), np.arange(n + 2) >= 2
        b = PayoffBand(g, gate_weights(g, e)).fit(np.stack(G[:IO.NFIT]),
                                                  np.stack(G[IO.NFIT:IO.NFIT + IO.NCAL]))
        G = G[IO.NFIT + IO.NCAL:]
        t2 = time.perf_counter()
        A = [IG.first(P) for i in range(0, len(G), CHUNK)
             for P in b.path(np.stack(G[i:i + CHUNK]))]
        t3 = time.perf_counter()
        out["alarms"][kind] = A
        out["info"][kind] = {"bets": n, "width": b.width, "certified": bool(b.certified),
                             "payoff_us": 1e6 * (t1 - t0) / (len(U) * IO.T),
                             "gate_us": 1e6 * (t3 - t2) / (len(G) * IO.T)}
    true = S.term(cal["x"].numpy()[:, 2 * S.d:])
    C = np.tanh((pay.cut(m._std_x(cal["x"]), 0, f.idx) - pay.stat[0][0])
                / np.maximum(pay.stat[0][1], 1e-6))
    out["corr_feature"] = [float(np.corrcoef(c, true)[0, 1]) if c.std() > 0 else 0. for c in C.T]
    out["inputs"] = [int(i) for i in f.idx]
    return out


def compare(o):
    """The variants that were run before must give the same alarms."""
    with open(os.path.join(RES, f"order_k{o['order']}_seed{o['seed']}.json")) as f:
        old = json.load(f)
    o["streams"], o["pre"] = old["streams"], old["pre"]
    for v in ("cut", "cubic"):
        o["info"][v]["same_alarms"] = [a[0] for a in o["alarms"][v]] == [
            a[0] for a in old["alarms"][v]]
    return o


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", type=int, required=True, choices=IO.ORDERS)
    ap.add_argument("--seed", type=int, default=20)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--out", default=RES)
    a = ap.parse_args()
    torch.set_num_threads(1)
    o = compare(run(a.order, a.seed, a.steps))
    with open(os.path.join(a.out, f"quartic_k{a.order}_seed{a.seed}.json"), "w") as f:
        json.dump(o, f, default=float)
    print(a.order, a.seed, o["info"], np.round(o["corr_feature"], 2))
