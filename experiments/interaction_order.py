"""Does a bet along the learned signature of a weakened k-way interaction detect
it, where bets on low-order polynomials of the inputs cannot?

    python experiments/interaction_order.py --order 3 --seed 20 [--steps 2500] [--out results]
    python experiments/interaction_order.py --order 3 --check

One state z and six actions a_1..a_6, i.i.d. N(0, 1) at every step:

    z[t+1] = 0.4 z[t] + sum_j w_j a_j + b tanh(g a_1 ... a_k) + 0.25 noise,

w_j = random sign * U(0.2, 0.4), b = random sign, g = 2.  A fault from step PRE
multiplies only the interaction term by ``keep``.  Every variant is the PIT
bets of input_gate.py plus one family of edge bets, each half of the wealth:

    cut        the learned cut signature of every learned parent
    grad       the first-order effect x_j dm/dx_j
    linear     the standardised inputs
    quadratic  the inputs and their degree-2 products (as ``poly`` there)
    cubic      quadratic columns plus all degree-3 products, standardised
    oracle     the true interaction term b tanh(g prod), one bet

Training, calibration and the baselines are those of input_gate.py.
``--check`` prints a symmetry check on the true model (no learning involved).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cairn.baselines import cusum_path, tune_cusum
from cairn.diagnosis import edge_effects, gradient_effects
from cairn.edge_gate import PayoffBand, edge_payoffs, gate_weights, pit_payoffs
from cairn.monitor import Monitor
from cairn.quantile import MEDIAN_IDX
from experiments import input_gate as IG
from experiments.diagnosis_eval import _WIDTHS, episode_scale, fit_margins
from experiments.recent_monitors import ctm_margin_path, nominal_margins

T, PRE, DELTA, NFIT, NCAL, NNULL = 1000, 200, 0.05, 20, 20, 30
M, G, N_TEST = 6, 2.0, 30
ORDERS = (2, 3, 4)
KEEPS = (0.3, 0.6)
KINDS = {"pit": ("pit",), "cut": ("pit", "cut"), "grad": ("pit", "grad"),
         "linear": ("pit", "linear"), "quadratic": ("pit", "quadratic"),
         "cubic": ("pit", "cubic"), "oracle": ("pit", "oracle")}
ALL = ("pit", "cut", "grad", "linear", "quadratic", "cubic", "oracle")


class Order:
    """The system above; x = (z_t, z_{t-1}, a_{t-1}) as in input_gate.Synthetic."""

    def __init__(self, k, rng):
        self.k, self.d, self.m = k, 1, M
        self.w = rng.choice([-1., 1.], M) * rng.uniform(.2, .4, M)
        self.b = float(rng.choice([-1., 1.]))
        self.faults = [("interaction", 0)]

    def term(self, a):
        """Interaction b tanh(g a_1 ... a_k) of actions a (..., M)."""
        return self.b * np.tanh(G * np.prod(a[..., :self.k], axis=-1))

    def roll(self, n, rng, fault=None, keep=1.0, start=0):
        a = rng.normal(0, 1, (n, M))
        z = np.zeros((n + 1, 1))
        z[0] = rng.normal(0, .5)
        lin, inter = a @ self.w, self.term(a)
        for t in range(n):
            c = keep if fault and t >= start else 1.0
            z[t + 1] = .4 * z[t] + lin[t] + c * inter[t] + .25 * rng.normal()
        return IG.windows(z, a)

    def target(self, f):
        return 0, 2 * self.d  # input a_1 of x = (z_t, z_{t-1}, a_{t-1})


def quad(X):
    """Products x_a x_b - [a == b] of the columns of X (N, J), a <= b."""
    J = X.shape[1]
    Q = [X[:, a] * X[:, b] - (a == b) for a in range(J) for b in range(a, J)]
    return np.stack(Q, 1) if Q else np.zeros((len(X), 0))


def cube(X):
    """Products x_a x_b x_c of the columns of X (N, J), a <= b <= c."""
    J = X.shape[1]
    C = [X[:, a] * X[:, b] * X[:, c] for a in range(J)
         for b in range(a, J) for c in range(b, J)]
    return np.stack(C, 1) if C else np.zeros((len(X), 0))


class Payoffs:
    """Payoff processes of every variant for one episode, by kind."""

    def __init__(self, m, mon, cal, S):
        self.m, self.mon, self.S, self.d = m, mon, S, m.d
        self.eff = [edge_effects(m, cal["x"], i) for i in range(self.d)]
        self.stat = [(e[1].mean(0), e[1].std(0)) for e in self.eff]
        G_ = [gradient_effects(m, cal["x"], i, e[0]) for i, e in enumerate(self.eff)]
        self.gstat = [(g.mean(0), g.std(0)) for g in G_]
        xs = m._std_x(cal["x"]).numpy()
        self.cstat = []
        for e in self.eff:
            C = cube(np.clip(xs[:, e[0]], -4, 4))
            self.cstat.append((C.mean(0), C.std(0)))
        true = S.term(cal["x"].numpy()[:, 2 * S.d:])
        self.ostat = (float(true.mean()), float(true.std()))
        self.n = {k: [v.shape[1] for v in self(cal)[k]] for k in ALL}

    @torch.no_grad()
    def cut(self, xs, i, idx):
        mk = self.m._mask_in(*self.m._eval_masks())
        q = self.m._mlp(xs, mk)[:, i]
        sd = (q[:, 5] - q[:, 1]).abs() / 2 + 1e-3
        C = np.zeros((len(xs), len(idx)))
        for c, j in enumerate(idx):
            mm = mk.clone()
            mm[i, j] = 0
            C[:, c] = ((q[:, 3] - self.m._mlp(xs, mm)[:, i, 3]) / sd).numpy()
        return np.clip(C, -8, 8)

    def __call__(self, w):
        u, xs = self.mon.pits(w), self.m._std_x(w["x"])
        xn = xs.numpy()
        true = self.S.term(w["x"].numpy()[:, 2 * self.S.d:])[:, None]
        out = {k: [] for k in ALL}
        for i in range(self.d):
            idx = self.eff[i][0]
            J = len(idx)
            X = np.clip(xn[:, idx], -4, 4)
            C3 = (cube(X) - self.cstat[i][0]) / self.cstat[i][1]
            out["pit"].append(pit_payoffs(u[:, i]))
            out["cut"].append(edge_payoffs(u[:, i], self.cut(xs, i, idx), *self.stat[i])
                              if J else np.zeros((len(u), 0)))
            out["grad"].append(edge_payoffs(
                u[:, i], gradient_effects(self.m, w["x"], i, idx), *self.gstat[i])
                if J else np.zeros((len(u), 0)))
            out["linear"].append(edge_payoffs(u[:, i], X, 0., 1.))
            out["quadratic"].append(edge_payoffs(u[:, i], np.c_[X, quad(X)], 0., 1.))
            out["cubic"].append(edge_payoffs(u[:, i], np.c_[X, quad(X), C3], 0., 1.))
            out["oracle"].append(edge_payoffs(u[:, i], true, *self.ostat))
        return out

    def layout(self, v):
        g, e = [], []
        for i in range(self.d):
            for k in KINDS[v]:
                g += [i] * self.n[k][i]
                e += [k != "pit"] * self.n[k][i]
        return np.array(g), np.array(e)

    def stack(self, ps, v):
        return np.stack([np.concatenate([p[k][i] for i in range(self.d)
                                         for k in KINDS[v]], 1) for p in ps])


def run(k, seed, steps):
    rng = np.random.default_rng([seed, 90, k])
    S = Order(k, rng)
    m = IG.train("order", S, rng, seed, steps)
    cal = S.roll(2000, rng)
    mon = Monitor(m, cal, seed)
    pay = Payoffs(m, mon, cal, S)
    H = [S.roll(T, rng) for _ in range(NFIT + NCAL)]
    tests = [(None, None, S.roll(T, rng)) for _ in range(NNULL)]
    f = S.faults[0]
    for keep in KEEPS:
        for _ in range(N_TEST):
            tests.append((f, keep, S.roll(T, rng, f, keep, PRE)))
    pH, pT = [pay(w) for w in H], [pay(w) for _, _, w in tests]
    alarms, info = {}, {}
    for v in KINDS:
        g, e = pay.layout(v)
        b = PayoffBand(g, gate_weights(g, e)).fit(pay.stack(pH[:NFIT], v),
                                                  pay.stack(pH[NFIT:], v))
        alarms[v] = [IG.first(P) for P in b.path(pay.stack(pT, v))]
        info[v] = {"width": b.width, "certified": bool(b.certified)}

    # Conditional CTM and CUSUM, as in input_gate.run.
    ref = mon._raw(cal)
    ctm = lambda u, r: ctm_margin_path(ref, u, r, DELTA)
    rH = [mon._raw(w) for w in H]
    mg, z, ok = fit_margins(ctm, nominal_margins(ref, rH[:NFIT]), rH[NFIT:], _WIDTHS)
    alarms["ctm"] = [IG.first(ctm(mon._raw(w), mg)) for _, _, w in tests]
    info["ctm"] = {"width": z, "certified": bool(ok)}

    def res(w):
        with torch.no_grad():
            return (w["y"] - m.predict(w["x"])[..., MEDIAN_IDX]).numpy()

    r = res(cal)
    mu, sd = r.mean(0), r.std(0)
    std = lambda w: (res(w) - mu) / sd
    th = tune_cusum([std(w) for w in H[:NFIT]], 1 - DELTA)
    c, ok = episode_scale([cusum_path(std(w), th) for w in H[NFIT:]])
    alarms["cusum"] = [IG.first(cusum_path(std(w), th) / c) for _, _, w in tests]
    info["cusum"] = {"width": c, "certified": bool(ok)}

    # How well the network learned the interaction, on calibration data.
    idx = list(pay.eff[0][0])
    true_cal = S.term(cal["x"].numpy()[:, 2 * S.d:])
    col = 2 * S.d
    if col in idx:
        C = pay.cut(m._std_x(cal["x"]), 0, idx)[:, idx.index(col)]
        corr = float(np.corrcoef(C, true_cal)[0, 1])
    else:
        corr = 0.0
    A, Mk = m.structure()
    streams = [{"node": None, "keep": None} if f is None else
               {"node": S.target(f)[0], "input": S.target(f)[1], "keep": keep,
                "present": S.target(f)[1] in idx} for f, keep, _ in tests]
    return {"order": k, "seed": seed, "pre": PRE, "T": T, "true_b": S.b,
            "true_w": S.w.tolist(), "parents": idx, "self_lag": int(A[1, 0, 0]),
            "action_parents": Mk[0, :, 0].tolist(), "corr_a1": corr,
            "methods": info, "streams": streams, "alarms": alarms}


def check(k, n=200000):
    """On the true model, the mean of (2u - 1) h over a faulty stream (keep 0.3
    from the first step), u the PIT under the healthy conditional law.  h runs
    over linear, quadratic and cubic functions of the actions, and the oracle."""
    rng = np.random.default_rng([0, 91, k])
    S = Order(k, rng)
    w = S.roll(n, rng, S.faults[0], 0.3, 0)
    x = w["x"].numpy()
    A = x[:, 2 * S.d:]
    mu = .4 * x[:, 1] + A @ S.w + S.term(A)
    v = 2 * norm.cdf((w["y"].numpy()[:, 0] - mu) / .25) - 1
    fam = {"linear": [A[:, j] for j in range(M)],
           "quadratic": [A[:, a] * A[:, b] - (a == b) for a in range(M) for b in range(a, M)],
           "cubic": [A[:, a] * A[:, b] * A[:, c] for a in range(M)
                     for b in range(a, M) for c in range(b, M)],
           "oracle": [S.term(A)]}
    print(f"check k={k} n={n} (z = mean / standard error)")
    for name, H in fam.items():
        mean = [v @ h / len(v) for h in H]
        z = [m / (np.std(v * h) / np.sqrt(len(v)) + 1e-12) for m, h in zip(mean, H)]
        print(f"  {name:10s} max |z| {np.max(np.abs(z)):8.2f}   max |mean| {np.max(np.abs(mean)):.5f}")


def summary(o):
    print(f"order {o['order']} seed {o['seed']} parents {o['parents']} corr_a1 {o['corr_a1']:.3f}")
    for v, A in o["alarms"].items():
        d = {}
        for keep in KEEPS:
            q = [a[0] for s, a in zip(o["streams"], A) if s["keep"] == keep]
            d[keep] = [a - PRE if a >= PRE else np.inf for a in q]
        healthy = sum(a[0] >= 0 for s, a in zip(o["streams"], A) if s["node"] is None)
        print(f"  {v:10s} det {[round(float(np.isfinite(d[k]).mean()), 2) for k in KEEPS]} "
              f"median {[float(np.median(d[k])) for k in KEEPS]} false {healthy} "
              f"width {o['methods'][v]['width']} cert {o['methods'][v]['certified']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", type=int, required=True, choices=ORDERS)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    ap.add_argument("--check", action="store_true", help="print the symmetry check and stop")
    a = ap.parse_args()
    torch.set_num_threads(1)
    if a.check:
        check(a.order)
        sys.exit(0)
    o = run(a.order, a.seed, a.steps)
    with open(os.path.join(a.out, f"order_k{a.order}_seed{a.seed}.json"), "w") as f:
        json.dump(o, f)
    summary(o)
