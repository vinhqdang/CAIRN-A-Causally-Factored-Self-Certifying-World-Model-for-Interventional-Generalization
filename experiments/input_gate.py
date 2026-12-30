"""Detection when only the strength of one edge changes: gates that see the PIT
alone against gates that also bet on its dependence on the inputs.

    python experiments/input_gate.py --system interaction --seed 20

system: monotone, even, interaction (see edge_faults.py), motor-known or
motor-learned (see motor_faults.py).  All methods share the mechanism, the 40
healthy episodes used for calibration (20 for centres and spreads, 20 for one
width or threshold multiple by conformal risk control), and the test streams.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cairn.baselines import cusum_path, tune_cusum
from cairn.diagnosis import edge_effects, gradient_effects
from cairn.edge_gate import PayoffBand, edge_payoffs, gate_weights, pit_payoffs
from cairn.monitor import Monitor
from cairn.quantile import MEDIAN_IDX
from cairn.temporal import TemporalCairn, make_windows
from experiments import edge_faults as EF
from experiments import motor_faults as MF
from experiments.diagnosis_eval import _WIDTHS, episode_scale, fit_margins
from experiments.recent_monitors import ctm_margin_path, nominal_margins

T, PRE, DELTA, NFIT, NCAL, NNULL = 1000, 200, 0.05, 20, 20, 20
SYSTEMS = ("monotone", "even", "interaction", "motor-known", "motor-learned")
STRENGTHS = (0.3, 0.6, 0.8)
ALL = ("pit", "cut", "grad", "linear", "poly")
KINDS = {"pit": ("pit",), "cut": ("pit", "cut"), "linear": ("pit", "linear"),
         "poly": ("pit", "poly"), "cut+linear": ("pit", "cut", "linear"),
         "grad": ("pit", "grad"), "cut+grad": ("pit", "cut", "grad")}


def windows(z, a):
    return make_windows([{"z": z, "a": a, "do_mask": np.zeros((len(a), z.shape[1])),
                          "regime": 0}], 1)


class Synthetic:
    """The systems of edge_faults.py with a fault that starts at step PRE."""

    def __init__(self, kind, rng):
        self.s, self.d, self.m = EF.System(kind, rng), EF.D, EF.M
        self.faults = [(i, p) for i in range(EF.D) for p in range(EF.NPAR)]

    def roll(self, n, rng, fault=None, keep=1.0, start=0):
        s, z, a = self.s, np.zeros((n + 1, EF.D)), np.zeros((n, EF.M))
        z[0], ac = rng.normal(0, .5, EF.D), rng.normal(0, 1, EF.M)
        for t in range(n):
            ac = .6 * ac + .8 * rng.normal(0, 1, EF.M)
            a[t], v = ac, np.r_[z[t], ac]
            for i in range(EF.D):
                x = v[s.par[i]].copy()
                if fault and i == fault[0] and t >= start:
                    x[fault[1]] *= keep
                z[t + 1, i] = .4 * z[t, i] + s.drive(i, x) + .25 * rng.normal()
        return windows(z, a)

    def target(self, f):
        j = self.s.par[f[0]][f[1]]
        return f[0], int(EF.D + j if j < EF.D else 2 * EF.D + j - EF.D)


class Motor:
    """The motors of motor_faults.py; a loss keeps ``keep`` of a gain, and the
    heating gain, whose fault is an increase, is divided by it instead."""

    def __init__(self, rng):
        self.d, self.m, self.faults = MF.D, MF.M, MF.fault_list()

    def roll(self, n, rng, fault=None, keep=1.0, start=0):
        ok = [dict(MF.HEALTHY), dict(MF.HEALTHY)]
        bad = [dict(MF.HEALTHY), dict(MF.HEALTHY)]
        if fault:
            bad[fault["motor"] - 1][fault["gain"]] *= (
                keep if fault["factor"] < 1 else 1 / keep)
        z, ar = np.zeros(MF.D), rng.normal(0, 1, MF.M)
        Z, a = np.zeros((n + 1, MF.D)), np.zeros((n, MF.M))
        for t in range(-MF.BURN, n):
            act = MF.SCALE * ar
            if t >= 0:
                Z[t], a[t] = z, act
            z = MF.step(z, act, bad if fault and t >= start else ok, rng)
            ar = .8 * ar + .6 * rng.normal(0, 1, MF.M)
        Z[n] = z
        return windows(Z, a)

    def target(self, f):
        j = f["parent"]
        return f["node"], int(MF.D + j if j < MF.D else 2 * MF.D + j - MF.D)

    @staticmethod
    def graph():
        A, M = np.zeros((2, MF.D, MF.D), int), np.zeros((1, MF.M, MF.D), int)
        for i, ps in MF.true_parents().items():
            for j in ps:
                if j < MF.D:
                    A[1, j, i] = 1
                else:
                    M[0, j - MF.D, i] = 1
        return A, M


def system(name, rng):
    return Motor(rng) if name.startswith("motor") else Synthetic(name, rng)


def train(name, S, rng, seed, steps):
    tr = make_windows([dict(z=w["z"], a=w["a"], do_mask=np.zeros((500, S.d)), regime=0)
                       for w in (raw(S, 500, rng) for _ in range(20))], 1)
    va = S.roll(2000, rng)
    torch.manual_seed(seed)
    m = TemporalCairn(S.d, S.m, L=1, hidden=64)
    if name == "motor-known":
        m.set_structure(*Motor.graph())
    else:
        m.fit_structure(tr, steps=steps, gamma=2e-4, seed=seed)
        m.set_structure(*m.hard_structure())
        m.prune(va, seed=seed)
    m.fit_mechanisms(tr, steps=steps, seed=seed)
    return m


def raw(S, n, rng):
    """One healthy episode as arrays (states then actions of the windows)."""
    w = S.roll(n, rng)
    x = w["x"].numpy()
    z = np.r_[x[:, S.d:2 * S.d], w["y"].numpy()[-1:]]
    return {"z": z, "a": x[:, 2 * S.d:]}


class Payoffs:
    """Payoff processes of every gate for one episode, by kind."""

    def __init__(self, m, mon, cal):
        self.m, self.mon, self.d = m, mon, m.d
        self.eff = [edge_effects(m, cal["x"], i) for i in range(self.d)]
        self.stat = [(e[1].mean(0), e[1].std(0)) for e in self.eff]
        G = [gradient_effects(m, cal["x"], i, e[0]) for i, e in enumerate(self.eff)]
        self.gstat = [(g.mean(0), g.std(0)) for g in G]
        self.n = {k: [v.shape[1] for v in self(cal)[k]]
                  for k in ALL}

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
        out = {k: [] for k in ALL}
        for i in range(self.d):
            idx = self.eff[i][0]
            X, J = np.clip(xs.numpy()[:, idx], -4, 4), len(idx)
            Q = [X[:, a] * X[:, b] - (a == b) for a in range(J) for b in range(a, J)]
            H = np.c_[X, np.stack(Q, 1)] if J else X
            out["pit"].append(pit_payoffs(u[:, i]))
            out["cut"].append(edge_payoffs(u[:, i], self.cut(xs, i, idx), *self.stat[i])
                              if J else np.zeros((len(u), 0)))
            out["grad"].append(edge_payoffs(
                u[:, i], gradient_effects(self.m, w["x"], i, idx), *self.gstat[i])
                if J else np.zeros((len(u), 0)))
            out["linear"].append(edge_payoffs(u[:, i], X, 0., 1.))
            out["poly"].append(edge_payoffs(u[:, i], H, 0., 1.))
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


def first(P):
    """Alarm step of every gate, -1 without one; P (T, d) in threshold units."""
    return [int(a) for a in np.where((P >= 1).any(0), (P >= 1).argmax(0), -1)]


def run(name, seed, steps):
    rng = np.random.default_rng([seed, 80, SYSTEMS.index(name)])
    S = system(name, rng)
    m = train(name, S, rng, seed, steps)
    cal = S.roll(2000, rng)
    mon = Monitor(m, cal, seed)
    pay = Payoffs(m, mon, cal)
    H = [S.roll(T, rng) for _ in range(NFIT + NCAL)]
    tests = [(None, 1.0, S.roll(T, rng)) for _ in range(NNULL)]
    for keep in STRENGTHS:
        for f in S.faults:
            tests.append((f, keep, S.roll(T, rng, f, keep, PRE)))
    pH, pT = [pay(w) for w in H], [pay(w) for _, _, w in tests]
    alarms, info = {}, {}
    for v in KINDS:
        g, e = pay.layout(v)
        b = PayoffBand(g, gate_weights(g, e)).fit(pay.stack(pH[:NFIT], v),
                                                  pay.stack(pH[NFIT:], v))
        alarms[v] = [first(P) for P in b.path(pay.stack(pT, v))]
        info[v] = {"width": b.width, "certified": bool(b.certified)}

    # Tests of the PIT or the residual alone, calibrated on the same episodes.
    ref = mon._raw(cal)
    ctm = lambda u, r: ctm_margin_path(ref, u, r, DELTA)
    rH = [mon._raw(w) for w in H]
    mg, z, ok = fit_margins(ctm, nominal_margins(ref, rH[:NFIT]), rH[NFIT:], _WIDTHS)
    alarms["ctm"] = [first(ctm(mon._raw(w), mg)) for _, _, w in tests]
    info["ctm"] = {"width": z, "certified": bool(ok)}

    def res(w):
        with torch.no_grad():
            return (w["y"] - m.predict(w["x"])[..., MEDIAN_IDX]).numpy()

    r = res(cal)
    mu, sd = r.mean(0), r.std(0)
    std = lambda w: (res(w) - mu) / sd
    th = tune_cusum([std(w) for w in H[:NFIT]], 1 - DELTA)
    c, ok = episode_scale([cusum_path(std(w), th) for w in H[NFIT:]])
    alarms["cusum"] = [first(cusum_path(std(w), th) / c) for _, _, w in tests]
    info["cusum"] = {"width": c, "certified": bool(ok)}

    streams = []
    for f, keep, _ in tests:
        if f is None:
            streams.append({"node": None})
        else:
            i, j = S.target(f)
            streams.append({"node": i, "input": j, "keep": keep,
                            "present": j in pay.eff[i][0]})
    return {"system": name, "seed": seed, "pre": PRE, "T": T, "methods": info,
            "streams": streams, "alarms": alarms}


def summary(o):
    out = {}
    for v, A in o["alarms"].items():
        for keep in STRENGTHS:
            q = [(s, a) for s, a in zip(o["streams"], A) if s.get("keep") == keep]
            d = [a[s["node"]] - PRE if a[s["node"]] >= PRE else np.inf for s, a in q]
            out[v, keep] = (round(float(np.isfinite(d).mean()), 2), float(np.median(d)))
        out[v, "healthy"] = sum(max(a) >= 0 for s, a in zip(o["streams"], A)
                                if s["node"] is None)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="interaction", choices=SYSTEMS)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    a = ap.parse_args()
    torch.set_num_threads(1)
    o = run(a.system, a.seed, a.steps)
    with open(os.path.join(a.out, f"inputgate_{a.system}_seed{a.seed}.json"), "w") as f:
        json.dump(o, f)
    print(a.system, a.seed, summary(o))
