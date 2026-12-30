"""The whole loop on one long stream: alarm, diagnosis, repair, recalibration
and restart, through two faults and the return to normal operation.

    python experiments/closed_loop.py --system interaction --seed 20

A stream has 12,000 steps.  One edge weakens at 2,000, an edge of another
mechanism at 5,000, and both recover at 8,000.  After an alarm the loop
collects BUFFER samples, compares the candidate mechanisms on the last quarter
of them, puts the best one (fitted on the whole buffer) in service, uses the
next RECAL samples to calibrate its gate, and starts that gate with a level
delta / (k (k + 1)) at the k-th restart.  The mechanism in use and the
nominal one are always candidates, so a repair can be declined or undone.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cairn.diagnosis import (EdgeDiagnosis, average_shapes, edge_effects, gradient_effects,
                             repair_quantiles)
from cairn.edge_gate import PayoffBand, edge_payoffs, gate_weights, pit_payoffs
from cairn.edge_gate import gate_log_wealth, mixture_log_wealth
from cairn.monitor import Monitor
from cairn.quantile import TAUS, pit_value
from cairn.tolerance import payoff_tolerance
from experiments import motor_faults as MF
from experiments.input_gate import (DELTA, NCAL, NFIT, SYSTEMS, Payoffs, system, train,
                                    windows)

T, ON, OFF = 12000, (2000, 5000), 8000
BUFFER, RECAL, KEEP, STREAMS, LIFE = 300, 300, 0.3, 3, 4
TAU = TAUS.numpy().astype(float)
VARIANTS = {"none": (), "cairn": ("nominal", "closed", "refit"),
            "refit": ("nominal", "refit"), "closed": ("nominal", "closed"),
            "forced refit": ("refit",), "all mechanisms": ("nominal", "refit"),
            "PIT gates": ("nominal", "closed", "refit")}


def stream(S, rng, faults):
    """Windows, and the noise-free mean and noise scale of every next state."""
    syn = hasattr(S, "s")
    on = lambda t: [f for f, s in zip(faults, ON) if s <= t < OFF]
    z, a, mean = np.zeros((T + 1, S.d)), np.zeros((T, S.m)), np.zeros((T, S.d))
    sd = np.full(S.d, .25) if syn else np.tile([.08, .08, .05], 2)
    ac = rng.normal(0, 1, S.m)

    class Quiet:
        normal = staticmethod(lambda size: np.zeros(size))

    for t in range(-MF.BURN, T):
        if syn:
            ac = .6 * ac + .8 * rng.normal(0, 1, S.m)
            act, v, mu = ac, np.r_[z[max(t, 0)], ac], np.zeros(S.d)
            for i in range(S.d):
                x = v[S.s.par[i]].copy()
                for f in on(t):
                    if f[0] == i:
                        x[f[1]] *= KEEP
                mu[i] = .4 * v[i] + S.s.drive(i, x)
        else:
            act = MF.SCALE * ac
            G = [dict(MF.HEALTHY), dict(MF.HEALTHY)]
            for f in on(t):
                G[f["motor"] - 1][f["gain"]] *= KEEP if f["factor"] < 1 else 1 / KEEP
            mu = MF.step(z[max(t, 0)], act, G, Quiet)
            ac = .8 * ac + .6 * rng.normal(0, 1, S.m)
        k = max(t, 0) + (t >= 0)
        if t >= 0:
            a[t], mean[t] = act, mu
        z[k] = mu + sd * rng.normal(size=S.d)
    return windows(z, a), mean, sd


def losses(q, y):
    """Pinball loss of every row of the quantiles q (N, 7)."""
    e = np.asarray(y, float)[:, None] - np.asarray(q, float)
    return np.maximum(TAU * e, (TAU - 1) * e).mean(1)


class Node:
    """The mechanism of one node along a stream, as a table of quantiles."""

    def __init__(self, m, pay, w, i, y):
        self.m, self.w, self.i, self.y = m, w, i, y[:, i]
        self.idx = pay.eff[i][0]
        self.stat = pay.stat[i]
        self.X = m._std_x(w["x"]).numpy()[:, self.idx]
        self.q0 = self.table(m)
        self.sd0 = np.abs(self.q0[:, 5] - self.q0[:, 1]) / 2 + 1e-3
        with torch.no_grad():
            self.C = pay.cut(m._std_x(w["x"]), i, self.idx) if self.idx \
                else np.zeros((len(y), 0))
        self.G = gradient_effects(m, w["x"], i, self.idx) if self.idx else self.C

    @torch.no_grad()
    def table(self, m):
        q = m._mlp(m._std_x(self.w["x"]), m._mask_in(*m._eval_masks()))
        return q[:, self.i].numpy().astype(float)

    def pits(self, q, gen):
        return pit_value(torch.as_tensor(q, dtype=torch.float32),
                         torch.as_tensor(self.y, dtype=torch.float32), generator=gen).numpy()

    def closed(self, u0, a, b):
        """Repaired table from the nominal PITs u0 on steps a..b."""
        d = EdgeDiagnosis(len(self.idx)).update(u0[a:b], self.C[a:b])
        return repair_quantiles(d, self.q0, self.sd0, self.C)

    def refit(self, a, b, seed):
        m = copy.deepcopy(self.m)
        sub = {k: v[a:b] for k, v in self.w.items()
               if torch.is_tensor(v) and len(v) == len(self.y)}
        m.fit_mechanisms({**self.w, **sub}, steps=400, lr=1e-3, reinit=False,
                         nodes=[self.i], seed=seed)
        return self.table(m)

    def blame(self, u0, a, b):
        """Input with the largest evidence, three shapes, on steps a..b."""
        ds = [EdgeDiagnosis(len(self.idx)).update(u0[a:b], F[a:b])
              for F in (self.C, self.X, self.G)]
        return self.idx[int(np.argmax(average_shapes(ds)[0]))]


def rank(ref, u, rng):
    s = np.sort(ref)
    return ((np.searchsorted(s, u) + rng.random(len(u))) / (len(s) + 1)).clip(1e-6, 1 - 1e-6)


def loop(nodes, band, mon, kind, seed, joint, edges):
    """Run one variant.  Returns per node the table of quantiles in service and
    the list of events.  Nodes interact only when ``joint``."""
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng([seed, 5])
    cand = VARIANTS[kind]
    raw0 = [n.pits(n.q0, gen) for n in nodes]
    u0 = [rank(mon.sorted[:, n.i], r, rng) for n, r in zip(nodes, raw0)]
    used = [n.q0.copy() for n in nodes]
    now = [n.q0 for n in nodes]
    lay = np.cumsum([0] + [2 + (len(n.idx) if edges else 0) for n in nodes])
    r_all = band.halfwidth(band.width)
    events = [[] for _ in nodes]

    def alarm(k, start, u, c, r, level):
        """First alarm at or after ``start``, or T."""
        n = nodes[k]
        P = [pit_payoffs(u[start:])]
        if edges and n.idx:
            P.append(edge_payoffs(u[start:], n.C[start:], *n.stat))
        P = np.concatenate(P, 1)
        g = np.zeros(P.shape[1], int)
        w = gate_weights(g, np.arange(P.shape[1]) >= 2)
        L = mixture_log_wealth(P[None], c, r, life=LIFE)
        hit = np.nonzero(gate_log_wealth(L, g, w)[0, :, 0] >= np.log(1 / level))[0]
        return start + int(hit[0]) if len(hit) else T

    al = [alarm(k, 0, u0[k], band.centre[lay[k]:lay[k + 1]], r_all[lay[k]:lay[k + 1]], DELTA)
          for k in range(len(nodes))]
    if not cand:
        return used, [[{"alarm": a}] if a < T else [] for a in al]
    count = [0] * len(nodes)
    groups = [list(range(len(nodes)))] if joint else [[k] for k in range(len(nodes))]
    for G in groups:
        while True:
            first = min(G, key=lambda k: al[k])
            t0 = al[first] + 1
            if t0 + BUFFER + RECAL + 50 > T:
                break
            cut, t1 = t0 + 3 * BUFFER // 4, t0 + BUFFER
            for k in G:
                n = nodes[k]
                tick = time.perf_counter()
                tables = {"current": now[k]}
                if "nominal" in cand:
                    tables["nominal"] = n.q0
                if "closed" in cand and n.idx:
                    tables["closed"] = n.closed(u0[k], t0, cut)
                if "refit" in cand:
                    tables["refit"] = n.refit(t0, cut, seed)
                if kind == "forced refit":
                    best = "refit"
                else:
                    best = min(tables, key=lambda v: losses(tables[v][cut:t1],
                                                            n.y[cut:t1]).mean())
                old = now[k]
                now[k] = (n.closed(u0[k], t0, t1) if best == "closed" else
                          n.refit(t0, t1, seed) if best == "refit" else tables[best])
                used[k][t1:] = now[k][t1:]
                ev = {"alarm": int(al[first]), "own": k == first, "choice": best,
                      "in_service": t1, "seconds": time.perf_counter() - tick}
                if n.idx:
                    ev["edge"] = int(n.blame(u0[k], t0, t1))
                # Effect of the exchange until the system changes again.
                end = min([c for c in (*ON, OFF, T) if c > t1])
                if end - t1 >= 100:
                    ev["change"] = float((losses(now[k][t1:end], n.y[t1:end])
                                          - losses(old[t1:end], n.y[t1:end])).mean())
                events[k].append(ev)
                count[k] += 1
                t2 = t1 + RECAL
                u = n.pits(now[k], gen)
                u = rank(u[t1:t2], u, rng)
                r = np.maximum(r_all[lay[k]:lay[k + 1]], payoff_tolerance(RECAL))
                al[k] = alarm(k, t2, u, 0.0, r, DELTA / (count[k] * (count[k] + 1)))
    return used, events


def run(name, seed, steps):
    rng = np.random.default_rng([seed, 81, SYSTEMS.index(name)])
    S = system(name, rng)
    m = train(name, S, rng, seed, steps)
    cal = S.roll(2000, rng)
    mon = Monitor(m, cal, seed)
    pay = Payoffs(m, mon, cal)
    H = [pay(S.roll(1000, rng)) for _ in range(NFIT + NCAL)]
    bands = {}
    for v in ("cut", "pit"):
        g, e = pay.layout(v)
        bands[v] = PayoffBand(g, gate_weights(g, e)).fit(pay.stack(H[:NFIT], v),
                                                         pay.stack(H[NFIT:], v))
    out = {"system": name, "seed": seed, "streams": [],
           "certified": {v: bool(b.certified) for v, b in bands.items()}}
    for s in range(STREAMS):
        while True:
            fs = [S.faults[j] for j in rng.choice(len(S.faults), 2, replace=False)]
            tg = [S.target(f) for f in fs]
            if tg[0][0] != tg[1][0]:
                break
        w, mean, sd = stream(S, rng, fs)
        y = m._std_y(w["x"], w["y"]).numpy()
        nodes = [Node(m, pay, w, i, y) for i in range(S.d)]
        ym = m._std_y(w["x"], torch.as_tensor(mean, dtype=torch.float32)).numpy()
        ref = [losses(ym[:, i, None] + sd[i] / float(m.sd_y[i]) * norm.ppf(TAU), y[:, i])
               for i in range(S.d)]
        rec = {"targets": [[int(a), int(b), b in pay.eff[a][0]] for a, b in tg],
               "variants": {}}
        for kind in VARIANTS:
            v = "pit" if kind == "PIT gates" else "cut"
            tick = time.perf_counter()
            used, ev = loop(nodes, bands[v], mon, kind, seed, kind == "all mechanisms",
                            v == "cut")
            ex = np.stack([losses(q, y[:, i]) - ref[i] for i, q in enumerate(used)], 1)
            cuts = [0, *ON, OFF, T]
            rec["variants"][kind] = {
                "seconds": time.perf_counter() - tick, "events": ev,
                "excess": [ex[a:b].sum(0).tolist() for a, b in zip(cuts, cuts[1:])]}
        out["streams"].append(rec)
    return out


def summary(o):
    for kind in VARIANTS:
        ex = np.mean([np.array(s["variants"][kind]["excess"]).sum() for s in o["streams"]])
        ev = [e for s in o["streams"] for n in s["variants"][kind]["events"] for e in n]
        bad = sum(e.get("change", 0) > 0 for e in ev)
        print(f"{o['system']} {o['seed']} {kind:15s} excess {ex:8.1f} events {len(ev)} "
              f"harmful {bad} choices {[e.get('choice') for e in ev][:8]} "
              f"{np.mean([s['variants'][kind]['seconds'] for s in o['streams']]):.1f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="interaction", choices=SYSTEMS)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    a = ap.parse_args()
    torch.set_num_threads(1)
    o = run(a.system, a.seed, a.steps)
    with open(os.path.join(a.out, f"loop_{a.system}_seed{a.seed}.json"), "w") as f:
        json.dump(o, f)
    summary(o)
