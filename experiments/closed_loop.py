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

from cairn.baselines import CusumDetector, cusum_path, tune_cusum
from cairn.diagnosis import (EdgeDiagnosis, average_shapes, edge_effects, gradient_effects,
                             repair_quantiles)
from cairn.edge_gate import PayoffBand, edge_payoffs, gate_weights, pit_payoffs
from cairn.edge_gate import gate_log_wealth, mixture_log_wealth
from cairn.monitor import Monitor
from cairn.quantile import MEDIAN_IDX, TAUS, pit_value
from cairn.tolerance import payoff_tolerance
from experiments import motor_faults as MF
from experiments.diagnosis_eval import episode_scale
from experiments.input_gate import (DELTA, NCAL, NFIT, SYSTEMS, Payoffs, system, train,
                                    windows)

T, ON, OFF = 12000, (2000, 5000), 8000
BUFFER, RECAL, KEEP, STREAMS, LIFE = 300, 300, 0.3, 3, 4
PERIOD = 1000
RLS = 0.995  # forgetting factor of "recursive", chosen on development seeds 100-102
DRIFT = CusumDetector(1).drift
TAU = TAUS.numpy().astype(float)
VARIANTS = {"none": (), "cairn": ("nominal", "closed", "refit"),
            "refit": ("nominal", "refit"), "closed": ("nominal", "closed"),
            "forced refit": ("refit",), "all mechanisms": ("nominal", "refit"),
            "PIT gates": ("nominal", "closed", "refit"),
            "no signatures": ("nominal", "closed", "refit"),
            "CUSUM alarms": ("nominal", "closed", "refit"),
            "periodic refit": ("nominal", "refit"), "recursive": ()}
VIEW = {"PIT gates": "pit", "no signatures": "poly"}  # band of a variant, default "cut"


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
        self.Xc = np.clip(self.X, -4, 4)
        J = len(self.idx)
        Q = [self.Xc[:, a] * self.Xc[:, b] - (a == b) for a in range(J) for b in range(a, J)]
        self.H = np.c_[self.Xc, np.stack(Q, 1)] if J else self.Xc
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

    def closed(self, u0, a, b, F):
        """Repaired table from the nominal PITs u0 on steps a..b, with effects F."""
        d = EdgeDiagnosis(len(self.idx)).update(u0[a:b], F[a:b])
        return repair_quantiles(d, self.q0, self.sd0, F)

    def refit(self, a, b, seed):
        return refit_many([self], a, b, seed)[0]

    def blame(self, u0, a, b, shapes):
        """Input with the largest evidence over the shapes, on steps a..b."""
        ds = [EdgeDiagnosis(len(self.idx)).update(u0[a:b], F[a:b]) for F in shapes]
        return self.idx[int(np.argmax(average_shapes(ds)[0]))]


def refit_many(nodes, a, b, seed):
    """Tables of several nodes refitted on steps a..b by one fit of their
    mechanisms.  Nodes have their own parameters and losses and share the
    minibatches of the seed, so each table equals the one-node refit."""
    m = copy.deepcopy(nodes[0].m)
    w = nodes[0].w
    sub = {k: v[a:b] for k, v in w.items() if torch.is_tensor(v) and len(v) == len(nodes[0].y)}
    m.fit_mechanisms({**w, **sub}, steps=400, lr=1e-3, reinit=False,
                     nodes=[n.i for n in nodes], seed=seed)
    return [n.table(m) for n in nodes]


def rank(ref, u, rng):
    s = np.sort(ref)
    return ((np.searchsorted(s, u) + rng.random(len(u))) / (len(s) + 1)).clip(1e-6, 1 - 1e-6)


def median_table(m, x):
    """Standardised medians of every node, (N, d)."""
    with torch.no_grad():
        q = m._mlp(m._std_x(x), m._mask_in(*m._eval_masks()))
    return q[:, :, MEDIAN_IDX].numpy().astype(float)


def cusum1(x, a, s, scale, h):
    """CUSUM path of one node's standardised residuals x, as cusum_path, with the
    four scales of the node (4,).  The Lindley recursion of each one-sided sum is a
    running minimum, so no loop."""
    v = (np.abs(x) - a) / s
    Z = np.stack([x, -x, v, -v]) - DRIFT
    C = np.cumsum(Z, 1)
    S = C - np.minimum(0, np.minimum.accumulate(C, 1))
    return (S / np.reshape(scale, (4, 1))).max(0) / max(h, 1e-8)


def cusum_first(x, th, c, k):
    """First step at which the CUSUM of node k of the residuals x alarms, len(x)
    if none.  It has no level to split at restarts: a restart starts the
    statistic from zero (the caller slices x) with the same threshold and factor."""
    p = cusum1(x, th["abs_mean"][k], th["abs_sd"][k], th["scale"][:, k], th["threshold"][k]) / c
    hit = np.nonzero(p >= 1)[0]
    return int(hit[0]) if len(hit) else len(x)


def cusum_setup(m, cal, healthy):
    """Thresholds of the CUSUM alarms as in input_gate.run, on the standardised
    median residuals of the nominal mechanisms: mu and sd on cal, tune_cusum on
    the first NFIT healthy episodes with 1 - DELTA, the factor c on the others."""
    def res(w):
        return m._std_y(w["x"], w["y"]).numpy() - median_table(m, w["x"])

    r = res(cal)
    mu, sd = r.mean(0), r.std(0)
    std = lambda w: (res(w) - mu) / sd
    th = tune_cusum([std(w) for w in healthy[:NFIT]], 1 - DELTA)
    c, ok = episode_scale([cusum_path(std(w), th) for w in healthy[NFIT:]])
    return {"mu": mu, "sd": sd, "th": th, "c": c}


def rls(q0, sd0, X, y, lam):
    """Quantile table whose median is corrected by recursive least squares.  The
    standardised residual of step t, clipped to [-8, 8], is regressed on [1, X_t]
    with forgetting factor lam; the whole table of step t is shifted by sd0 times
    the prediction from the coefficients of steps < t.  The ridge prior is zero
    (P = I at the start)."""
    Z = np.c_[np.ones(len(y)), X]
    th, P = np.zeros(Z.shape[1]), np.eye(Z.shape[1])
    out = np.empty(q0.shape)
    for t in range(len(y)):
        out[t] = q0[t] + sd0[t] * (Z[t] @ th)
        e = np.clip((y[t] - q0[t, 3]) / sd0[t], -8, 8)
        Pz = P @ Z[t]
        k = Pz / (lam + Z[t] @ Pz)
        th = th + k * (e - Z[t] @ th)
        P = (P - np.outer(k, Pz)) / lam
        P = (P + P.T) / 2  # rounding breaks the symmetry that forgetting would amplify
    return out


def edge_cols(n, v):
    """Columns of the edge payoffs of node n in the band of view v."""
    J = len(n.idx)
    return {"cut": J, "poly": J + J * (J + 1) // 2}.get(v, 0)


def periodic(nodes, seed):
    """Every PERIOD steps each mechanism compares the nominal, current and refit
    tables on the last BUFFER samples and puts the best in service; no alarms."""
    used = [n.q0.copy() for n in nodes]
    now = [n.q0 for n in nodes]
    events = [[] for _ in nodes]
    for t in range(PERIOD, T + 1, PERIOD):
        if t + 50 > T:
            break
        t0, cut = t - BUFFER, t - BUFFER // 4
        tick = time.perf_counter()
        fit = refit_many(nodes, t0, cut, seed)
        tabs = [{"current": now[k], "nominal": n.q0, "refit": fit[k]} for k, n in enumerate(nodes)]
        best = [min(tb, key=lambda v: losses(tb[v][cut:t], n.y[cut:t]).mean())
                for tb, n in zip(tabs, nodes)]
        W = [k for k in range(len(nodes)) if best[k] == "refit"]
        full = dict(zip(W, refit_many([nodes[k] for k in W], t0, t, seed))) if W else {}
        for k, n in enumerate(nodes):
            old = now[k]
            now[k] = full[k] if best[k] == "refit" else tabs[k][best[k]]
            used[k][t:] = now[k][t:]
            ev = {"alarm": t, "choice": best[k], "in_service": t,
                  "seconds": (time.perf_counter() - tick) / len(nodes)}
            end = min([c for c in (*ON, OFF, T) if c > t])
            if end - t >= 100:
                ev["change"] = float((losses(now[k][t:end], n.y[t:end])
                                      - losses(old[t:end], n.y[t:end])).mean())
            events[k].append(ev)
    return used, events


def loop(nodes, band, mon, kind, seed, joint, cus=None):
    """Run one variant.  Returns per node the table of quantiles in service and
    the list of events.  Nodes interact only when ``joint``.  Alarms of
    "CUSUM alarms" come from the CUSUM of the residuals ``cus``, restarted from
    zero after each repair."""
    if kind == "recursive":
        return [rls(n.q0, n.sd0, n.Xc, n.y, RLS) for n in nodes], [[] for _ in nodes]
    if kind == "periodic refit":
        return periodic(nodes, seed)
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng([seed, 5])
    cand = VARIANTS[kind]
    v, sig, cusum = VIEW.get(kind, "cut"), kind == "no signatures", kind == "CUSUM alarms"
    raw0 = [n.pits(n.q0, gen) for n in nodes]
    u0 = [rank(mon.sorted[:, n.i], r, rng) for n, r in zip(nodes, raw0)]
    used = [n.q0.copy() for n in nodes]
    now = [n.q0 for n in nodes]
    lay = np.cumsum([0] + [2 + edge_cols(n, v) for n in nodes])
    r_all = band.halfwidth(band.width)
    events = [[] for _ in nodes]
    mu, sd = (cus["mu"].copy(), cus["sd"].copy()) if cusum else (None, None)

    def feat(n):
        """Edge effects and their location and scale in the alarm of node n, or None."""
        if not n.idx or v == "pit":
            return None
        return (n.H, (0., 1.)) if v == "poly" else (n.C, n.stat)

    def alarm(k, start, u, c, r, level):
        """First alarm at or after ``start``, or T."""
        n = nodes[k]
        P = [pit_payoffs(u[start:])]
        f = feat(n)
        if f is not None:
            P.append(edge_payoffs(u[start:], f[0][start:], *f[1]))
        P = np.concatenate(P, 1)
        g = np.zeros(P.shape[1], int)
        w = gate_weights(g, np.arange(P.shape[1]) >= 2)
        L = mixture_log_wealth(P[None], c, r, life=LIFE)
        hit = np.nonzero(gate_log_wealth(L, g, w)[0, :, 0] >= np.log(1 / level))[0]
        return start + int(hit[0]) if len(hit) else T

    def csum(k, start):
        """First CUSUM alarm of node k at or after ``start``, or T."""
        x = (nodes[k].y - now[k][:, 3] - mu[k]) / sd[k]
        return start + cusum_first(x[start:], cus["th"], cus["c"], k)

    if cusum:
        al = [csum(k, 0) for k in range(len(nodes))]
    else:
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
            tick = time.perf_counter()
            rc = {}
            if "refit" in cand:
                rc = dict(zip(G, refit_many([nodes[k] for k in G], t0, cut, seed)))
            tabs, best = {}, {}
            for k in G:
                n = nodes[k]
                tabs[k] = {"current": now[k]}
                if "nominal" in cand:
                    tabs[k]["nominal"] = n.q0
                if "closed" in cand and n.idx:
                    tabs[k]["closed"] = n.closed(u0[k], t0, cut, n.Xc if sig else n.C)
                if "refit" in cand:
                    tabs[k]["refit"] = rc[k]
                if kind == "forced refit":
                    best[k] = "refit"
                else:
                    best[k] = min(tabs[k], key=lambda v: losses(tabs[k][v][cut:t1],
                                                                n.y[cut:t1]).mean())
            W = [k for k in G if best[k] == "refit"]
            full = dict(zip(W, refit_many([nodes[k] for k in W], t0, t1, seed))) if W else {}
            for k in G:
                n = nodes[k]
                old = now[k]
                now[k] = (n.closed(u0[k], t0, t1, n.Xc if sig else n.C) if best[k] == "closed" else
                          full[k] if best[k] == "refit" else tabs[k][best[k]])
                used[k][t1:] = now[k][t1:]
                ev = {"alarm": int(al[first]), "own": k == first, "choice": best[k],
                      "in_service": t1, "seconds": (time.perf_counter() - tick) / len(G)}
                if n.idx:
                    ev["edge"] = int(n.blame(u0[k], t0, t1,
                                             (n.Xc,) if sig else (n.C, n.X, n.G)))
                # Effect of the exchange until the system changes again.
                end = min([c for c in (*ON, OFF, T) if c > t1])
                if end - t1 >= 100:
                    ev["change"] = float((losses(now[k][t1:end], n.y[t1:end])
                                          - losses(old[t1:end], n.y[t1:end])).mean())
                events[k].append(ev)
                count[k] += 1
                t2 = t1 + RECAL
                if cusum:
                    r = nodes[k].y[t1:t2] - now[k][t1:t2, 3]
                    mu[k], sd[k] = r.mean(), r.std()
                    al[k] = csum(k, t2)
                    continue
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
    Hw = [S.roll(1000, rng) for _ in range(NFIT + NCAL)]
    H = [pay(w) for w in Hw]
    bands = {}
    for v in ("cut", "pit", "poly"):
        g, e = pay.layout(v)
        bands[v] = PayoffBand(g, gate_weights(g, e), life=LIFE).fit(pay.stack(H[:NFIT], v),
                                                                    pay.stack(H[NFIT:], v))
    cus = cusum_setup(m, cal, Hw)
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
            v = VIEW.get(kind, "cut")
            tick = time.perf_counter()
            used, ev = loop(nodes, bands[v], mon, kind, seed, kind == "all mechanisms", cus)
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
