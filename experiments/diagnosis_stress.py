"""Stress tests of edge diagnosis beyond the single 70% fault of edge_faults.py.

    python experiments/diagnosis_stress.py --kind even --seed 104 [--steps 2500] [--out results]

kinds: monotone, even, interaction (the systems of edge_faults.py).  The graph
is never learned: every model starts from the true lag-1 graph.  Fault streams
last 1000 steps and are faulty from their first step on.  Parts:

* graph: the true graph; the true graph with 4 or 8 wrong parent edges added
  at random; with 4 or 8 of its 18 parent edges removed at random (never the
  own past); and the full graph.  Each is refit from scratch and attributes
  the 18 single faults at gain 0.3 (buffer 100, three shapes).  A faulty edge
  missing from the graph stays in the list as a failure.
* strength: the true graph; single faults at gains 0.3, 0.6, 0.8; attribution
  at buffers 50 to 400, and the first number of samples (steps of 10 up to
  1000) at which the averaged confidence set holds exactly one edge.
* pairs: the true graph; both parents of one pair of a node weakened to 0.3.
  Is the top edge one of the two, are the top two the two, does the set hold
  one or both, and its size, at 100 and 400 samples.
* mask: the true graph; single faults at gain 0.3; the top edge under the cut
  shape when input j is cut in three ways: set to zero (the existing cut),
  replaced by 32 calibration values in turn (marginal), or replaced by its
  least-squares prediction from the other parents (conditional).

Writes results/stress_{kind}_seed{seed}.json and prints a summary.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cairn.diagnosis import EdgeDiagnosis, average_shapes, gradient_effects
from cairn.monitor import Monitor
from cairn.temporal import TemporalCairn, make_windows
from experiments import edge_faults as EF
from experiments.diagnosis_eval import attribute, regressors

D, M, NPAR = EF.D, EF.M, EF.NPAR
KINDS = ("monotone", "even", "interaction")
GAINS = (0.3, 0.6, 0.8)
PAIRS = tuple(itertools.combinations(range(NPAR), 2))
T_FAULT, T_HEALTHY, N_EPISODES = 1000, 2000, 20
BUFFERS = (50, 100, 200, 400)
MASKS = ("zero", "marginal", "conditional")
N_DRAWS = 32


def rollout(S, T, rng, mult=None):
    """System.rollout with the parent p of node i multiplied by mult[i, p]
    (ones by default) at every step.  The same draws in the same order, so unit
    multipliers reproduce System.rollout."""
    mult = np.ones((D, NPAR)) if mult is None else np.asarray(mult, dtype=float)
    z = np.zeros((T + 1, D))
    z[0] = rng.normal(0, .5, D)
    a, ac = np.zeros((T, M)), rng.normal(0, 1, M)
    for t in range(T):
        ac = .6 * ac + .8 * rng.normal(0, 1, M)
        a[t], v = ac, np.r_[z[t], ac]
        for i in range(D):
            x = v[S.par[i]] * mult[i]
            z[t + 1, i] = .4 * z[t, i] + S.drive(i, x) + .25 * rng.normal()
    return {"z": z, "a": a, "do_mask": np.zeros((T, D)), "regime": 0}


def true_parents(S):
    """Parents of every node as indices into range(D + M), own past excluded."""
    return [set(int(j) for j in S.par[i]) for i in range(D)]


def full_parents():
    return [set(range(D + M)) - {i} for i in range(D)]


def corrupt(parents, kind, n, rng):
    """Parents with n wrong edges added (kind "add", among the inputs that are
    not parents) or n parent edges removed (kind "drop")."""
    P = [set(p) for p in parents]
    if kind == "add":
        pool = [(i, j) for i in range(D) for j in range(D + M) if j != i and j not in P[i]]
    else:
        pool = [(i, j) for i in range(D) for j in sorted(P[i])]
    for k in rng.choice(len(pool), n, replace=False):
        i, j = pool[k]
        if kind == "add":
            P[i].add(j)
        else:
            P[i].discard(j)
    return P


def graph(parents):
    """(A, M) masks of the lag-1 graph with the given parents plus own past."""
    A, Mk = np.zeros((2, D, D), int), np.zeros((1, M, D), int)
    for i in range(D):
        A[1, i, i] = 1
        for j in parents[i]:
            if j < D:
                A[1, j, i] = 1
            else:
                Mk[0, j - D, i] = 1
    return A, Mk


def target(S, i, p):
    """Input index of parent position p of node i (lag 1 layout)."""
    j = int(S.par[i][p])
    return D + j if j < D else 2 * D + j - D


def fit(parents, tr, steps, seed):
    """Mechanisms of the given graph, trained from scratch (no structure learned)."""
    torch.manual_seed(seed)
    m = TemporalCairn(D, M, L=1, hidden=64)
    m.set_structure(*graph(parents))
    m.fit_mechanisms(tr, steps=steps, seed=seed)
    return m


def fault_streams(S, rng):
    """Every fault stream, drawn once and shared by all models: single faults at
    each gain (node-major), then both parents of each pair at gain 0.3."""
    out = []
    for g in GAINS:
        for i in range(D):
            for p in range(NPAR):
                mult = np.ones((D, NPAR))
                mult[i, p] = g
                w = make_windows([rollout(S, T_FAULT, rng, mult)], 1)
                out.append({"gain": g, "node": i, "edges": [p], "w": w})
    for i in range(D):
        for pq in PAIRS:
            mult = np.ones((D, NPAR))
            mult[i, list(pq)] = 0.3
            w = make_windows([rollout(S, T_FAULT, rng, mult)], 1)
            out.append({"gain": 0.3, "node": i, "edges": list(pq), "w": w})
    return out


def shapes(model, x, node):
    """Candidate inputs and their (N, J) effects under the cut, linear and
    gradient shapes."""
    idx, C, X, _, _ = regressors(model, x, node)
    return idx, [C, X, gradient_effects(model, x, node, idx)]


def diagnose(F, u, n):
    """Averaged log evidence and confidence set of the shapes F on the first n."""
    dgs = [EdgeDiagnosis(F[0].shape[1]).update(u[:n], f[:n]) for f in F]
    return average_shapes(dgs)


def stop_time(model, x, u, node, true_input, step=10, n_max=1000):
    """First sample count (steps of ``step`` up to ``n_max``) at which the
    averaged confidence set holds exactly one edge, and whether that edge is the
    true one; (None, None) if it never does."""
    idx, F = shapes(model, x, node)
    dgs = [EdgeDiagnosis(len(idx)) for _ in F]
    for n in range(step, min(n_max, len(u)) + 1, step):
        for dg, f in zip(dgs, F):
            dg.update(u[n - step:n], f[n - step:n])
        _, cs = average_shapes(dgs)
        if len(cs) == 1:
            return n, bool(idx[cs[0]] == true_input)
    return None, None


@torch.no_grad()
def mask_effects(model, x, node, idx, cal_xs, rng, kind):
    """(N, J) standardised effects of cutting each input j in idx on the median
    of ``node``, scaled and clipped as in edge_effects:

    zero         the standardised input set to 0 (the training mean);
    marginal     the input replaced by each of 32 standardised calibration values
                 drawn at random, and the medians averaged;
    conditional  the input replaced by its least-squares prediction from the
                 other active parents of the node, fitted on the calibration
                 inputs cal_xs (standardised, (n_cal, D)).
    """
    xs = model._std_x(torch.as_tensor(x))
    mask_in = model._mask_in(*model._eval_masks())
    q = model._mlp(xs, mask_in)[:, node]
    med, sd = q[:, 3], (q[:, 5] - q[:, 1]).abs() / 2.0 + 1e-3
    active = np.flatnonzero(mask_in[node].numpy() > 0.5)
    C = np.zeros((xs.shape[0], len(idx)))
    for c, j in enumerate(idx):
        if kind == "zero":
            mm = mask_in.clone()
            mm[node, j] = 0.0
            m_cut = model._mlp(xs, mm)[:, node, 3]
        elif kind == "marginal":
            m_cut = torch.zeros_like(med)
            for v in cal_xs[rng.integers(len(cal_xs), size=N_DRAWS), j]:
                xm = xs.clone()
                xm[:, j] = float(v)
                m_cut += model._mlp(xm, mask_in)[:, node, 3] / N_DRAWS
        else:
            others = [k for k in active if k != j]
            Z = np.c_[np.ones(len(cal_xs)), cal_xs[:, others]]
            beta = np.linalg.lstsq(Z, cal_xs[:, j], rcond=None)[0]
            pred = np.c_[np.ones(len(xs)), xs.numpy()[:, others]] @ beta
            xm = xs.clone()
            xm[:, j] = torch.as_tensor(pred, dtype=xs.dtype)
            m_cut = model._mlp(xm, mask_in)[:, node, 3]
        C[:, c] = ((med - m_cut) / sd).numpy()
    return np.clip(C, -8, 8)


def run(kind, seed, steps):
    rng = np.random.default_rng([seed, 83, KINDS.index(kind)])
    S = EF.System(kind, rng)
    tr = make_windows([rollout(S, 500, rng) for _ in range(N_EPISODES)], 1)
    cal = make_windows([rollout(S, T_HEALTHY, rng)], 1)
    streams = fault_streams(S, rng)
    singles = [s for s in streams if len(s["edges"]) == 1]
    pairs = [s for s in streams if len(s["edges"]) == 2]
    at_03 = [s for s in singles if s["gain"] == 0.3]

    true = true_parents(S)
    rng_g = np.random.default_rng([seed, 84, KINDS.index(kind)])
    graphs = {"true": true,
              "add4": corrupt(true, "add", 4, rng_g),
              "add8": corrupt(true, "add", 8, rng_g),
              "drop4": corrupt(true, "drop", 4, rng_g),
              "drop8": corrupt(true, "drop", 8, rng_g),
              "full": full_parents()}
    out = {"kind": kind, "seed": seed, "steps": steps, "graph": [], "strength": [],
           "pairs": [], "mask": []}

    # ----- graph -----
    for name, parents in graphs.items():
        m = fit(parents, tr, steps, seed)
        mon = Monitor(m, cal, seed)
        for s in at_03:
            i, p = s["node"], s["edges"][0]
            u = mon.pits(s["w"])[:, i]
            rows = attribute(m, s["w"]["x"], u, i, target(S, i, p),
                             buffers=(100,), gradient=True)
            rows = rows or [{"n": 100, "J": 0, "present": False}]
            out["graph"] += [dict(r, graph=name, node=i, edge=p) for r in rows]
        if name == "true":
            base, base_mon = m, mon

    # ----- strength -----
    m, mon = base, base_mon
    for s in singles:
        i, p = s["node"], s["edges"][0]
        tgt, x = target(S, i, p), s["w"]["x"]
        u = mon.pits(s["w"])[:, i]
        n_stop, right = stop_time(m, x, u, i, tgt)
        out["strength"].append({
            "gain": s["gain"], "node": i, "edge": p,
            "rows": attribute(m, x, u, i, tgt, buffers=BUFFERS, gradient=True),
            "stop_n": n_stop, "stop_right": right})

    # ----- pairs -----
    for s in pairs:
        i, ps = s["node"], s["edges"]
        tg = [target(S, i, p) for p in ps]
        x = s["w"]["x"]
        u = mon.pits(s["w"])[:, i]
        idx, F = shapes(m, x, i)
        for n in (100, 400):
            le, cs = diagnose(F, u, n)
            members = [idx[j] for j in cs]
            top = [idx[j] for j in np.argsort(le)[::-1][:2]]
            out["pairs"].append({
                "node": i, "edges": ps, "n": n, "J": len(idx), "size": len(cs),
                "present": [t in idx for t in tg],
                "top_one": bool(idx[int(np.argmax(le))] in tg),
                "top_two": bool(set(top) == set(tg)),
                "any": bool(any(t in members for t in tg)),
                "both": bool(all(t in members for t in tg))})

    # ----- mask -----
    cal_xs = m._std_x(cal["x"]).numpy()
    rng_m = np.random.default_rng([seed, 85, KINDS.index(kind)])
    for s in at_03:
        i, p = s["node"], s["edges"][0]
        tgt, x = target(S, i, p), s["w"]["x"]
        u = mon.pits(s["w"])[:, i]
        idx = regressors(m, x, i)[0]
        Cs = {k: mask_effects(m, x, i, idx, cal_xs, rng_m, k) for k in MASKS}
        for n in (50, 100):
            right = {k: bool(idx[EdgeDiagnosis(len(idx)).update(u[:n], Cs[k][:n]).best]
                             == tgt) for k in MASKS}
            out["mask"].append({"node": i, "edge": p, "n": n,
                                "present": bool(tgt in idx), **right})
    return out


def summary(out):
    names = list(dict.fromkeys(r["graph"] for r in out["graph"]))
    print(f"{out['kind']} seed {out['seed']} steps {out['steps']}")
    print("graph: 18 single faults at 0.3, buffer 100 (missing edges count as failures)")
    for name in names:
        R = [r for r in out["graph"] if r["graph"] == name]
        print(f"  {name:6s} present {np.mean([r['present'] for r in R]):.2f} "
              + " ".join(f"{k} {np.mean([r.get(k, False) for r in R]):.2f}"
                         for k in ("cut", "linear", "grad", "mix3", "mix3_covered")))
    print("strength: stop = first n with a one-edge confidence set (steps of 10)")
    for g in GAINS:
        S_ = [s for s in out["strength"] if s["gain"] == g]
        stopped = [s for s in S_ if s["stop_n"] is not None]
        med = np.median([s["stop_n"] for s in stopped]) if stopped else float("nan")
        top = " ".join(f"n={n} {np.mean([r['mix3'] for s in S_ for r in s['rows'] if r['n'] == n]):.2f}"
                       for n in BUFFERS)
        print(f"  gain {g}: stopped {len(stopped)}/{len(S_)}, right "
              f"{sum(s['stop_right'] for s in stopped)}/{len(stopped)}, median n {med}; "
              f"mix3 top-1 {top}")
    print("pairs: two broken parents of one node (18 streams)")
    for n in (100, 400):
        R = [r for r in out["pairs"] if r["n"] == n]
        print(f"  n={n}: top-1 in pair {np.mean([r['top_one'] for r in R]):.2f}, "
              f"top-2 is pair {np.mean([r['top_two'] for r in R]):.2f}, "
              f"set holds at least one {np.mean([r['any'] for r in R]):.2f}, "
              f"set holds both {np.mean([r['both'] for r in R]):.2f}, "
              f"set size {np.mean([r['size'] for r in R]):.2f}, "
              f"candidates J {np.mean([r['J'] for r in R]):.2f}")
    print("mask: right top-1 under the cut shape, single faults at 0.3")
    for n in (50, 100):
        R = [r for r in out["mask"] if r["n"] == n]
        print(f"  n={n}: " + " ".join(f"{k} {np.mean([r[k] for r in R]):.2f}" for k in MASKS))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=KINDS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    a = ap.parse_args()
    torch.set_num_threads(1)
    os.makedirs(a.out, exist_ok=True)
    res = run(a.kind, a.seed, a.steps)
    with open(os.path.join(a.out, f"stress_{a.kind}_seed{a.seed}.json"), "w") as f:
        json.dump(res, f)
    summary(res)
