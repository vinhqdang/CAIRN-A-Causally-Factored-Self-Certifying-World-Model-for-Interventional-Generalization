"""Stopping rule of diagnosis_stress.py (the "strength" part) with the graph learned.

    python experiments/stopping_learned.py --kind even --seed 20 [--steps 2500] [--out results]

The stress test starts from the true lag-1 graph.  Here the structure is learned
from the healthy training episodes and pruned on a validation episode, as in
edge_faults.py, and the mechanisms are then refit.  The system, the training
and calibration episodes and every fault stream are drawn from the same
generator in the same order as in diagnosis_stress.py, so the data are the
same; the validation episode comes from a separate generator.  The PIT rank
jitter of the monitor is seeded as in the stress test but sees a different
model, so the PITs are not the ones of the true-graph run.

For each single fault (gains 0.3, 0.6, 0.8; every edge of every node) the
candidates are the learned parents of the node with a non-zero effect.  A fault
whose edge is not a candidate is still run through the stopping rule, and counts
as wrong.  With one candidate the set has size one from the start, and the stop
is recorded at the first n of the rule (10 samples).  With none, there is
no stop.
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
from experiments import diagnosis_stress as DS
from experiments import edge_faults as EF
from experiments.diagnosis_eval import regressors

D, M = DS.D, DS.M
FIRST_N = 10  # the first n that stop_time tries


def learn(tr, va, seed, steps):
    """Structure learned and pruned as in edge_faults.run, then mechanisms refit."""
    torch.manual_seed(seed)
    m = TemporalCairn(D, M, L=1, hidden=64)
    m.fit_structure(tr, steps=steps, gamma=2e-4, seed=seed)
    m.set_structure(*m.hard_structure())
    m.prune(va, seed=seed)
    m.fit_mechanisms(tr, steps=steps, seed=seed)
    return m


def run(kind, seed, steps):
    rng = np.random.default_rng([seed, 83, DS.KINDS.index(kind)])
    S = EF.System(kind, rng)
    tr = make_windows([DS.rollout(S, 500, rng) for _ in range(DS.N_EPISODES)], 1)
    cal = make_windows([DS.rollout(S, DS.T_HEALTHY, rng)], 1)
    streams = DS.fault_streams(S, rng)
    rng_v = np.random.default_rng([seed, 86, DS.KINDS.index(kind)])
    va = make_windows([DS.rollout(S, DS.T_HEALTHY, rng_v)], 1)
    m = learn(tr, va, seed, steps)
    mon = Monitor(m, cal, seed)
    A, Mk = m.structure()
    out = []
    for s in streams:
        if len(s["edges"]) != 1:
            continue
        i, p = s["node"], s["edges"][0]
        tgt, x = DS.target(S, i, p), s["w"]["x"]
        u = mon.pits(s["w"])[:, i]
        idx = regressors(m, x, i)[0]
        if len(idx) == 0:
            n_stop, right = None, False
        elif len(idx) == 1:
            n_stop, right = FIRST_N, bool(idx[0] == tgt)
        else:
            n_stop, right = DS.stop_time(m, x, u, i, tgt)
            right = bool(right) if n_stop is not None else False
        out.append({"gain": s["gain"], "node": i, "edge": p, "J": len(idx),
                    "present": bool(tgt in idx), "stop_n": n_stop, "right": right})
    return {"kind": kind, "seed": seed, "steps": steps, "structure": [A.tolist(), Mk.tolist()],
            "records": out}


def summary(out):
    print(f"{out['kind']} seed {out['seed']} steps {out['steps']}")
    for g in DS.GAINS:
        R = [r for r in out["records"] if r["gain"] == g]
        stopped = [r for r in R if r["stop_n"] is not None]
        sp = [r for r in stopped if r["present"]]
        med = np.median([r["stop_n"] for r in stopped]) if stopped else float("nan")
        print(f"  gain {g}: faults {len(R)}, present {sum(r['present'] for r in R)}, "
              f"stopped {len(stopped)}, right {sum(r['right'] for r in stopped)}, "
              f"stopped with edge {len(sp)}, right among those {sum(r['right'] for r in sp)}, "
              f"median n {med}, J {sorted(set(r['J'] for r in R))}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=DS.KINDS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    a = ap.parse_args()
    torch.set_num_threads(1)
    res = run(a.kind, a.seed, a.steps)
    with open(os.path.join(a.out, f"stoplearned_{a.kind}_seed{a.seed}.json"), "w") as f:
        json.dump(res, f)
    summary(res)
