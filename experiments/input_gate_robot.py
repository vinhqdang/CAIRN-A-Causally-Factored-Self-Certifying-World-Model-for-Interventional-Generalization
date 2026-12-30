"""The gates of input_gate.py on HalfCheetah, with the models of halfcheetah.py.

    CAIRN_CACHE=<dir> python experiments/input_gate_robot.py --seed 1
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cairn.edge_gate import PayoffBand, gate_weights
from cairn.envs import mujoco_fault as H
from cairn.monitor import Monitor
from cairn.temporal import make_windows
from experiments.halfcheetah import PRE, build, cached
from experiments.input_gate import KINDS, STRENGTHS, Payoffs, first


def run(seed, steps):
    ep = lambda k, **kw: H.rollout(1000, seed=100_000 * (seed + 1) + k, **kw)
    win = lambda e: make_windows([e], 1)

    def make():
        va = make_windows([ep(100 + k) for k in range(5)], 1)
        return build(True, make_windows([ep(k) for k in range(60)], 1), va, seed, steps)

    m = cached(f"hc_cairn_{seed}_{steps}", make)
    cal = make_windows([ep(200 + k) for k in range(5)], 1)
    mon = Monitor(m, cal, seed)
    pay = Payoffs(m, mon, cal)
    healthy = [pay(win(ep(300 + k))) for k in range(40)]
    tests = [(None, 1.0, win(ep(2000 + k))) for k in range(20)]
    for g, keep in enumerate(STRENGTHS):
        for f in range(6):
            for r in range(2):
                tests.append((f, keep, win(ep(2100 + 100 * g + 10 * f + r, fault=f,
                                              gain=keep, start=PRE))))
    pT = [pay(w) for _, _, w in tests]
    alarms, info = {}, {}
    for v in KINDS:
        g, e = pay.layout(v)
        b = PayoffBand(g, gate_weights(g, e)).fit(pay.stack(healthy[:20], v),
                                                  pay.stack(healthy[20:], v))
        alarms[v] = [first(P) for P in b.path(pay.stack(pT, v))]
        info[v] = {"width": b.width, "certified": bool(b.certified)}
    streams = [{"node": None} if f is None else
               {"node": H.VEL[f], "input": 2 * len(H.STATE) + f, "keep": k,
                "present": 2 * len(H.STATE) + f in pay.eff[H.VEL[f]][0]}
               for f, k, _ in tests]
    return {"system": "robot", "seed": seed, "pre": PRE, "T": 1000, "methods": info,
            "streams": streams, "alarms": alarms}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2500)
    a = ap.parse_args()
    torch.set_num_threads(1)
    o = run(a.seed, a.steps)
    p = os.path.join(os.path.dirname(__file__), "..", "results",
                     f"inputgate_robot_seed{a.seed}.json")
    with open(p, "w") as f:
        json.dump(o, f)
    print("robot", a.seed, o["methods"])
