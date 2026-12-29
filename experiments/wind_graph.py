"""Actuator edges learned on the wind-tunnel recordings, against the
published graph of the device.

Every method sees the nominal regimes of one recording at lag one and uses
the hyperparameters chosen for the first-order synthetic setting; "cairn" is
run with its synthetic setting as well.  "cairn_wind" is the graph used in
wind_tunnel.py, whose sparsity weight was set by hand on these recordings.
The published graph gives no lagged edges between sensors, so only the
actuator edges are scored.

    python experiments/wind_graph.py --src multi --seed 0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cairn import discovery as disc
from cairn import discovery_recent as recent
from cairn.envs import wind_tunnel as W
from cairn.temporal import TemporalCairn, make_windows

S = W.STATE
D, M = len(S), len(W.ACTION)
DIFF = [S.index(s) for s in W.DRIFTING]


def cairn(nom, seed, steps=4000, **kw):
    torch.manual_seed(seed)
    m = TemporalCairn(D, M, L=1, diff_vars=DIFF)
    m.fit_structure(make_windows(nom[:-1], 1), steps=steps, seed=seed, **kw)
    m.set_structure(*m.hard_structure())
    return m.prune(make_windows(nom[-1:], 1), seed=seed)


def run(src, seed):
    nom = [e for e in W.load(src) if not e["targets"]]
    G = W.action_graph().astype(int)
    with open(os.path.join(ROOT, "results", "discovery_tuning.json")) as f:
        p = {k: v["params"] for k, v in json.load(f)["first"].items()}
    methods = {
        "cairn": lambda: cairn(nom, seed, steps=3000, lr_struct=3e-2),
        "cairn_wind": lambda: cairn(nom, seed, gamma=2e-4),
        "pcmci": lambda: disc.pcmci(nom, 1, False, **p["pcmci"]),
        "varlingam": lambda: disc.varlingam(nom, 1, False, **p["varlingam"]),
        "dynotears": lambda: disc.dynotears(nom, 1, False, **p["dynotears"]),
        "granger": lambda: disc.granger_lasso(nom, 1, **p["granger_lasso"]),
        "neural_granger": lambda: disc.neural_granger(
            nom, 1, **p["neural_granger"]),
        "sc3d": lambda: recent.sc3d(nom, 1, False, **p["sc3d"]),
        "gs_svar": lambda: recent.gs_svar(nom, 1, False, **p["gs_svar"]),
        "dot": lambda: recent.dot(nom, 1, **p["dot"]),
    }
    out = {"src": src, "seed": seed, "methods": {}}
    for k, fn in methods.items():
        t = time.time()
        Mh = np.array(fn()[1]).astype(int).max(0)
        tp = int((Mh * G).sum())
        out["methods"][k] = {
            "precision": tp / max(int(Mh.sum()), 1),
            "recall": tp / int(G.sum()),
            "f1": 2 * tp / int(Mh.sum() + G.sum()), "M": Mh.tolist(),
            "seconds": time.time() - t}
        print(src, seed, k, {q: round(v, 2) for q, v in
                             out["methods"][k].items() if q != "M"},
              flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", choices=("multi", "single"), default="multi")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(1)
    res = run(a.src, a.seed)
    with open(os.path.join(ROOT, "results",
                           f"windgraph_{a.src}_seed{a.seed}.json"), "w") as f_:
        json.dump(res, f_)
