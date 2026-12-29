"""State variables and their number are not given: recover them from mixed
high-dimensional observations, then learn the graph and localize shifts.

    python experiments/unknown_variables.py --seed 10

Observations are x = G z + noise with a random 64 x 8 matrix G.  Each
representation chooses its own dimension, a CAIRN model is trained on it, and
single latent mechanisms are shifted at test time.  A recovered coordinate
counts as latent i when the correlation matching assigns it to i.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cairn.envs.temporal_dbn import TemporalDBN
from cairn.monitor import Monitor
from cairn.representation import ICAOnLevels, InnovationUnmixing, PCABaseline
from cairn.temporal import TemporalCairn, make_windows
from experiments.author_code import IDOL

D, M, P = 8, 3, 64
PRE, POST, DELTA, EPS = 300, 700, 0.05, 0.3
# Chosen on seeds 4-6, which are not reported.
IDOL_CFG = dict(epochs=2)


def encode(rep, eps):
    out = []
    for e in eps:
        f = dict(e)
        f["z"] = e["z"] if rep is None else (
            rep.transform(e["x"], e["a"]) if isinstance(rep, IDOL)
            else rep.transform(e["x"]))
        # Interventions are not annotated at the level of learned variables.
        f["do_mask"] = np.zeros((len(e["a"]), f["z"].shape[1]), bool)
        out.append(f)
    return out


def run(seed, noise, obs_noise):
    env = TemporalDBN(d=D, m=M, L=1, n_lag2=0, n_contemp=0, noise=noise,
                      seed=seed)
    r = np.random.default_rng(seed)
    G = r.standard_normal((P, D))

    def obs(eps):
        for e in eps:
            e["x"] = e["z"] @ G.T + obs_noise * r.standard_normal(
                (len(e["z"]), P))
        return eps

    train = obs(env.dataset(60, 200, seed=seed + 1000))
    cal = obs(env.dataset(10, 200, seed=seed + 4000))
    test = obs(env.dataset(5, 200, seed=seed + 5000))
    streams = []
    for k in range(D + 4):
        sh = dict(nodes=[k], gain=-1.0, noise_gain=1.0, start=PRE) \
            if k < D else None
        streams.append((k if k < D else None, obs([env.rollout(
            PRE + POST, shift=sh,
            rng=np.random.default_rng(10_000 * seed + k))])))
    zt = np.concatenate([e["z"] for e in test])
    out = {"seed": seed, "noise": noise, "obs_noise": obs_noise,
           "methods": {}}
    for name, cls in (("innovation", InnovationUnmixing),
                      ("idol", lambda seed: IDOL(seed=seed, **IDOL_CFG)),
                      ("ica_levels", ICAOnLevels), ("pca", PCABaseline),
                      ("true_state", None)):
        rep = None if cls is None else cls(seed=seed).fit(
            [e["x"] for e in train], [e["a"] for e in train])
        zh = np.concatenate([e["z"] for e in encode(rep, test)])
        dh = zh.shape[1]
        C = np.abs(np.corrcoef(zh.T, zt.T)[:dh, dh:])
        ri, ci = linear_sum_assignment(-C)
        owner = {int(a): int(b) for a, b in zip(ri, ci)}
        torch.manual_seed(seed)
        m = TemporalCairn(dh, M, L=1)
        w = make_windows(encode(rep, train), 1)
        m.fit_structure(w, steps=2000, lr_struct=3e-2, seed=seed)
        m.set_structure(*m.hard_structure())
        m.fit_mechanisms(w, steps=2000, seed=seed)
        mon = Monitor(m, make_windows(encode(rep, cal), 1), seed)
        rows = []
        for node, e in streams:
            at = mon.gate(make_windows(encode(rep, e), 1), EPS, DELTA)["alarm_time"]
            got = np.flatnonzero(at >= 0).tolist()
            ids = {owner.get(i, -1 - i) for i in got if at[i] >= PRE}
            T = set() if node is None else {node}
            rows.append({"node": node, "n": len(got),
                         "f1": 2 * len(ids & T) / (len(got) + 1) if T
                         else None, "fp": len(ids - T)})
        sh = [x for x in rows if x["node"] is not None]
        nu = [x for x in rows if x["node"] is None]
        A = np.asarray(m.structure()[0])[1]
        At = np.zeros((dh, dh), int)
        for a, i in owner.items():
            for b, j in owner.items():
                At[a, b] = env.A_true[1][i, j]
        # Cross edges only: self edges are present by construction.
        off = 1 - np.eye(dh, dtype=int)
        n_true = int((env.A_true[1] * (1 - np.eye(D, dtype=int))).sum())
        A, At = A * off, At * off
        tp = int((A * At).sum())
        out["methods"][name] = {
            "d_hat": dh, "mcc": float(C[ri, ci].sum() / max(dh, D)),
            "graph_f1": 2 * tp / max(int(A.sum() + n_true), 1),
            "loc_f1": float(np.mean([x["f1"] for x in sh])),
            "n_alarms": float(np.mean([x["n"] for x in sh])),
            "null_rate": float(np.mean([x["n"] for x in nu])) / dh}
        print(seed, noise, obs_noise, name,
              {k: round(v, 3) for k, v in out["methods"][name].items()},
              flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--noise", choices=("laplace", "gaussian"),
                    default="laplace")
    ap.add_argument("--obs-noise", type=float, default=0.01)
    a = ap.parse_args()
    torch.set_num_threads(1)
    res = run(a.seed, a.noise, a.obs_noise)
    p = os.path.join(os.path.dirname(__file__), "..", "results",
                     f"unknown_{a.noise}_{a.obs_noise}_seed{a.seed}.json")
    with open(p, "w") as f:
        json.dump(res, f)
