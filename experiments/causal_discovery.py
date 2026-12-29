"""Structure learning against established causal-discovery methods, and the
effect of graph errors on shift localization.

Settings: ``first`` (lag 1 only), ``rich`` (lag 2 and contemporaneous edges,
Gaussian noise), ``rich_laplace`` (same with Laplace noise).  Every method
gets the same episodes.  Each estimated graph is then plugged into the same
mechanism class, refit on the same nominal data, and monitored by the same
gates while single mechanisms shift.

    python experiments/causal_discovery.py --setting rich --seed 10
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

from cairn import discovery as disc
from cairn import discovery_recent as recent
from cairn.egate_mixture import run_gate
from cairn.envs.temporal_dbn import TemporalDBN
from cairn.temporal import TemporalCairn, make_windows, structure_metrics
from experiments.scoring import aggregate, score

D, M = 8, 3
SET = {"first": dict(L=1, n_contemp=0, noise="gaussian"),
       "rich": dict(L=2, n_contemp=4, noise="gaussian"),
       "rich_laplace": dict(L=2, n_contemp=4, noise="laplace")}
DELTA, EPS, PRE, POST = 0.05, 0.3, 300, 700


def cairn_graph(eps, val, L, contemp, seed):
    torch.manual_seed(seed)
    m = TemporalCairn(D, M, L=L, contemporaneous=contemp)
    w = make_windows(eps, L)
    m.fit_structure(w, steps=3000, lr_struct=3e-2, seed=seed)
    m.set_structure(*m.hard_structure())
    m.fit_mechanisms(w, steps=2000, seed=seed)
    return m.prune(make_windows(val, L), seed=seed)


def localize(env, A, Mk, nominal, cal, streams, seed):
    """Fit mechanisms on graph (A, Mk) and monitor shifted streams."""
    L = A.shape[0] - 1
    torch.manual_seed(seed)
    m = TemporalCairn(D, M, L=L, contemporaneous=bool(A[0].any()))
    m.set_structure(A, Mk)
    m.fit_mechanisms(make_windows(nominal, L), steps=3000, seed=seed)
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    wc = make_windows(cal, L)
    C = np.sort(m.pits(wc["x"], wc["y"], gen).numpy(), 0)
    out = []
    for node, e in streams:
        w = make_windows([e], L)
        u = m.pits(w["x"], w["y"], gen).numpy()
        r = np.stack([np.searchsorted(C[:, i], u[:, i]) for i in range(D)], 1)
        u = ((r + rng.random(u.shape)) / (len(C) + 1)).clip(1e-6, 1 - 1e-6)
        g = run_gate(u, "mixture", delta=DELTA, eps=EPS)
        P = g["log_wealth"] / np.log(1 / DELTA)
        out.append(score(P, 1.0, PRE - (L - 1),
                         [] if node is None else [node]))
    r = aggregate(out, D)
    r["streams"] = out
    return r


def corrupt(A, Mk, add, drop, rng):
    """Add or delete true cross edges (lagged, contemporaneous or action)."""
    A, Mk = A.copy(), Mk.copy()
    on = [("A", *ix) for ix in np.argwhere(A)
          if not (ix[0] == 1 and ix[1] == ix[2])] \
        + [("M", *ix) for ix in np.argwhere(Mk)]
    off = [("A", *ix) for ix in np.argwhere(A == 0) if ix[0] > 0] \
        + [("M", *ix) for ix in np.argwhere(Mk == 0)]
    for pool, k, v in ((on, drop, 0), (off, add, 1)):
        for t in rng.permutation(len(pool))[:k]:
            w, *ix = pool[t]
            (A if w == "A" else Mk)[tuple(ix)] = v
    return A, Mk


def run(setting, seed, only_corrupt=False):
    cfg = SET[setting]
    L, con = cfg["L"], cfg["n_contemp"] > 0
    env = TemporalDBN(d=D, m=M, n_lag2=1 if L > 1 else 0, seed=seed, **cfg)
    data = env.dataset(40, 100, p_do=0.1, seed=seed + 1000)
    nominal = env.dataset(20, 400, seed=seed + 3000)
    cal = env.dataset(5, 400, seed=seed + 4000)
    streams = []
    for k in range(D + 4):
        node = k if k < D else None
        sh = None if node is None else dict(nodes=[node], gain=-1.0,
                                            noise_gain=1.0, start=PRE)
        streams.append((node, env.rollout(
            PRE + POST, shift=sh,
            rng=np.random.default_rng(10_000 * seed + k))))
    At, Mt = env.A_true, env.M_true
    out = {"setting": setting, "seed": seed, "methods": {}, "corrupt": []}

    def loc(A, Mk):
        return localize(env, A, Mk, nominal, cal, streams, seed)

    if only_corrupt:
        rng = np.random.default_rng(seed)
        for kind in ("drop", "add"):
            for k in (2, 4, 8):
                r = loc(*corrupt(At, Mt, k if kind == "add" else 0,
                                 k if kind == "drop" else 0, rng))
                r.pop("streams")
                out["corrupt"].append({"kind": kind, "k": k, **r})
        r = loc(At, Mt)
        r.pop("streams")
        out["corrupt"].append({"kind": "none", "k": 0, **r})
        return out

    # Chosen on separate seeds by experiments/tune_baselines.py.
    with open(os.path.join(os.path.dirname(__file__), "..", "results",
                           "discovery_tuning.json")) as f:
        tuned = {k: v["params"] for k, v in json.load(f)[setting].items()}
    methods = {
        "cairn": lambda: cairn_graph(data[:32], data[32:], L, con, seed),
        "pcmci": lambda: disc.pcmci(data, L, con, **tuned["pcmci"]),
        "varlingam": lambda: disc.varlingam(data, L, con, **tuned["varlingam"]),
        "dynotears": lambda: disc.dynotears(data, L, con, **tuned["dynotears"]),
        "granger": lambda: disc.granger_lasso(
            data, L, **tuned["granger_lasso"]),
        "neural_granger": lambda: disc.neural_granger(
            data, L, **tuned["neural_granger"]),
        "sc3d": lambda: recent.sc3d(data, L, con, **tuned["sc3d"]),
        "gs_svar": lambda: recent.gs_svar(data, L, con, **tuned["gs_svar"]),
        "dot": lambda: recent.dot(data, L, **tuned["dot"]),
        "oracle": lambda: (At, Mt),
        "full": lambda: (np.concatenate(
            [np.zeros((1, D, D), int), np.ones((L, D, D), int)]),
            np.ones((L, M, D), int)),
    }
    if con:
        methods["cairn_lagged_only"] = \
            lambda: cairn_graph(data[:32], data[32:], L, False, seed)
        methods["cairn_first_order"] = \
            lambda: cairn_graph(data[:32], data[32:], 1, False, seed)
    for name, fn in methods.items():
        t = time.time()
        A, Mk = fn()[:2]
        dt = time.time() - t
        A, Mk = np.array(A).astype(int), np.array(Mk).astype(int)
        r = loc(A, Mk)
        out["methods"][name] = {
            "seconds": dt, "graph": structure_metrics(A, Mk, At, Mt),
            "loc": r, "A": A.tolist(), "M": Mk.tolist()}
        g = out["methods"][name]["graph"]
        print(f"{setting} {seed} {name:18s} lag {g['lagged']['f1']:.2f} "
              f"con {g['contemp']['f1']:.2f} act {g['action']['f1']:.2f} "
              f"sum {g['summary']['f1']:.2f} | loc F1 {r['f1']:.2f} "
              f"rec {r['recall']:.2f} FPh {r['healthy_rate']:.3f} "
              f"FPnull {r['null_rate']:.3f} ({dt:.0f}s)", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", choices=list(SET), default="rich")
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--corrupt", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(1)
    res = run(a.setting, a.seed, a.corrupt)
    tag = "corrupt" if a.corrupt else "discovery"
    p = os.path.join(os.path.dirname(__file__), "..", "results",
                     f"{tag}_{a.setting}_seed{a.seed}.json")
    with open(p, "w") as f:
        json.dump(res, f)
    for c in res["corrupt"]:
        print(a.setting, a.seed, c["kind"], c["k"], "F1 %.2f FPh %.3f" % (c["f1"], c["healthy_rate"]))
