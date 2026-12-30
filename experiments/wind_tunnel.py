"""Wind-tunnel experiment on real recordings (Causal Chambers).

Structure is learned offline on the nominal regimes of one recording.  The
model is then deployed on the *other* recording: regime-entry refit and
calibration use only its first, nominal regime, and every later regime is a
test stream (500 nominal steps, then 2,000 steps of the regime).

    python experiments/wind_tunnel.py --src single --seed 0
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
from cairn.egate_mixture import run_gate
from cairn.envs import wind_tunnel as W
from cairn.nominal_band import fit_band
from cairn.quantile import MEDIAN_IDX
from cairn.temporal import (TemporalCairn, _pinball_per_node, make_windows)
from cairn.tolerance import payoff_tolerance, tune_tolerance
from experiments.halfcheetah import cached
from experiments.recent_monitors import ctm_margin_path, gate_paths
from experiments.scoring import (aggregate, matched_scale, nominal_scale,
                                 score)

S = W.STATE
D, M = len(S), len(W.ACTION)
DIFF = [S.index(s) for s in W.DRIFTING]
PRE, POST, DELTA, EPS = 500, 2000, 0.05, 0.3
N_ENS = 4
# One nominal recording: its calibration stretch gives the spread of the
# payoff means over blocks, the tuning stretch is the single width episode.
BLOCK, FLOOR = 400, 0.02
EPSS = (0.1, 0.2, 0.3, 0.4, 0.5)
# A payoff 2u - 1 moves twice as fast as u, the scale of the CTM margin.
MARGINS = tuple(e / 2 for e in EPSS)
# Larger margins, so that the grid of the CTM is not the shorter one.  They
# are evaluated without advancing the generator of the PITs.
WIDE = (0.3, 0.35, 0.4, 0.45, 0.5)


def cut(e, a, b):
    return {"z": e["z"][a:b + 1], "a": e["a"][a:b],
            "do_mask": e["do_mask"][a:b]}


def dense(seed, L):
    torch.manual_seed(seed)
    m = TemporalCairn(D, M, L=L, diff_vars=DIFF)
    A = np.ones((L + 1, D, D), int)
    A[0] = 0
    m.set_structure(A, np.ones((L, M, D), int))
    return m


def node_loss(m, w):
    with torch.no_grad():
        q = m._mlp(m._std_x(w["x"]), m._mask_in(*m._eval_masks()))
        return _pinball_per_node(q, m._std_y(w["x"], w["y"])).mean(0).numpy()


def run(src, seed, L, steps):
    dst = {"single": "multi", "multi": "single"}[src]
    nom = [e for e in W.load(src) if not e["targets"]]
    tr, va = make_windows(nom[:-1], L), make_windows(nom[-1:], L)
    test = W.load(dst)
    e0 = test[0]
    ent = make_windows([cut(e0, 0, 5000)], L)
    cal = make_windows([cut(e0, 5000, 7400)], L)
    tune = make_windows([cut(e0, 7400, 9400)], L)
    pre = make_windows([cut(e0, 9500 - L, 9500 + PRE - 1)], L)

    def build():
        torch.manual_seed(seed)
        m = TemporalCairn(D, M, L=L, diff_vars=DIFF)
        m.fit_structure(tr, steps=steps, gamma=2e-4, seed=seed)
        m.set_structure(*m.hard_structure())
        m.prune(va, seed=seed)
        m.fit_mechanisms(tr, steps=steps, seed=seed)
        return m

    def member(k):
        f = dense(1000 * seed + k, L)
        f.fit_mechanisms(tr, steps=steps, seed=1000 * seed + k)
        return f

    tag = f"wind_{src}_L{L}_{seed}_{steps}"
    m = cached(tag, build)
    A, Mk = m.structure()
    G, Mh = W.action_graph(), Mk.max(0)
    out = {"src": src, "dst": dst, "seed": seed, "L": L,
           "A": A.tolist(), "M": Mk.tolist(),
           "val_pinball": float(node_loss(m, va).sum()),
           "action_precision": float((Mh * G).sum() / max(Mh.sum(), 1)),
           "action_recall": float((Mh * G).sum() / G.sum())}
    ens = [cached(f"{tag}_ens{k}", lambda: member(k)) for k in range(N_ENS)]
    for k, f in enumerate([m] + ens):
        f.fit_mechanisms(ent, steps=1500, lr=5e-4, reinit=False,
                         seed=seed + k)

    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)

    def cal_pits(f):
        return np.sort(f.pits(cal["x"], cal["y"], gen).numpy(), 0)

    def U(f, C, w):
        u = f.pits(w["x"], w["y"], gen).numpy()
        r = np.stack([np.searchsorted(C[:, i], u[:, i]) for i in range(D)], 1)
        return ((r + rng.random(u.shape)) / (len(C) + 1)).clip(1e-6, 1 - 1e-6)

    def raw(f, w):
        return f.pits(w["x"], w["y"], gen).numpy()

    def resid(f, w):
        with torch.no_grad():
            return (w["y"] - f.predict(w["x"])[..., MEDIAN_IDX]).numpy()

    def disagree(w):
        with torch.no_grad():
            return torch.stack([f.predict(w["x"])[..., MEDIAN_IDX]
                                for f in ens]).std(0).numpy()

    Cm, Cd = cal_pits(m), cal_pits(ens[0])
    rs = resid(m, cal)
    mu, sd = rs.mean(0), rs.std(0)

    def std_res(*ws):
        return (np.concatenate([resid(m, w) for w in ws]) - mu) / sd

    def stream(fn, w):
        return np.concatenate([fn(pre), fn(w)])

    # Thresholds of the two tuned baselines: maximum over a separate
    # nominal stretch of the deployment recording.
    h_cus = tune_cusum([std_res(tune)])
    h_ens = disagree(tune).max(0)
    n_pre = pre["x"].shape[0]

    def flat(w):
        return w["x"].reshape(len(w["x"]), -1).numpy()

    # The first D inputs are the current state, i.e. the targets.  Levels of
    # drifting variables leave the reference range by themselves.
    drop = list(range(D)) + [l * D + i for l in range(1, L + 1) for i in DIFF]
    ref_u = raw(m, cal)
    P0 = gate_paths(ref_u, raw(m, tune), flat(ent), flat(cal), flat(tune),
                    DELTA, seed, drop)
    eps_n = payoff_tolerance(len(ref_u))
    P0["cairn_exact"] = run_gate(U(m, Cm, tune), "mixture", delta=DELTA,
                                 eps=eps_n)["log_wealth"] / np.log(1 / DELTA)
    out["nominal"] = {k: nominal_scale([p]) for k, p in P0.items()}
    uc, ut = U(m, Cm, cal), U(m, Cm, tune)
    band = fit_band([uc[k:k + BLOCK] for k in
                     range(0, len(uc) - BLOCK + 1, BLOCK)], [ut], FLOOR, DELTA)
    out["band"] = {"width": band.width, "certified": band.certified,
                   "alarm_fraction": band.alarm_fraction,
                   "centre": band.centre.tolist(),
                   "halfwidth": band.halfwidth().tolist()}
    streams, paths = [], []
    for e in test[1:]:
        w = make_windows([cut(e, 0, POST + L - 1)], L)
        um, ud = stream(lambda x: U(m, Cm, x), w), \
            stream(lambda x: U(ens[0], Cd, x), w)
        rec = {"regime": e["regime"], "targets": e["targets"],
               "shifted": sorted(e["shifted"])}

        def gate(u, kind, eps):
            return run_gate(u, kind, delta=DELTA, eps=eps)["log_wealth"] \
                / np.log(1 / DELTA)

        P = {f"cairn_eps{eps}": gate(um, "mixture", eps)
             for eps in EPSS}
        P["cairn_band"] = run_gate(um, "mixture", delta=DELTA,
                                   **band.gate_kwargs())["log_wealth"] \
            / np.log(1 / DELTA)
        P["cairn_single"] = gate(um, "single", EPS)
        P["dense_gates"] = gate(ud, "mixture", EPS)
        P["cusum"] = cusum_path(std_res(pre, w), h_cus)
        P["ensemble"] = stream(disagree, w) / h_ens
        P["cairn_exact"] = gate(um, "mixture", eps_n)
        P.update(gate_paths(ref_u, stream(lambda x: raw(m, x), w),
                            flat(ent), flat(cal), stream(flat, w), DELTA, seed, drop))
        P.update({f"cctm_margin{e}": ctm_margin_path(
            ref_u, stream(lambda x: raw(m, x), w), e, DELTA) for e in MARGINS})
        state = gen.get_state()
        uw = stream(lambda x: raw(m, x), w)
        gen.set_state(state)
        P.update({f"cctm_margin{e}": ctm_margin_path(ref_u, uw, e, DELTA)
                  for e in WIDE})
        P.update({f"{k}_nominal": P[k] / c for k, c in out["nominal"].items()})
        paths.append(P)
        # One gate fed with all PITs in turn: no localization.
        g = run_gate(ud.reshape(-1, 1), "mixture", delta=DELTA, eps=EPS,
                     grid=25 * D)["alarm_time"][0]
        rec["global_alarm"] = None if g < 0 else int(g // D - n_pre)
        # Adaptation: 1,000 post-change samples, scored on a later stretch.
        if e["targets"]:
            fit = make_windows([cut(e, 0, 1000)], L)
            ev = make_windows([cut(e, 5000, 8000)], L)
            # Alarms available when the refit starts.
            al = score(P[f"cairn_eps{EPS}"][:n_pre + 1000], 1.0, n_pre,
                       e["shifted"])["alarm"]
            nodes = [i for i in range(D) if al[i] is not None]
            old = [p.detach().clone() for p in m._mech_params()]
            old_d = [p.detach().clone() for p in ens[0]._mech_params()]
            ad = {"stale": node_loss(m, ev).tolist(), "nodes": nodes}
            if nodes:
                m.fit_mechanisms(fit, steps=400, lr=1e-3, reinit=False,
                                 nodes=nodes, seed=seed)
            ad["local"] = node_loss(m, ev).tolist()
            restore(m, old)
            m.fit_mechanisms(fit, steps=400, lr=1e-3, reinit=False, seed=seed)
            ad["full"] = node_loss(m, ev).tolist()
            restore(m, old)
            ad["dense_stale"] = node_loss(ens[0], ev).tolist()
            ens[0].fit_mechanisms(fit, steps=400, lr=1e-3, reinit=False,
                                  seed=seed)
            ad["dense_full"] = node_loss(ens[0], ev).tolist()
            restore(ens[0], old_d)
            rec["adapt"] = ad
        streams.append(rec)
    # Tolerance chosen on the stretch that also sets the baselines' thresholds.
    frac = {eps: float(np.mean(run_gate(ut, "mixture", delta=DELTA, eps=eps)[
        "alarm_time"] >= 0)) for eps in EPSS}
    fracm = {e: float(np.mean((ctm_margin_path(ref_u, raw(m, tune), e, DELTA)
                               >= 1).any(0))) for e in MARGINS}
    out["eps_tuned"] = tune_tolerance(frac.get, EPSS)
    uw = raw(m, tune)
    fracm.update({e: float(np.mean((ctm_margin_path(ref_u, uw, e, DELTA)
                                    >= 1).any(0))) for e in WIDE})
    out["margin_tuned"] = tune_tolerance(fracm.get, MARGINS + WIDE)
    out["tune_alarms"] = {"eps": list(frac.items()),
                          "margin": list(fracm.items())}
    for P in paths:
        P["cctm_tuned"] = P[f"cctm_margin{out['margin_tuned']}"]
        P["cairn_tuned"] = P[f"cairn_eps{out['eps_tuned']}"]
    null = [P for P, r in zip(paths, streams) if not r["targets"]]
    out["scale"] = {k: matched_scale([P[k] for P in null]) for k in paths[0]}
    for P, r in zip(paths, streams):
        r["det"] = {k: score(P[k], 1.0, n_pre, r["shifted"]) for k in P}
        r["matched"] = {k: score(P[k], out["scale"][k], n_pre, r["shifted"])
                        for k in P}
    out["streams"] = streams
    return out


@torch.no_grad()
def restore(m, old):
    for p, o in zip(m._mech_params(), old):
        p.copy_(o)


def summary(out):
    for k in out["streams"][0]["det"]:
        a = aggregate([s["det"][k] for s in out["streams"]], D)
        b = aggregate([s["matched"][k] for s in out["streams"]], D)
        print(f"{k:14s} F1 {a['f1']:.3f} top1 {a['top1']:.2f} null "
              f"{a['null_rate']:.3f} healthy {a['healthy_rate']:.3f} delay "
              f"{a['delay']:.0f} pre {a['pre_alarms']} | matched F1 "
              f"{b['f1']:.3f} healthy {b['healthy_rate']:.3f} delay "
              f"{b['delay']:.0f}")
    g = [(s["global_alarm"], bool(s["targets"])) for s in out["streams"]]
    print("global gate: detected", sum(a is not None for a, t in g if t),
          "/", sum(t for _, t in g), " null",
          sum(a is not None for a, t in g if not t))
    A = [s["adapt"] for s in out["streams"] if "adapt" in s]
    sh = [s["shifted"] for s in out["streams"] if "adapt" in s]
    for k in ("stale", "local", "full", "dense_stale", "dense_full"):
        a = np.array([x[k] for x in A])
        mask = np.array([[i in t for i in range(D)] for t in sh])
        print(f"adapt {k:12s} shifted {a[mask].mean():.4f} "
              f"healthy {a[~mask].mean():.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", choices=["single", "multi"], default="multi")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lags", type=int, default=1)
    ap.add_argument("--steps", type=int, default=4000)
    a = ap.parse_args()
    torch.set_num_threads(1)
    res = run(a.src, a.seed, a.lags, a.steps)
    p = os.path.join(os.path.dirname(__file__), "..", "results",
                     f"wind_{a.src}_L{a.lags}_seed{a.seed}.json")
    with open(p, "w") as f:
        json.dump(res, f)
    print(a.src, "seed", a.seed, "val", round(res["val_pinball"], 4),
          "action P/R", round(res["action_precision"], 2),
          round(res["action_recall"], 2))
    summary(res)
