"""Silent actuator faults on HalfCheetah-v5: detection, localization and
adaptation, with and without contemporaneous edges.

    python experiments/halfcheetah.py --seed 0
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
from cairn.envs import mujoco_fault as H
from cairn.egate_mixture import run_gate
from cairn.monitor import Monitor
from cairn.nominal_band import fit_band
from cairn.quantile import MEDIAN_IDX
from cairn.temporal import TemporalCairn, _pinball_per_node, make_windows
from cairn.tolerance import payoff_tolerance, tune_tolerance
from experiments.diagnosis_eval import (_WIDTHS, attribute, episode_scale,
                                        fit_margins, gate_thresholds,
                                        repair_curve)
from experiments.recent_monitors import (ctm_margin_path, gate_paths,
                                         nominal_margins)
from experiments.scoring import (aggregate, matched_scale, nominal_scale,
                                 score)

D, M = len(H.STATE), 6
PRE, POST, DELTA = 200, 800, 0.05
EPSS = (0.1, 0.2, 0.3)
FLOOR = 0.02  # smallest half-width of a nominal band
# Positions integrate velocities, so mechanisms predict increments.
DIFF = list(range(8))


def physical_order():
    """Within a step a velocity may drive a position, never the reverse.
    This is the simulator's semi-implicit Euler integration."""
    fA = np.zeros((2, D, D), bool)
    fA[0] = True
    fA[0][8:, :8] = False
    return fA, np.zeros((1, M, D), bool)


def cached(name, make):
    """Reuse a trained model from the directory CAIRN_CACHE, if it is set."""
    root = os.environ.get("CAIRN_CACHE")
    if not root:
        return make()
    f = os.path.join(root, name + ".pt")
    if not os.path.exists(f):
        m = make()
        torch.save(m, f)
        return m
    return torch.load(f, weights_only=False)


_PHYSICAL = object()


def build(contemp, tr, va, seed, steps, forbid=_PHYSICAL):
    """Learned structure and mechanisms.  ``forbid`` is a (fA, fM) mask of
    forbidden edges; by default physical_order() when contemp, else none."""
    if forbid is _PHYSICAL:
        forbid = physical_order() if contemp else None
    torch.manual_seed(seed)
    m = TemporalCairn(D, M, L=1, contemporaneous=contemp, diff_vars=DIFF,
                      hidden=64, forbid=forbid)
    m.fit_structure(tr, steps=steps, gamma=2e-4, lr_struct=3e-2, seed=seed)
    m.set_structure(*m.hard_structure())
    m.prune(va, seed=seed)
    m.fit_mechanisms(tr, steps=2 * steps, seed=seed)
    return m


def node_loss(m, w):
    with torch.no_grad():
        q = m._mlp(m._std_x(w["x"]), m._mask_in(*m._eval_masks()))
        return _pinball_per_node(q, m._std_y(w["x"], w["y"])).mean(0).numpy()


def run(seed, steps):
    ep = lambda k, **kw: H.rollout(1000, seed=100_000 * (seed + 1) + k, **kw)
    train = [ep(k) for k in range(60)]
    va = make_windows([ep(100 + k) for k in range(5)], 1)
    cal_eps = [ep(200 + k) for k in range(5)]
    ca = make_windows(cal_eps, 1)
    tu = [ep(300 + k) for k in range(40)]
    tr = make_windows(train, 1)
    models = {"cairn": cached(f"hc_cairn_{seed}_{steps}", lambda: build(
                  True, tr, va, seed, steps)),
              "cairn_lagged_only": cached(f"hc_lagged_{seed}_{steps}",
                                          lambda: build(False, tr, va, seed,
                                                        steps))}

    def full_graph():
        torch.manual_seed(seed)
        de = TemporalCairn(D, M, L=1, diff_vars=DIFF, hidden=64)
        A = np.ones((2, D, D), int)
        A[0] = 0
        de.set_structure(A, np.ones((1, M, D), int))
        de.fit_mechanisms(tr, steps=2 * steps, seed=seed)
        return de

    de = models["dense_gates"] = cached(f"hc_full_{seed}_{steps}", full_graph)

    streams = [(None, ep(400 + k)) for k in range(6)]
    for f in range(6):
        for r in range(2):
            streams.append((f, ep(500 + 10 * f + r, fault=f, gain=0.3,
                                  start=PRE)))
    out = {"seed": seed, "streams": [], "adapt": [], "val": {}}
    cal = {}
    for k, m in models.items():
        out["val"][k] = node_loss(m, va).tolist()
        cal[k] = Monitor(m, ca, seed)
    m0 = models["cairn"]

    def res(w):
        with torch.no_grad():
            return (w["y"] - m0.predict(w["x"])[..., MEDIAN_IDX]).numpy()

    r = res(ca)
    mu, sd = r.mean(0), r.std(0)

    def std_res(e):
        return (res(make_windows([e], 1)) - mu) / sd

    # Per-gate threshold at the same level as the e-gates.
    tuned = tune_cusum([std_res(e) for e in tu], 1 - DELTA)
    ref_u = cal["cairn"]._raw(ca)
    eps_n = payoff_tolerance(len(ref_u))
    tw = [make_windows([e], 1) for e in tu]

    def tests(w):
        # The first D inputs are the current state, i.e. the targets.
        P = gate_paths(ref_u, cal["cairn"]._raw(w), tr["x"].numpy(),
                       ca["x"].numpy(), w["x"].numpy(), DELTA, seed, range(D))
        P["cairn|exact"] = cal["cairn"].gate(w, eps_n, DELTA)["log_wealth"] \
            / np.log(1 / DELTA)
        return P

    T0 = [tests(w) for w in tw]
    out["nominal"] = {k: nominal_scale([P[k] for P in T0]) for k in T0[0]}
    # Bands: centre and spread from 20 of these episodes, width from the rest.
    ut = [cal["cairn"].pits(w) for w in tw]
    band = fit_band(ut[:20], ut[20:], FLOOR, DELTA)
    out["band"] = {"width": band.width, "certified": band.certified,
                   "alarm_fraction": band.alarm_fraction,
                   "centre": band.centre.tolist(),
                   "halfwidth": band.halfwidth().tolist()}
    # The same episode-level rule applied to the threshold of the others.
    T1 = [dict(P, cusum=cusum_path(std_res(e), tuned))
          for P, e in zip(T0, tu)]
    for P, u in zip(T1, ut):
        for eps in EPSS:
            P[f"cairn|{eps}"] = run_gate(u, "mixture", delta=DELTA, eps=eps)[
                "log_wealth"] / np.log(1 / DELTA)
    # A threshold per gate, by the procedure that gives the bands.
    out["gate"], gate_c = {}, {}
    for k in T1[0]:
        gate_c[k], z, ok = gate_thresholds([P[k] for P in T1[:20]],
                                           [P[k] for P in T1[20:]])
        out["gate"][k] = {"width": z, "certified": ok}
    # The bands' idea inside conditional CTM: one margin per score.
    rt = [cal["cairn"]._raw(w) for w in tw]
    ctm = lambda u, e: ctm_margin_path(ref_u, u, e, DELTA)
    margin, z, ok = fit_margins(ctm, nominal_margins(ref_u, rt[:20]), rt[20:],
                                _WIDTHS)
    out["ctm_margin"] = {"width": z, "certified": ok,
                         "margin": margin.tolist()}
    out["episode"] = {k: episode_scale([P[k] for P in T1])[0] for k in T1[0]}
    paths = []
    for f, e in streams:
        w = make_windows([e], 1)
        rec = {"fault": f, "tgt": [] if f is None else [H.VEL[f]]}
        P = {f"{k}|{eps}": cal[k].gate(w, eps, DELTA)["log_wealth"]
             / np.log(1 / DELTA) for k in models for eps in EPSS}
        P.update(tests(w))
        P.update({f"{k}_nominal": P[k] / c for k, c in out["nominal"].items()})
        P["cusum"] = cusum_path(std_res(e), tuned)
        P.update({f"{k}_episode": P[k] / c
                  for k, c in out["episode"].items()})
        P.update({f"{k}_gate": P[k] / c for k, c in gate_c.items()})
        P["cctm_margin"] = ctm(cal["cairn"]._raw(w), margin)
        u = cal["cairn"].pits(w)
        for z in (2., 4., 8., 16.):
            P[f"band|{z:g}"] = run_gate(
                u, "mixture", delta=DELTA, centre=band.centre,
                eps=band.halfwidth(z))["log_wealth"] / np.log(1 / DELTA)
        P["band"] = run_gate(u, "mixture", delta=DELTA, **band.gate_kwargs())[
            "log_wealth"] / np.log(1 / DELTA)
        if f is not None:
            # Attribution starts with the first sample after the alarm.
            i = H.VEL[f]
            hit = np.nonzero(P["band"][:, i] >= 1)[0]
            t0 = int(hit[0]) + 1 if len(hit) else None
            rec["alarm"] = t0
            rec["attribution"] = [] if t0 is None or t0 <= PRE else attribute(
                m0, w["x"][t0:], u[t0:, i], i, 2 * D + f)
            # The whole chain: the first gate that alarms is diagnosed.  A
            # false or missing alarm counts as a failure.
            al = np.where((P["band"] >= 1).any(0),
                          (P["band"] >= 1).argmax(0), 10 ** 9)
            i1, t1 = int(al.argmin()), int(al.min()) + 1
            rec["chain"] = {"gate": i1, "alarm": t1, "rows": []}
            if PRE < t1 < len(u) - 10:
                rec["chain"]["rows"] = [
                    dict(r, **{k: r[k] and i1 == i for k in
                               ("cut", "linear", "ols", "cut_covered")})
                    for r in attribute(m0, w["x"][t1:], u[t1:, i1], i1,
                                       2 * D + f)]
        paths.append(P)
        out["streams"].append(rec)
    # Tolerance chosen on the episodes that also set the CUSUM thresholds.
    out["eps_tuned"] = tune_tolerance(lambda eps: float(np.mean(
        [cal["cairn"].gate(w, eps, DELTA)["alarm_time"] >= 0 for w in tw])),
        EPSS)
    for P in paths:
        P["cairn|tuned"] = P[f"cairn|{out['eps_tuned']}"]
    null = [P for P, r in zip(paths, out["streams"]) if not r["tgt"]]
    out["scale"] = {k: matched_scale([P[k] for P in null]) for k in paths[0]}
    for P, rec in zip(paths, out["streams"]):
        rec["det"] = {k: score(P[k], 1.0, PRE, rec["tgt"]) for k in P}
        rec["matched"] = {k: score(P[k], out["scale"][k], PRE,
                                   rec["tgt"]) for k in P}

    # Localized refit against full fine-tuning after a fault.
    for f in range(6):
        fit = make_windows([ep(700 + f, fault=f, gain=0.3)], 1)
        ev = make_windows([ep(800 + 10 * f + r, fault=f, gain=0.3)
                           for r in range(3)], 1)
        node = H.VEL[f]
        row = {"fault": f, "stale": node_loss(m0, ev).tolist()}
        for name, m, nodes in (("local", m0, [node]), ("full", m0, None),
                               ("dense_full", de, None)):
            old = [p.detach().clone() for p in m._mech_params()]
            if name == "dense_full":
                row["dense_stale"] = node_loss(m, ev).tolist()
            m.fit_mechanisms(fit, steps=400, lr=1e-3, reinit=False,
                             nodes=nodes, seed=seed)
            row[name] = node_loss(m, ev).tolist()
            with torch.no_grad():
                for p, o in zip(m._mech_params(), old):
                    p.copy_(o)
        row["repair"] = repair_curve(m0, fit, ev,
                                     cal["cairn"].pits(fit)[:, node], node,
                                     seed)
        out["adapt"].append(row)
    return out


def add_gain_repair(path, seed, steps):
    """Closed-form repairs only: recompute them for the stored rows, check that
    every key already stored agrees, and add the repair by the gain search."""
    with open(path) as fh:
        old = json.load(fh)
    if old["seed"] != seed or len(old["adapt"]) != 6:
        sys.exit(f"{path}: unexpected contents; not written")
    ep = lambda k, **kw: H.rollout(1000, seed=100_000 * (seed + 1) + k, **kw)
    tr = make_windows([ep(k) for k in range(60)], 1)
    va = make_windows([ep(100 + k) for k in range(5)], 1)
    ca = make_windows([ep(200 + k) for k in range(5)], 1)
    m0 = cached(f"hc_cairn_{seed}_{steps}",
                lambda: build(True, tr, va, seed, steps))
    mon = Monitor(m0, ca, seed)
    # Bring both random streams of the monitor to their state in run():
    # scores of the calibration set, two scores and one gate per tuning
    # episode, the bands (40), the margins (40), the 18 streams (seven scores,
    # five of them recalibrated), and one pass per tolerance tried.
    w = make_windows([ep(300)], 1)
    tried = EPSS.index(old["eps_tuned"]) + 1
    mon._raw(ca)
    for _ in range(40 * 2 + 40 + 40 + 18 * 7 + 40 * tried):
        mon._raw(w)
    mon.rng.random((40 + 40 + 18 * 5 + 40 * tried, *w["y"].shape))
    for row in old["adapt"]:
        f = row["fault"]
        fit = make_windows([ep(700 + f, fault=f, gain=0.3)], 1)
        ev = make_windows([ep(800 + 10 * f + r, fault=f, gain=0.3)
                           for r in range(3)], 1)
        new = repair_curve(m0, fit, ev, mon.pits(fit)[:, H.VEL[f]], H.VEL[f],
                           seed, refit=False)
        bad = [k for k, v in new.items()
               if k != "gain" and row["repair"][k] != v]
        if bad:
            sys.exit(f"{path}: fault {f} differs in {bad}; not written")
        row["repair"]["gain"] = new["gain"]
    with open(path, "w") as fh:
        json.dump(old, fh)
    print(f"{path}: all stored closed-form repairs agree; wrote gain")


def summary(o):
    for k in o["streams"][0]["det"]:
        a = aggregate([s["det"][k] for s in o["streams"]], D)
        b = aggregate([s["matched"][k] for s in o["streams"]], D)
        print(f"{k:24s} F1 {a['f1']:.2f} top1 {a['top1']:.2f} rec "
              f"{a['recall']:.2f} delay {a['delay']:.0f} null "
              f"{a['null_rate']:.3f} | matched F1 {b['f1']:.2f} delay "
              f"{b['delay']:.0f}")
    print("band width", o["band"]["width"], "certified",
          o["band"]["certified"])
    null = [s for s in o["streams"] if not s["tgt"]]
    for k in o["streams"][0]["det"]:
        print(f"{k:24s} null episodes with an alarm "
              f"{np.mean([s['det'][k]['fp'] > 0 for s in null]):.2f}")
    for n in (50, 100, 200, 400):
        R = [r for s in o["streams"] for r in s.get("attribution", [])
             if r["n"] == n]
        if R:
            print(n, len(R), {k: round(float(np.mean([r[k] for r in R])), 2)
                              for k in ("cut", "linear", "ols", "cut_covered",
                                        "cut_size", "J")})
    for k in ("cut", "linear", "noedge", "refit", "select", "gain"):
        print("repair", k, np.mean([a["repair"][k] for a in o["adapt"]],
                                   0).round(4))
    for k in ("stale", "local", "full", "dense_stale", "dense_full"):
        a = np.array([x[k] for x in o["adapt"]])
        mask = np.zeros_like(a, bool)
        for r, x in enumerate(o["adapt"]):
            mask[r, H.VEL[x["fault"]]] = True
        print(f"adapt {k:12s} faulty {a[mask].mean():.4f} "
              f"healthy {a[~mask].mean():.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--gain-repair", action="store_true",
                    help="only add the repair by the gain search to the "
                         "stored results of this seed")
    a = ap.parse_args()
    torch.set_num_threads(1)
    p = os.path.join(os.path.dirname(__file__), "..", "results",
                     f"halfcheetah_seed{a.seed}.json")
    if a.gain_repair:
        add_gain_repair(p, a.seed, a.steps)
        sys.exit()
    res_ = run(a.seed, a.steps)
    with open(p, "w") as f_:
        json.dump(res_, f_)
    summary(res_)
