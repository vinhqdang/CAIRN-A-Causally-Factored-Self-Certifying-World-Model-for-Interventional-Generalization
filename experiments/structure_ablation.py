"""Structure ablation on HalfCheetah: which learned structure the detector
needs, and whether a single shared network does as well as per-node mechanisms.

Models: "cairn" (learned structure), "lagged" (no within-step edges), "full"
(dense graph), "ordered" (all lagged and action edges plus the within-step
edges allowed by physical_order() that agree with the topological order of
the learned within-step graph), "joint" (one shared network, JointModel), and
"shared" (one shared network conditioned on the node and on its masks,
SharedModel, with the structure of "ordered").
Streams: 6 healthy, 12 faults at gain 0.3 and 12 faults at gain 0.6.

    OMP_NUM_THREADS=1 CAIRN_CACHE=... python experiments/structure_ablation.py --seed 1 --steps 2500
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cairn.envs import mujoco_fault as H
from cairn.egate_mixture import run_gate
from cairn.joint import JointModel, SharedModel
from cairn.monitor import Monitor
from cairn.nominal_band import fit_band
from cairn.temporal import TemporalCairn, _topo_order, make_windows
from experiments.diagnosis_eval import (_WIDTHS, attribute, episode_scale,
                                        fit_margins)
from experiments.halfcheetah import (D, DIFF, DELTA, FLOOR, M, PRE, build,
                                     cached, node_loss, physical_order)
from experiments.recent_monitors import ctm_margin_path, nominal_margins
from experiments.scoring import aggregate, score

EPS = 0.2
GAINS = (0.3, 0.6)


def full_graph(tr, seed, steps):
    """Dense lagged and action graph (as the "full" model of halfcheetah.run)."""
    torch.manual_seed(seed)
    de = TemporalCairn(D, M, L=1, diff_vars=DIFF, hidden=64)
    A = np.ones((2, D, D), int)
    A[0] = 0
    de.set_structure(A, np.ones((1, M, D), int))
    de.fit_mechanisms(tr, steps=2 * steps, seed=seed)
    return de


def ordered(cairn, tr, seed, steps):
    """Lagged and action edges all allowed; within-step edges j -> i only if
    physical_order() allows them and j precedes i in the topological order of
    the within-step graph learned by ``cairn``."""
    torch.manual_seed(seed)
    m = TemporalCairn(D, M, L=1, contemporaneous=True, diff_vars=DIFF, hidden=64,
                      forbid=physical_order())
    pos = np.empty(D, int)
    pos[_topo_order(cairn.structure()[0][0])] = np.arange(D)
    fA, _ = physical_order()
    A = np.ones((2, D, D), int)
    A[0] = (pos[:, None] < pos[None, :]) & ~fA[0]
    m.set_structure(A, np.ones((1, M, D), int))
    m.fit_mechanisms(tr, steps=2 * steps, seed=seed)
    return m


def joint(tr, seed, steps):
    torch.manual_seed(seed)
    m = JointModel(D, M, L=1, diff_vars=DIFF)
    m.fit_mechanisms(tr, steps=2 * steps, seed=seed)
    return m


def shared(ord_model, tr, seed, steps):
    """SharedModel with the structure of ``ordered``: all nodes share one
    network, each node sees only its own admitted inputs."""
    torch.manual_seed(seed)
    m = SharedModel(D, M, L=1, diff_vars=DIFF, contemporaneous=True,
                    forbid=physical_order())
    m.set_structure(*ord_model.structure())
    m.fit_mechanisms(tr, steps=2 * steps, seed=seed)
    return m


def run(seed, steps):
    ep = lambda k, **kw: H.rollout(1000, seed=100_000 * (seed + 1) + k, **kw)
    train = [ep(k) for k in range(60)]
    va = make_windows([ep(100 + k) for k in range(5)], 1)
    ca = make_windows([ep(200 + k) for k in range(5)], 1)
    tw = [make_windows([ep(300 + k)], 1) for k in range(40)]
    tr = make_windows(train, 1)

    cairn = cached(f"hc_cairn_{seed}_{steps}", lambda: build(
        True, tr, va, seed, steps))
    models = {"cairn": cairn,
              "lagged": cached(f"hc_lagged_{seed}_{steps}", lambda: build(
                  False, tr, va, seed, steps)),
              "full": cached(f"hc_full_{seed}_{steps}", lambda: full_graph(
                  tr, seed, steps)),
              "ordered": cached(f"hc_ordered_{seed}_{steps}", lambda: ordered(
                  cairn, tr, seed, steps)),
              "joint": cached(f"hc_joint_{seed}_{steps}", lambda: joint(
                  tr, seed, steps))}
    models["shared"] = cached(f"hc_shared_{seed}_{steps}", lambda: shared(
        models["ordered"], tr, seed, steps))

    streams = [(None, None, ep(400 + k)) for k in range(6)]
    streams += [(f, 0.3, ep(500 + 10 * f + r, fault=f, gain=0.3, start=PRE))
                for f in range(6) for r in range(2)]
    streams += [(f, 0.6, ep(900 + 10 * f + r, fault=f, gain=0.6, start=PRE))
                for f in range(6) for r in range(2)]
    W = [make_windows([e], 1) for _, _, e in streams]
    tgt = [[] if f is None else [H.VEL[f]] for f, _, _ in streams]
    det = [{} for _ in streams]
    chain = [None] * len(streams)
    out = {"seed": seed, "steps": steps, "models": {}}

    for name, model in models.items():
        out["models"][name] = {"val": node_loss(model, va).tolist()}
        mon = Monitor(model, ca, seed)
        if name == "cairn":
            ref_u = mon._raw(ca)
            rt = [mon._raw(w) for w in tw]
            ctm = lambda u, e: ctm_margin_path(ref_u, u, e, DELTA)
            margin, z, ok = fit_margins(ctm, nominal_margins(ref_u, rt[:20]),
                                        rt[20:], _WIDTHS)
            plain = [ctm_margin_path(ref_u, r, None, DELTA) for r in rt]
            thr, thr_ok = episode_scale(plain)
            out["cctm"] = {"margin": margin.tolist(), "width": z,
                           "certified": ok, "episode": thr,
                           "episode_certified": thr_ok}
        ut = [mon.pits(w) for w in tw]
        band = fit_band(ut[:20], ut[20:], FLOOR, DELTA)
        out["models"][name]["band"] = {
            "width": band.width, "certified": band.certified,
            "alarm_fraction": band.alarm_fraction,
            "centre": band.centre.tolist(), "halfwidth": band.halfwidth().tolist()}
        for j, ((f, _, e), w) in enumerate(zip(streams, W)):
            P = {}
            if name == "cairn":
                raw = mon._raw(w)
                P["cctm_margin"] = ctm(raw, margin)
                P["cctm_episode"] = ctm_margin_path(ref_u, raw, None, DELTA) / thr
            u = mon.pits(w)
            P[f"{name}_band"] = run_gate(u, "mixture", delta=DELTA,
                                         **band.gate_kwargs())["log_wealth"] \
                / np.log(1 / DELTA)
            P[f"{name}_eps{EPS}"] = run_gate(u, "mixture", delta=DELTA,
                                             eps=EPS)["log_wealth"] \
                / np.log(1 / DELTA)
            for k, p in P.items():
                det[j][k] = score(p, 1.0, PRE, tgt[j])
            if name == "cairn" and f is not None:
                # The whole chain: the first gate that alarms is diagnosed.  A
                # false or missing alarm counts as a failure.
                Pb = P[f"{name}_band"] >= 1
                al = np.where(Pb.any(0), Pb.argmax(0), 10 ** 9)
                i1, t1 = int(al.argmin()), int(al.min()) + 1
                rec = {"gate": i1, "alarm": t1 if t1 <= len(u) else None,
                       "rows": []}
                i = H.VEL[f]
                if PRE < t1 < len(u) - 10:
                    rec["rows"] = [
                        dict(r, **{k: r[k] and i1 == i for k, v in r.items()
                                   if isinstance(v, bool) and k != "present"})
                        for r in attribute(cairn, w["x"][t1:], u[t1:, i1], i1,
                                           2 * D + f)]
                chain[j] = rec
    out["streams"] = [{"fault": f, "gain": g, "tgt": tgt[j], "det": det[j],
                       "chain": chain[j]}
                      for j, (f, g, _) in enumerate(streams)]
    return out


def summary(out):
    S = out["streams"]
    healthy = [s for s in S if s["fault"] is None]
    for name, mo in out["models"].items():
        print(f"{name:8s} val pinball {np.mean(mo['val']):.4f} band width "
              f"{mo['band']['width']} certified {mo['band']['certified']}")
    print("cctm margin width", out["cctm"]["width"], "certified",
          out["cctm"]["certified"], "episode threshold",
          round(out["cctm"]["episode"], 3))
    for g in GAINS:
        group = healthy + [s for s in S if s["gain"] == g]
        print(f"--- gain {g}: {len(group)} streams ({len(healthy)} healthy)")
        for k in group[0]["det"]:
            a = aggregate([s["det"][k] for s in group], D)
            h = np.mean([s["det"][k]["fp"] > 0 for s in healthy])
            print(f"{k:16s} F1 {a['f1']:.2f} top1 {a['top1']:.2f} rec "
                  f"{a['recall']:.2f} delay {a['delay']:.0f} null "
                  f"{a['null_rate']:.3f} healthy-rate {a['healthy_rate']:.3f} "
                  f"| healthy episodes with alarm {h:.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2500)
    a = ap.parse_args()
    torch.set_num_threads(1)
    res = run(a.seed, a.steps)
    p = os.path.join(os.path.dirname(__file__), "..", "results",
                     f"hcstruct_seed{a.seed}.json")
    with open(p, "w") as f_:
        json.dump(res, f_)
    summary(res)
