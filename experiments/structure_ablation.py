"""Structure ablation on HalfCheetah: which learned structure the detector
needs, and whether a single shared network does as well as per-node mechanisms.

Models: "cairn" (learned structure), "lagged" (no within-step edges), "full"
(dense graph), "ordered" (all lagged and action edges plus the within-step
edges allowed by physical_order() that agree with the topological order of
the learned within-step graph), "joint" (one shared network, JointModel), and
"shared" (one shared network conditioned on the node and on its masks,
SharedModel, with the structure of "ordered").

Within-step ablations, run with --extra and merged into the same results
file: "own" (all lagged and action edges, within-step edges only from velocity
i + 9 to position i), "oneway" (learned, position -> velocity forbidden within
a step) and "free" (learned, nothing forbidden within a step).
Streams: 6 healthy, 12 faults at gain 0.3 and 12 faults at gain 0.6.

    OMP_NUM_THREADS=1 CAIRN_CACHE=... python experiments/structure_ablation.py --seed 1 --steps 2500
    OMP_NUM_THREADS=1 CAIRN_CACHE=... python experiments/structure_ablation.py --seed 1 --steps 2500 --extra
    OMP_NUM_THREADS=1 CAIRN_CACHE=... python experiments/structure_ablation.py --seed 6 --steps 2500 --chain-only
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
EXTRA = ("own", "oneway", "free")
LEARNED_EXTRA = ("oneway", "free")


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


def own_within():
    """Within-step edges of "own": velocity i + 9 drives position i, 0 <= i < 8."""
    A0 = np.zeros((D, D), bool)
    for i in range(8):
        A0[i + 9, i] = True
    return A0


def oneway_forbid():
    """Forbidden edges of "oneway": within a step no position (0..7) drives a
    velocity (8..16).  Every other within-step edge is allowed."""
    fA = np.zeros((2, D, D), bool)
    fA[0][:8, 8:] = True
    return fA, np.zeros((1, M, D), bool)


def own(tr, seed, steps):
    """All lagged and action edges, within-step edges as own_within(); no
    structure is learned."""
    torch.manual_seed(seed)
    m = TemporalCairn(D, M, L=1, contemporaneous=True, diff_vars=DIFF, hidden=64,
                      forbid=physical_order())
    A = np.ones((2, D, D), int)
    A[0] = own_within()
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


def episodes(seed):
    """Episodes of one seed, the same for every model: training, validation,
    calibration, nominal test episodes and the fault streams."""
    ep = lambda k, **kw: H.rollout(1000, seed=100_000 * (seed + 1) + k, **kw)
    train = [ep(k) for k in range(60)]
    va = make_windows([ep(100 + k) for k in range(5)], 1)
    ca = make_windows([ep(200 + k) for k in range(5)], 1)
    tw = [make_windows([ep(300 + k)], 1) for k in range(40)]
    tr = make_windows(train, 1)
    streams = [(None, None, ep(400 + k)) for k in range(6)]
    streams += [(f, 0.3, ep(500 + 10 * f + r, fault=f, gain=0.3, start=PRE))
                for f in range(6) for r in range(2)]
    streams += [(f, 0.6, ep(900 + 10 * f + r, fault=f, gain=0.6, start=PRE))
                for f in range(6) for r in range(2)]
    W = [make_windows([e], 1) for _, _, e in streams]
    tgt = [[] if f is None else [H.VEL[f]] for f, _, _ in streams]
    return {"tr": tr, "va": va, "ca": ca, "tw": tw, "streams": streams,
            "W": W, "tgt": tgt}


def fit_model_band(mon, tw):
    """Band of one model: centre and spread from 20 of the episodes ``tw``,
    width from the rest.  Returns (band, its stored form)."""
    ut = [mon.pits(w) for w in tw]
    band = fit_band(ut[:20], ut[20:], FLOOR, DELTA)
    return band, {"width": band.width, "certified": band.certified,
                  "alarm_fraction": band.alarm_fraction,
                  "centre": band.centre.tolist(), "halfwidth": band.halfwidth().tolist()}


def gate_paths(name, mon, band, w):
    """PITs of one stream and the band and e-gate log wealth of one model,
    each scaled by log(1 / DELTA)."""
    u = mon.pits(w)
    P = {f"{name}_band": run_gate(u, "mixture", delta=DELTA,
                                  **band.gate_kwargs())["log_wealth"] / np.log(1 / DELTA),
         f"{name}_eps{EPS}": run_gate(u, "mixture", delta=DELTA,
                                      eps=EPS)["log_wealth"] / np.log(1 / DELTA)}
    return u, P


def score_model(name, mon, band, W, tgt, det, extra=None, hook=None):
    """Scores one model on every stream into ``det`` (one dict per stream).
    extra(j, w) gives further paths, computed before the gates; hook(j, u, P)
    runs after the scores of stream j."""
    for j, w in enumerate(W):
        P = extra(j, w) if extra is not None else {}
        u, Pm = gate_paths(name, mon, band, w)
        P.update(Pm)
        for k, p in P.items():
            det[j][k] = score(p, 1.0, PRE, tgt[j])
        if hook is not None:
            hook(j, u, P)


def chain_record(f, w, u, P, cairn):
    """The whole chain: the first gate that alarms is diagnosed.  A false or
    missing alarm counts as a failure."""
    Pb = P["cairn_band"] >= 1
    al = np.where(Pb.any(0), Pb.argmax(0), 10 ** 9)
    i1, t1 = int(al.argmin()), int(al.min()) + 1
    rec = {"gate": i1, "alarm": t1 if t1 <= len(u) else None, "rows": []}
    i = H.VEL[f]
    if PRE < t1 < len(u) - 10:
        rec["rows"] = [
            dict(r, **{k: r[k] and i1 == i for k, v in r.items()
                       if isinstance(v, bool) and k != "present"})
            for r in attribute(cairn, w["x"][t1:], u[t1:, i1], i1, 2 * D + f,
                               gradient=True)]
    return rec


def run(seed, steps, names=None):
    """All models, or only those in ``names``.  cairn is always built first; the
    other models are neither monitored nor scored when they are not in names."""
    data = episodes(seed)
    tr, va, ca, tw = data["tr"], data["va"], data["ca"], data["tw"]
    streams, W, tgt = data["streams"], data["W"], data["tgt"]

    cairn = cached(f"hc_cairn_{seed}_{steps}", lambda: build(
        True, tr, va, seed, steps))

    def ordered_model():
        return cached(f"hc_ordered_{seed}_{steps}", lambda: ordered(
            cairn, tr, seed, steps))

    builders = {"lagged": lambda: cached(f"hc_lagged_{seed}_{steps}", lambda: build(
                    False, tr, va, seed, steps)),
                "full": lambda: cached(f"hc_full_{seed}_{steps}", lambda: full_graph(
                    tr, seed, steps)),
                "ordered": ordered_model,
                "joint": lambda: cached(f"hc_joint_{seed}_{steps}", lambda: joint(
                    tr, seed, steps)),
                "shared": lambda: cached(f"hc_shared_{seed}_{steps}", lambda: shared(
                    ordered_model(), tr, seed, steps))}
    models = {"cairn": cairn}
    models.update({k: f() for k, f in builders.items() if names is None or k in names})

    det = [{} for _ in streams]
    chain = [None] * len(streams)
    out = {"seed": seed, "steps": steps, "models": {}}

    for name, model in models.items():
        out["models"][name] = {"val": node_loss(model, va).tolist()}
        mon = Monitor(model, ca, seed)
        extra = hook = None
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

            def extra(j, w):
                raw = mon._raw(w)
                return {"cctm_margin": ctm(raw, margin),
                        "cctm_episode": ctm_margin_path(ref_u, raw, None, DELTA) / thr}

            def hook(j, u, P):
                if streams[j][0] is not None:
                    chain[j] = chain_record(streams[j][0], W[j], u, P, cairn)
        band, out["models"][name]["band"] = fit_model_band(mon, tw)
        score_model(name, mon, band, W, tgt, det, extra, hook)
    out["streams"] = [{"fault": f, "gain": g, "tgt": tgt[j], "det": det[j],
                       "chain": chain[j]}
                      for j, (f, g, _) in enumerate(streams)]
    return out


def extra_model(name, data, seed, steps):
    tr, va = data["tr"], data["va"]
    if name == "own":
        return cached(f"hc_own_{seed}_{steps}", lambda: own(tr, seed, steps))
    if name == "oneway":
        return cached(f"hc_oneway_{seed}_{steps}", lambda: build(
            True, tr, va, seed, steps, forbid=oneway_forbid()))
    return cached(f"hc_free_{seed}_{steps}", lambda: build(
        True, tr, va, seed, steps, forbid=None))


_MISSING = object()


def stored_diffs(old, new, path=""):
    """Paths at which the stored JSON value ``old`` is not reproduced by ``new``.
    Every key and list entry of ``old`` must be present in ``new`` with the same
    type and value (NaN matches NaN); extra entries of ``new`` are allowed."""
    if isinstance(old, dict):
        if not isinstance(new, dict):
            return [path or "/"]
        return [d for k, v in old.items()
                for d in stored_diffs(v, new.get(k, _MISSING), f"{path}/{k}")]
    if isinstance(old, list):
        if not isinstance(new, list) or len(new) != len(old):
            return [path or "/"]
        return [d for i, (v, w) in enumerate(zip(old, new))
                for d in stored_diffs(v, w, f"{path}/{i}")]
    same = type(old) is type(new) and (old == new or (old != old and new != new))
    return [] if same else [path or "/"]


def merge_chain(path, res):
    """Replaces the "chain" entry of every stored stream by the one in ``res``,
    after checking that the streams agree on fault, gain and tgt and that every
    stored value of "chain" is reproduced exactly.  Any difference exits with
    status 1 without writing."""
    with open(path) as fh:
        old = json.load(fh)
    S, T = old["streams"], json.loads(json.dumps(res["streams"]))
    if len(S) != len(T):
        sys.exit(f"{path}: {len(S)} stored streams, {len(T)} recomputed; not written")
    for j, (s, t) in enumerate(zip(S, T)):
        if (s["fault"], s["gain"], s["tgt"]) != (t["fault"], t["gain"], t["tgt"]):
            sys.exit(f"{path}: stream {j} differs in fault, gain or tgt; not written")
    bad = [d for j, (s, t) in enumerate(zip(S, T))
           for d in stored_diffs(s["chain"], t["chain"], f"stream {j}/chain")]
    if bad:
        sys.exit(f"{path}: {len(bad)} stored chain values differ, e.g. {bad[:10]}; "
                 f"not written")
    for s, t in zip(S, T):
        s["chain"] = t["chain"]
    with open(path, "w") as fh:
        json.dump(old, fh)
    print(f"checked the chain of {len(S)} streams, all stored values identical; "
          f"replaced chain in {path}")
    return old


def within_edges(model):
    """Within-step edges [source, target] of a model after pruning."""
    A0 = model.structure()[0][0]
    return [[int(s), int(t)] for s, t in np.argwhere(A0 > 0)]


def run_extra(seed, steps, names=EXTRA):
    """The within-step ablations on the streams of ``run``; only the band and
    e-gate scores and the model entries are computed."""
    data = episodes(seed)
    det = [{} for _ in data["streams"]]
    out = {"seed": seed, "steps": steps, "models": {}}
    for name in names:
        model = extra_model(name, data, seed, steps)
        out["models"][name] = {"val": node_loss(model, data["va"]).tolist()}
        mon = Monitor(model, data["ca"], seed)
        band, out["models"][name]["band"] = fit_model_band(mon, data["tw"])
        if name in LEARNED_EXTRA:
            out["models"][name]["within"] = within_edges(model)
        score_model(name, mon, band, data["W"], data["tgt"], det)
    out["streams"] = [{"fault": f, "gain": g, "tgt": data["tgt"][j], "det": det[j]}
                      for j, (f, g, _) in enumerate(data["streams"])]
    return out


def merge_extra(path, res):
    """The stored streams must have the same seed, steps, faults, gains and
    targets in the same order; then the det entries of ``res`` are written into
    them and its model entries into "models".  Nothing else is changed.  Any
    difference exits with status 1 without writing."""
    with open(path) as fh:
        old = json.load(fh)
    if old.get("seed") != res["seed"] or old.get("steps") != res["steps"]:
        sys.exit(f"{path}: seed and steps differ; not written")
    S, T = old["streams"], res["streams"]
    if len(S) != len(T):
        sys.exit(f"{path}: {len(S)} stored streams, {len(T)} recomputed; not written")
    for j, (s, t) in enumerate(zip(S, T)):
        if (s["fault"], s["gain"], s["tgt"]) != (t["fault"], t["gain"], t["tgt"]):
            sys.exit(f"{path}: stream {j} differs in fault, gain or tgt; not written")
    for s, t in zip(S, T):
        s["det"].update(t["det"])
    old["models"].update(res["models"])
    with open(path, "w") as fh:
        json.dump(old, fh)
    print(f"merged {list(res['models'])} into {path}")
    return old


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
    ap.add_argument("--extra", action="store_true",
                    help="train and score only the within-step ablations and "
                         "merge them into the stored results of this seed")
    ap.add_argument("--chain-only", action="store_true",
                    help="recompute only the cairn chain (with the gradient shape) "
                         "and replace the stored chain entries if the stored values "
                         "agree")
    a = ap.parse_args()
    torch.set_num_threads(1)
    p = os.path.join(os.path.dirname(__file__), "..", "results",
                     f"hcstruct_seed{a.seed}.json")
    if a.chain_only:
        merge_chain(p, run(a.seed, a.steps, names=("cairn",)))
    elif a.extra:
        summary(merge_extra(p, run_extra(a.seed, a.steps)))
    else:
        res = run(a.seed, a.steps)
        with open(p, "w") as f_:
            json.dump(res, f_)
        summary(res)
