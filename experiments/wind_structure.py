"""Wind-tunnel structure experiment on real recordings (Causal Chambers).

Same data split as wind_tunnel.run (L = 1, 4000 training steps).  Three models
are deployed on the other recording: "cairn" (learned structure) and "full"
(dense graph, first ensemble member), both loaded from the cache written by
wind_tunnel.py, and "joint" (one shared network, JointModel), trained on the
same nominal data and cached under its own name.  Each model is adapted on the
first 5,000 steps of the deployment recording.

C1 (detection): tolerance tuned on a nominal stretch, a nominal band, and for
joint a single gate fed with all its PITs in turn.  Every test regime is
preceded by 500 nominal steps.

C2 (actuator fault on real responses, "cairn" only): on regimes without
targets, the monitor receives a command that is 0.3 times the actual actuator
deviation from its centre, from step 500 on, while the responses are measured.
The first alarm is diagnosed, and every child of the actuator in the learned
and the ground-truth graph is diagnosed from its own post-fault alarm.  Healthy
versions of the same regimes are checked for alarms.

    OMP_NUM_THREADS=1 CAIRN_CACHE=... python experiments/wind_structure.py --src multi --seed 0
    OMP_NUM_THREADS=1 CAIRN_CACHE=... python experiments/wind_structure.py --src multi --seed 0 --chain-only

--chain-only recomputes the whole run, then replaces only "c2" in the stored
file, and only if every stored value of "c2" is reproduced exactly.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cairn.egate_mixture import run_gate
from cairn.envs import wind_tunnel as W
from cairn.joint import JointModel
from cairn.monitor import Monitor
from cairn.nominal_band import fit_band
from cairn.temporal import make_windows
from cairn.tolerance import tune_tolerance
from experiments.diagnosis_eval import BUFFERS, METHODS, attribute
from experiments.halfcheetah import cached
from experiments.scoring import aggregate, score
from experiments.structure_ablation import stored_diffs
from experiments.wind_tunnel import (D, DELTA, DIFF, EPSS, FLOOR, M, PRE, POST,
                                     cut)

L, STEPS = 1, 4000
EPS = 0.3              # tolerance of the single global gate, as in wind_tunnel
TUNE_BLOCK = 300       # band centres and spreads: 4 blocks of 300 steps
FAULT_AT = 500         # first step of the actuator fault
GAIN = 0.3             # command = centre + GAIN * (actual - centre)
CENTRE = np.array([0.5, 0.5, 127.5, 127.5])  # (load_in, load_out, pot_1, pot_2)
STREAM = 5000          # steps 0..5000 of a regime for C2


def load(name):
    """A model trained by wind_tunnel.py, from CAIRN_CACHE."""
    f = os.path.join(os.environ["CAIRN_CACHE"], name + ".pt")
    if not os.path.exists(f):
        raise FileNotFoundError(f)
    return torch.load(f, weights_only=False)


def joint(tr, seed, steps):
    torch.manual_seed(seed)
    m = JointModel(D, M, L=L, diff_vars=DIFF)
    m.fit_mechanisms(tr, steps=steps, seed=seed)
    return m


def gate(u, **kw):
    """Mixture e-gate log-wealth divided by the threshold log(1/delta)."""
    return run_gate(u, "mixture", delta=DELTA, **kw)["log_wealth"] \
        / np.log(1 / DELTA)


def first_alarm(P):
    """(variable, row) of the earliest crossing of P >= 1; (None, None) if none."""
    hit = P >= 1
    al = np.where(hit.any(0), hit.argmax(0), 10 ** 9)
    i = int(al.argmin())
    return (i, int(al[i])) if al[i] < 10 ** 9 else (None, None)


def run(src, seed):
    dst = {"single": "multi", "multi": "single"}[src]
    nom = [e for e in W.load(src) if not e["targets"]]
    tr, va = make_windows(nom[:-1], L), make_windows(nom[-1:], L)
    test = W.load(dst)
    e0 = test[0]
    ent = make_windows([cut(e0, 0, 5000)], L)
    cal = make_windows([cut(e0, 5000, 7400)], L)
    tune = make_windows([cut(e0, 7400, 9400)], L)
    pre = make_windows([cut(e0, 9500 - L, 9500 + PRE - 1)], L)
    n_pre = pre["x"].shape[0]

    tag = f"wind_{src}_L{L}_{seed}_{STEPS}"
    models = {"cairn": load(tag), "full": load(f"{tag}_ens0"),
              "joint": cached(f"{tag}_joint", lambda: joint(tr, seed, STEPS))}
    for m in models.values():
        m.fit_mechanisms(ent, steps=1500, lr=5e-4, reinit=False, seed=seed)

    out = {"src": src, "dst": dst, "seed": seed, "steps": STEPS,
           "models": {}, "c1": [], "c2": {}}
    mons, streams = {}, [e for e in test[1:]]
    P = {}
    for name, m in models.items():
        mon = mons[name] = Monitor(m, cal, seed)
        ut = mon.pits(tune)
        frac = {eps: float(np.mean(run_gate(ut, "mixture", delta=DELTA,
                                            eps=eps)["alarm_time"] >= 0))
                for eps in EPSS}
        eps_t = tune_tolerance(frac.get, EPSS)
        band = fit_band([ut[k * TUNE_BLOCK:(k + 1) * TUNE_BLOCK]
                         for k in range(4)], [ut[4 * TUNE_BLOCK:]], FLOOR, DELTA)
        out["models"][name] = {
            "eps_tuned": eps_t, "tune_alarms": list(frac.items()),
            "band": {"width": band.width, "certified": band.certified,
                     "alarm_fraction": band.alarm_fraction,
                     "centre": band.centre.tolist(),
                     "halfwidth": band.halfwidth().tolist()}}
        P[name] = []
        for e in streams:
            w = make_windows([cut(e, 0, POST + L - 1)], L)
            u = np.concatenate([mon.pits(pre), mon.pits(w)])
            Q = {f"{name}_tuned": gate(u, eps=eps_t),
                 f"{name}_band": gate(u, **band.gate_kwargs())}
            if name == "joint":
                # One gate fed with all PITs in turn: no localization.
                g = run_gate(u.reshape(-1, 1), "mixture", delta=DELTA, eps=EPS,
                             grid=25 * D)["alarm_time"][0]
                Q["global_alarm"] = None if g < 0 else int(g // D - n_pre)
            P[name].append(Q)

    # ----- C1 scoring -----
    for j, e in enumerate(streams):
        rec = {"regime": e["regime"], "targets": list(e["targets"]),
               "shifted": sorted(e["shifted"]), "det": {}}
        for name in models:
            rec["det"].update({k: score(v, 1.0, n_pre, rec["shifted"])
                               for k, v in P[name][j].items()
                               if k != "global_alarm"})
        rec["global_alarm"] = P["joint"][j]["global_alarm"]
        out["c1"].append(rec)

    # ----- C2: actuator command fault, cairn only -----
    m, mon = models["cairn"], mons["cairn"]
    eps_c = out["models"]["cairn"]["eps_tuned"]
    G = W.action_graph()                       # (M, D) ground truth
    Adj, Mk = m.structure()                    # learned: Mk (L, M, D)
    nulls = [e for e in streams if not e["targets"]]
    fault, healthy = [], []
    for e in nulls:
        base = cut(e, 0, STREAM)
        w_h = make_windows([dict(base, regime=e["regime"])], L)
        ph, first_h = first_alarm(gate(mon.pits(w_h), eps=eps_c))
        healthy.append({"regime": e["regime"], "alarm": first_h, "var": ph})
        for k in range(M):
            a = base["a"].copy()
            a[FAULT_AT:, k] = CENTRE[k] + GAIN * (a[FAULT_AT:, k] - CENTRE[k])
            w = make_windows([{"z": base["z"], "a": a,
                               "do_mask": base["do_mask"],
                               "regime": e["regime"]}], L)
            u = mon.pits(w)
            x = w["x"]
            i1, t1 = first_alarm(gate(u, eps=eps_c))
            rec = {"regime": e["regime"], "k": k,
                   "shifted": sorted(e["shifted"]), "var": i1, "time": t1,
                   "early": t1 is not None and t1 < FAULT_AT, "rows": []}
            if t1 is not None and t1 >= FAULT_AT and t1 + 10 < len(u):
                rec["rows"] = attribute(m, x[t1 + 1:], u[t1 + 1:, i1], i1,
                                        2 * D + k, gradient=True)
            kids = [i for i in range(D) if G[k, i] and Mk[0, k, i]]
            given = []
            for i in kids:
                # The child's own gate, started at the fault: its first alarm.
                ti = first_alarm(gate(u[FAULT_AT:, i:i + 1], eps=eps_c))[1]
                t = None if ti is None else FAULT_AT + ti
                rows = []
                if t is not None and t + 10 < len(u):
                    rows = attribute(m, x[t + 1:], u[t + 1:, i], i, 2 * D + k,
                                     gradient=True)
                given.append({"i": i, "alarm": t, "rows": rows})
            rec["children"] = kids
            rec["given"] = given
            fault.append(rec)
    out["c2"] = {"eps": eps_c, "fault": fault, "healthy": healthy,
                 "action_children": {k: [i for i in range(D)
                                         if G[k, i] and Mk[0, k, i]]
                                     for k in range(M)}}
    return out


def merge_c2(path, res):
    """Replaces "c2" of the stored file by the one in ``res`` if every stored value
    of "c2" is reproduced exactly (JSON data: int keys become strings and tuples
    lists, so ``res`` is round-tripped first).  Otherwise exits with status 1
    without writing."""
    with open(path) as fh:
        old = json.load(fh)
    new = json.loads(json.dumps(res["c2"]))
    bad = stored_diffs(old["c2"], new, "c2")
    if bad:
        sys.exit(f"{path}: {len(bad)} stored c2 values differ, e.g. {bad[:10]}; "
                 f"not written")
    old["c2"] = new
    with open(path, "w") as fh:
        json.dump(old, fh)
    print(f"all stored c2 values identical; replaced c2 in {path}")
    return old


def _rate(recs, n, method):
    """Hits of ``method`` at buffer n over all records (missing = failure)."""
    hits = sum(any(r["n"] == n and r[method] for r in rec_rows)
               for rec_rows in recs)
    rows = sum(any(r["n"] == n for r in rec_rows) for rec_rows in recs)
    return hits / max(len(recs), 1), rows


def summary(out):
    print(f"{out['src']} seed {out['seed']} dst {out['dst']}")
    for name, mo in out["models"].items():
        print(f"{name:6s} eps tuned {mo['eps_tuned']} band width "
              f"{mo['band']['width']} certified {mo['band']['certified']}")
    print("C1 (per name; F1, top1, delay, null rate, healthy rate)")
    for k in out["c1"][0]["det"]:
        a = aggregate([r["det"][k] for r in out["c1"]], D)
        print(f"  {k:16s} F1 {a['f1']:.3f} top1 {a['top1']:.2f} delay "
              f"{a['delay']:.0f} null {a['null_rate']:.3f} healthy "
              f"{a['healthy_rate']:.3f}")
    g = [(r["global_alarm"], bool(r["shifted"])) for r in out["c1"]]
    print("  joint global gate: detected", sum(a is not None for a, t in g if t),
          "/", sum(t for _, t in g), " null",
          sum(a is not None for a, t in g if not t))
    C = out["c2"]
    F = C["fault"]
    n = len(F)
    print(f"C2 cairn: {n} fault streams over {len(set(r['regime'] for r in F))}"
          f" nominal regimes, eps {C['eps']}")
    print(f"  alarmed {sum(r['var'] is not None for r in F) / n:.2f}  "
          f"early {sum(r['early'] for r in F) / n:.2f}")
    at_child = [r["var"] is not None and r["time"] >= FAULT_AT
                and r["var"] in r["children"] for r in F]
    print(f"  first alarm after the fault at a child of k: "
          f"{np.mean(at_child):.2f}")
    G = [g for r in F for g in r["given"]]
    print(f"  chain hit rates (failures counted; rows per n in brackets)")
    for method in METHODS:
        print(f"    {method:7s}" + "".join(
            f"  n={n_}: {_rate([r['rows'] for r in F], n_, method)[0]:.2f}"
            f" [{_rate([r['rows'] for r in F], n_, method)[1]}]"
            for n_ in BUFFERS))
    print(f"  given: {len(G)} child records, alarmed "
          f"{np.mean([g['alarm'] is not None for g in G]):.2f}")
    for method in METHODS:
        print(f"    {method:7s}" + "".join(
            f"  n={n_}: {_rate([g['rows'] for g in G], n_, method)[0]:.2f}"
            f" [{_rate([g['rows'] for g in G], n_, method)[1]}]"
            for n_ in BUFFERS))
    H = C["healthy"]
    print(f"  healthy versions: {sum(h['alarm'] is not None for h in H)} of "
          f"{len(H)} regimes alarm")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", choices=["single", "multi"], default="multi")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chain-only", action="store_true",
                    help="recompute the run and replace only the stored c2 entry, "
                         "if the stored values agree")
    a = ap.parse_args()
    torch.set_num_threads(1)
    res = run(a.src, a.seed)
    p = os.path.join(os.path.dirname(__file__), "..", "results",
                     f"windstruct_{a.src}_seed{a.seed}.json")
    if a.chain_only:
        merge_c2(p, res)
    else:
        with open(p, "w") as f:
            json.dump(res, f)
        summary(res)
