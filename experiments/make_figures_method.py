"""Two figures of the method section, written to paper/figures (300 dpi, white).

    python experiments/make_figures_method.py [--only a|b] [--cache DIR]

Figure A (fig_signature.png): what the healthy network knows about a fault.
    edge_faults.run for seed 30, the three families, drawn with the same
    random draws up to the first edge of the learned graph that is tested.
Figure B (fig_loop_stream.png): one stream of the closed loop.
    closed_loop.run("interaction", 20, 2500) restricted to the variants "none"
    and "cairn".  Its excess and events are checked against
    results/loop_interaction_seed20.json, which is only read.

--cache DIR stores the computed arrays so that the look can be iterated
without retraining; without it everything is computed in memory.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")  # several jobs share the machine

import numpy as np
import torch
from scipy.ndimage import uniform_filter1d
from scipy.stats import norm

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cairn.diagnosis import EdgeDiagnosis, _Z90, average_shapes, gradient_effects  # noqa: E402
from cairn.edge_gate import PayoffBand, gate_weights  # noqa: E402
from cairn.monitor import Monitor  # noqa: E402
from cairn.quantile import MEDIAN_IDX  # noqa: E402
from cairn.temporal import TemporalCairn, make_windows  # noqa: E402
from experiments import closed_loop as CL  # noqa: E402
from experiments import edge_faults as EF  # noqa: E402
from experiments.diagnosis_eval import regressors  # noqa: E402
from experiments.input_gate import NCAL, NFIT, SYSTEMS, Payoffs, system, train  # noqa: E402

OUT = os.path.join(ROOT, "paper", "figures")
D, M = EF.D, EF.M

# Palette (dataviz reference, light mode): categorical slots 1 and 2, dark ink.
BLUE, ORANGE = "#257de0", "#f47230"
INK, SECOND, BASE, GRID, SHADE = "#191919", "#666666", "#c2c2c2", "#e7e7e7", "#ededed"
GREY = "#a9a9a9"  # neutral residuals, not a series colour

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 8,
    "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": BASE, "axes.labelcolor": INK,
    "xtick.color": SECOND, "ytick.color": SECOND, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.facecolor": "white",
    "figure.facecolor": "white", "savefig.facecolor": "white",
})


def state_name(flat):
    """Name of an input of the windows: z_j (state) or a_k (action)."""
    return f"z{flat - D}" if D <= flat < 2 * D else f"a{flat - 2 * D}"


def flat_index(j):
    """Index in the windows x of the parent j of edge_faults (state or action)."""
    return D + j if j < D else 2 * D + (j - D)


# --------------------------------------------------------------------------- #
# Figure A
# --------------------------------------------------------------------------- #

def fig_a_case(kind, seed=30, steps=2500):
    """Training and the first tested graph edge of edge_faults.run, same draws.

    Every (node, parent) before the chosen one is drawn and its monitor PITs are
    computed, in the order of run(); nothing else of run() feeds the output."""
    rng = np.random.default_rng([seed, 77])
    S = EF.System(kind, rng)
    ep = lambda T, f=None: make_windows([S.rollout(T, rng, f)], 1)  # noqa: E731
    tr = make_windows([S.rollout(500, rng) for _ in range(20)], 1)
    va = ep(2000)
    torch.manual_seed(seed)
    m = TemporalCairn(D, M, L=1, hidden=64)
    m.fit_structure(tr, steps=steps, gamma=2e-4, seed=seed)
    m.set_structure(*m.hard_structure())
    A, Mk = m.prune(va, seed=seed)
    m.fit_mechanisms(tr, steps=steps, seed=seed)
    mon = Monitor(m, ep(2000), seed)
    skipped = []
    for i in range(D):
        for p in range(EF.NPAR):
            j = S.par[i][p]
            w = ep(1000, (i, p))
            u = mon.pits(w)[:, i]
            in_graph = bool(A[1, j, i] > 0) if j < D else bool(Mk[0, j - D, i] > 0)
            wanted = in_graph and (kind != "interaction" or p in (0, 1))
            if not wanted:
                ep(2000, (i, p))
                continue
            inputs, C, X, _, sd = regressors(m, w["x"], i)
            flat = flat_index(j)
            if flat not in inputs:  # in the graph but without an active effect
                skipped.append((i, p, state_name(flat)))
                ep(2000, (i, p))
                continue
            return fig_a_fill(kind, m, S, w, u, i, p, j, flat, inputs, C, X, sd, skipped)
    raise RuntimeError(f"no tested edge in the graph for {kind}")


def fig_a_fill(kind, m, S, w, u, i, p, j, flat, inputs, C, X, sd, skipped):
    """Curves and statistics of one panel of figure A."""
    x = w["x"].numpy().astype(float)
    y_next = w["y"].numpy().astype(float)
    par = np.c_[x[:, D:2 * D], x[:, 2 * D:]]  # v = [z_t, a_t] as in System.rollout
    xp = par[:, S.par[i]]
    xv = xp[:, 0] * xp[:, 1] if kind == "interaction" else xp[:, p]
    xf = xp.copy()
    xf[:, p] *= EF.KEEP  # the weakened parent, as in System.rollout
    true = np.array([S.drive(i, r) for r in xf]) - np.array([S.drive(i, r) for r in xp])
    med = m.predict(w["x"])[:, i, MEDIAN_IDX].numpy().astype(float)
    resid = y_next[:, i] - med  # healthy residuals, original units
    c = inputs.index(flat)
    sd_y = float(m.sd_y[i])
    # Cut signature of the fitted edge, coefficients from the stream (as repair_quantiles),
    # for the true edge only, converted to original units by the scale of node i.
    diag = EdgeDiagnosis(len(inputs)).update(u, C)
    mean, _ = diag.posterior
    b, kap = mean[c]
    pred = sd_y * sd / _Z90 * (b - kap * C[:, c])
    parents = [state_name(flat_index(S.par[i][q])) for q in (0, 1)] if kind == "interaction" \
        else [state_name(flat)]
    # Which edge the evidence ranks first: cut only, and averaged over the three shapes.
    cut_first = int(diag.best) == c
    shapes = [diag, EdgeDiagnosis(len(inputs)).update(u, X),
              EdgeDiagnosis(len(inputs)).update(u, gradient_effects(m, w["x"], i, inputs))]
    le, _ = average_shapes(shapes)
    avg_first = int(np.argmax(le)) == c
    corr = float(np.corrcoef(pred, true)[0, 1])
    rms = float(np.sqrt(np.mean((pred - true) ** 2)))
    return dict(kind=kind, node=i, p=p, edge=f"{state_name(flat)} -> z{i}", flat=flat,
                parents=parents,
                xv=xv, resid=resid, pred=pred, true=true, corr=corr, rms=rms,
                rms_true=float(np.sqrt(np.mean(true ** 2))), cut_first=cut_first,
                avg_first=avg_first, skipped=skipped,
                rank_cut=int(np.argsort(-diag.log_evidence).tolist().index(c)) + 1,
                n_inputs=len(inputs))


def cached(path, make, cache):
    if cache and os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    out = make()
    if cache:
        os.makedirs(cache, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(out, f)
    return out


def figure_a(cache, only_print=False):
    t0 = time.time()
    cases = []
    for kind in ("monotone", "even", "interaction"):
        path = os.path.join(cache, f"a_{kind}.pkl") if cache else None
        cases.append(cached(path, lambda k=kind: fig_a_case(k), cache))
    for c in cases:
        print(f"[A] {c['kind']:12s} node z{c['node']} parent position {c['p']} edge {c['edge']} "
              f"(input {c['flat']}); skipped in-graph but inactive: {c['skipped']}")
        print(f"[A]   correlation {c['corr']:.3f}  RMS error {c['rms']:.4f}  "
              f"RMS of true change {c['rms_true']:.4f} (original units)")
        print(f"[A]   evidence ranks the true edge first: cut only {c['cut_first']} "
              f"(rank {c['rank_cut']} of {c['n_inputs']}); average over shapes "
              f"(cut, linear, grad) {c['avg_first']}")
    if only_print:
        return
    plot_a(cases, os.path.join(OUT, "fig_signature.png"))
    print(f"[A] runtime {time.time() - t0:.0f} s")


def plot_a(cases, path):
    fig = plt.figure(figsize=(6.5, 2.5))
    gs = fig.add_gridspec(1, 3, left=0.075, right=0.985, top=0.8, bottom=0.2, wspace=0.28)
    titles = {"monotone": "Monotone", "even": "Even", "interaction": "Interaction"}
    axes = []
    for k, c in enumerate(cases):
        ax = fig.add_subplot(gs[k], sharey=axes[0] if axes else None)
        axes.append(ax)
        ax.scatter(c["xv"], c["resid"], s=2.5, color=GREY, lw=0, zorder=1)
        ax.scatter(c["xv"], c["pred"], s=2.5, color=BLUE, lw=0, zorder=2)
        o = np.argsort(c["xv"])
        ax.plot(c["xv"][o], c["true"][o], color=INK, lw=1.1, zorder=3)
        ax.set_title(titles[c["kind"]], loc="left", pad=3)
        ax.axhline(0, color=GRID, lw=0.6, zorder=0)
        if c["kind"] == "interaction":
            ax.set_xlabel(f"product {c['parents'][0]}·{c['parents'][1]} of two parents")
        else:
            ax.set_xlabel(f"weakened parent {c['parents'][0]}")
        ax.text(0.03, 0.04, f"edge {c['edge'].replace(' -> ', ' → ')}, weakened to 30%", transform=ax.transAxes,
                fontsize=7, color=SECOND, va="bottom")
        if k == 0:
            ax.set_ylabel("change of next state")
    fig.legend(handles=[
        Line2D([], [], marker="o", ls="", ms=3.5, color=GREY, label="residual of the healthy "
               "network"),
        Line2D([], [], marker="o", ls="", ms=3.5, color=BLUE, label="signature of the network, "
               "scaled by the fit"),
        Line2D([], [], color=INK, lw=1.1, label="true change (noise-free)"),
    ], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0), handletextpad=0.4,
        columnspacing=1.6)
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"[A] wrote {path}")


# --------------------------------------------------------------------------- #
# Figure B
# --------------------------------------------------------------------------- #

def run_loop(name, seed, steps, variants):
    """closed_loop.run restricted to ``variants``: the same setup and the same
    draws of the numpy generator, keeping the excess of every step."""
    rng = np.random.default_rng([seed, 81, SYSTEMS.index(name)])
    S = system(name, rng)
    m = train(name, S, rng, seed, steps)
    cal = S.roll(2000, rng)
    mon = Monitor(m, cal, seed)
    pay = Payoffs(m, mon, cal)
    Hw = [S.roll(1000, rng) for _ in range(NFIT + NCAL)]
    H = [pay(w) for w in Hw]
    bands = {}
    for v in ("cut", "pit", "poly"):
        g, e = pay.layout(v)
        bands[v] = PayoffBand(g, gate_weights(g, e), life=CL.LIFE).fit(
            pay.stack(H[:NFIT], v), pay.stack(H[NFIT:], v))
    cus = CL.cusum_setup(m, cal, Hw)
    streams = []
    for _ in range(CL.STREAMS):
        while True:
            fs = [S.faults[j] for j in rng.choice(len(S.faults), 2, replace=False)]
            tg = [S.target(f) for f in fs]
            if tg[0][0] != tg[1][0]:
                break
        w, mean, sd = CL.stream(S, rng, fs)
        y = m._std_y(w["x"], w["y"]).numpy()
        nodes = [CL.Node(m, pay, w, i, y) for i in range(S.d)]
        ym = m._std_y(w["x"], torch.as_tensor(mean, dtype=torch.float32)).numpy()
        ref = [CL.losses(ym[:, i, None] + sd[i] / float(m.sd_y[i]) * norm.ppf(CL.TAU), y[:, i])
               for i in range(S.d)]
        rec = {"targets": [[int(a), int(b), bool(b in pay.eff[a][0])] for a, b in tg],
               "ex": {}, "events": {}}
        for kind in variants:
            v = CL.VIEW.get(kind, "cut")
            used, ev = CL.loop(nodes, bands[v], mon, kind, seed, kind == "all mechanisms", cus)
            rec["ex"][kind] = np.stack([CL.losses(q, y[:, i]) - ref[i]
                                        for i, q in enumerate(used)], 1)
            rec["events"][kind] = ev
        streams.append(rec)
    return streams


def _same(a, b, path="", out=None, tol=1e-7):
    """Recursive comparison; floats up to tol, 'seconds' keys ignored."""
    if isinstance(a, dict):
        ka = {k for k in a if k != "seconds"}
        kb = {k for k in b if k != "seconds"}
        if ka != kb:
            out.append(f"{path}: keys differ")
            return
        for k in ka:
            _same(a[k], b[k], f"{path}/{k}", out, tol)
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} vs {len(b)}")
            return
        for k, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{path}[{k}]", out, tol)
    elif isinstance(a, float) or isinstance(b, float):
        if not np.isclose(float(a), float(b), rtol=tol, atol=tol):
            out.append(f"{path}: {a} vs {b}")
    elif a != b:
        out.append(f"{path}: {a} vs {b}")


def check_against_store(streams, path):
    """Excess (per segment as in closed_loop.run) and events against the stored run."""
    with open(path) as f:
        stored = json.load(f)
    cuts = [0, *CL.ON, CL.OFF, CL.T]
    print(f"[B] check against {os.path.relpath(path, ROOT)}")
    all_ok = True
    for s, (rec, st) in enumerate(zip(streams, stored["streams"])):
        tgt_ok = [list(t) for t in rec["targets"]] == st["targets"]
        for kind, ex in rec["ex"].items():
            seg = [ex[a:b].sum(0).tolist() for a, b in zip(cuts, cuts[1:])]
            sv = st["variants"][kind]
            max_ex = float(np.max(np.abs(np.array(seg) - np.array(sv["excess"]))))
            mism = []
            _same(rec["events"][kind], sv["events"], "events", mism)
            ok = max_ex <= 1e-7 * max(1.0, float(np.max(np.abs(sv["excess"])))) and not mism
            all_ok &= ok and tgt_ok
            n_ev = sum(len(e) for e in rec["events"][kind])
            print(f"[B]   stream {s} {kind:6s} max |excess diff| {max_ex:.2e}  "
                  f"events {n_ev} vs {sum(len(e) for e in sv['events'])}  "
                  f"events equal {not mism}  {'OK' if ok else 'MISMATCH ' + str(mism[:3])}")
        print(f"[B]   stream {s} targets equal {tgt_ok}")
    print(f"[B] CHECK {'PASSED' if all_ok else 'FAILED'}")
    return all_ok


def figure_b(cache, check_only=False):
    t0 = time.time()
    path = os.path.join(cache, "b_run.pkl") if cache else None
    streams = cached(path, lambda: run_loop("interaction", 20, 2500, ("none", "cairn")), cache)
    print(f"[B] computed {len(streams)} streams in {time.time() - t0:.0f} s")
    ok = check_against_store(streams, os.path.join(ROOT, "results", "loop_interaction_seed20.json"))
    rec = streams[0]
    (a, fa, _), (b, fb, _) = rec["targets"]
    print(f"[B] stream 0: mechanism {a} edge from {state_name(fa)} (true {rec['targets'][0][2]}), "
          f"mechanism {b} edge from {state_name(fb)} (true {rec['targets'][1][2]})")
    for node, flat, on, lab in ((a, fa, 2000, "A"), (b, fb, 5000, "B")):
        for kind in ("none", "cairn"):
            for e in rec["events"][kind][node]:
                if kind == "none":
                    print(f"[B]   {lab} node {node} {kind}: alarm {e['alarm']}")
                else:
                    edge = e.get("edge")
                    print(f"[B]   {lab} node {node} cairn: alarm {e['alarm']} choice {e['choice']} "
                          f"in service {e['in_service']} edge {state_name(edge) if edge is not None else '-'}"
                          f" true {edge == flat} change {e.get('change', float('nan')):+.4f}")
    for kind in ("none", "cairn"):
        cum = np.cumsum(rec["ex"][kind].sum(1))
        other = sum(len(rec["events"][kind][k]) for k in range(D) if k not in (a, b))
        print(f"[B] {kind}: final cumulative excess of all mechanisms {cum[-1]:.2f}; "
              f"events on the other {D - 2} nodes: {other}")
    if not ok:
        print("[B] check failed: figure not written")
        return
    if check_only:
        return
    plot_b(rec, os.path.join(OUT, "fig_loop_stream.png"))
    print(f"[B] runtime {time.time() - t0:.0f} s")


def plot_b(rec, path):
    T = CL.T
    t = np.arange(T)
    (a, fa, _), (b, fb, _) = rec["targets"]
    fig = plt.figure(figsize=(6.5, 4.2))
    gs = fig.add_gridspec(3, 1, left=0.115, right=0.965, top=0.85, bottom=0.085,
                          hspace=0.42)
    axes = [fig.add_subplot(gs[0])]
    axes.append(fig.add_subplot(gs[1], sharex=axes[0]))
    axes.append(fig.add_subplot(gs[2], sharex=axes[0]))
    label = {"current": "kept", "nominal": "nominal", "closed": "closed form", "refit": "refit"}
    for k, (node, flat, on) in enumerate(((a, fa, CL.ON[0]), (b, fb, CL.ON[1]))):
        ax = axes[k]
        ax.axvspan(on, CL.OFF, color=SHADE, lw=0, zorder=0)
        for kind, colour in (("none", BLUE), ("cairn", ORANGE)):
            ma = uniform_filter1d(rec["ex"][kind][:, node], 200, mode="nearest")
            ax.plot(t, ma, color=colour, lw=0.9, zorder=2)
        alarms = sorted({e["alarm"] for kind in ("none", "cairn") for e in rec["events"][kind][node]})
        ax.plot(alarms, [0] * len(alarms), ls="", marker="^", ms=3.5, color=INK, clip_on=False,
                transform=ax.get_xaxis_transform(), zorder=4)
        for e in rec["events"]["cairn"][node]:
            ax.axvline(e["in_service"], color=ORANGE, lw=0.7, ls=(0, (2, 1.5)), zorder=3)
            ax.text(e["in_service"] + 120, 0.97, label[e["choice"]], transform=ax.get_xaxis_transform(),
                    fontsize=7, va="top", ha="left", color=INK, zorder=5,
                    bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.85))
        ax.axhline(0, color=GRID, lw=0.6, zorder=1)
        ax.set_title(f"Mechanism of variable {node}: edge from {state_name(flat)} at 30% between steps "
                     f"{on:,} and {CL.OFF:,}", loc="left", pad=2)
        ax.set_ylabel("excess loss\n(MA 200)")
        plt.setp(ax.get_xticklabels(), visible=False)
    ax = axes[2]
    for kind, colour, name in (("none", BLUE, "Network without repair"), ("cairn", ORANGE, "CAIRN")):
        cum = np.cumsum(rec["ex"][kind].sum(1))
        ax.plot(t, cum, color=colour, lw=1.0)
        ax.text(T - 150, cum[-1], f"{name}: {cum[-1]:.1f}", color=colour if kind == "none" else INK,
                ha="right", va="bottom", fontsize=7, zorder=5)
    for x in (*CL.ON, CL.OFF):
        ax.axvline(x, color=GRID, lw=0.7, zorder=0)
    ax.set_ylabel("cumulative excess\n(all mechanisms)")
    ax.set_xlabel("step")
    ax.set_xlim(0, T)
    ax.set_xticks(range(0, T + 1, 2000))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    fig.legend(handles=[
        Line2D([], [], color=BLUE, lw=1.0, label="Network without repair (excess loss)"),
        Line2D([], [], color=ORANGE, lw=1.0, label="CAIRN (excess loss)"),
        Patch(color=SHADE, label="edge weakened"),
        Line2D([], [], marker="^", ls="", ms=3.5, color=INK, label="alarm"),
        Line2D([], [], color=ORANGE, lw=0.7, ls=(0, (2, 1.5)), label="exchange (label: put in service)"),
    ], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=2.2,
        columnspacing=1.2)
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"[B] wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["a", "b"], default=None)
    ap.add_argument("--cache", default=None)
    a = ap.parse_args()
    torch.set_num_threads(1)
    os.makedirs(OUT, exist_ok=True)
    if a.only in (None, "a"):
        figure_a(a.cache)
    if a.only in (None, "b"):
        figure_b(a.cache)


if __name__ == "__main__":
    main()
