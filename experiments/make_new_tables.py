"""LaTeX tables for the temporal, real-data and unknown-variable experiments.

    python experiments/make_new_tables.py

Every number is read from results/*.json.  Entries are mean and standard
deviation over seeds.
"""

from __future__ import annotations

import glob
import itertools
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from experiments.scoring import aggregate

RES, OUT = os.path.join(ROOT, "results"), os.path.join(ROOT, "paper", "tables")


def load(pat):
    out = []
    for p in sorted(glob.glob(os.path.join(RES, pat)),
                    key=lambda q: [int(x) for x in re.findall(r"\d+", q)]):
        with open(p) as f:
            out.append(json.load(f))
    if not out:
        raise IndexError(f"no results match {pat}")
    return out


def ms(v, nd=2):
    v = np.asarray(v, float)
    if not np.isfinite(v).all():
        return "--"
    return f"${v.mean():.{nd}f}\\pm{v.std(ddof=1) if len(v) > 1 else 0:.{nd}f}$"


def delay(v):
    """Median delay per seed; a seed whose median shift is missed is inf."""
    m = float(np.median(v))
    return f"${m:.0f}$" if np.isfinite(m) else "missed"


def write(name, caption, label, cols, head, rows, star=False):
    body = "\n".join(r if r.startswith("\\") else r + r" \\" for r in rows)
    with open(os.path.join(OUT, name), "w") as f:
        f.write("\\begin{table}[tbp]\n\\centering\n\\caption{" + caption
                + "}\\label{" + label + "}\n\\resizebox{\\textwidth}{!}{%\n"
                "\\begin{tabular}{" + cols + "}\n\\toprule\n" + head
                + " \\\\\n\\midrule\n" + body
                + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")


CTM = r"Conditional CTM \citep{shaer2026testing}"
WATCH = r"WATCH \citep{prinster2025watch}"
GROUPS = [("calibrated per episode, level 5\\%", [
    ("band", "CAIRN, nominal bands"),
    ("cairn|0.2_episode", r"CAIRN, one tolerance $\varepsilon=0.2$"),
    ("cctm_episode", CTM),
    ("watch_episode", WATCH),
    ("watch_unweighted_episode", "Conformal test martingale"),
    ("cairn|exact_episode", r"CAIRN, one tolerance $\varepsilon_{n,\beta}$"),
    ("cusum_episode", r"CUSUM \citep{page1954continuous}")]),
    ("set per mechanism by the same rule", [
    ("cctm_margin", CTM + ", tolerance"),
    ("cctm_gate", CTM + ", threshold"),
    ("watch_gate", WATCH + ", threshold"),
    ("watch_unweighted_gate", "Conformal test martingale, threshold"),
    ("cairn|exact_gate", r"CAIRN, $\varepsilon_{n,\beta}$, threshold"),
    ("cusum_gate", r"CUSUM \citep{page1954continuous}, threshold")]),
    ("set on nominal data", [
    ("cairn{}tuned", r"CAIRN, tuned $\varepsilon$"),
    ("cctm_tuned", CTM + ", tuned tolerance"),
    ("cairn{}exact_nominal", r"CAIRN, $\varepsilon_{n,\beta}$, scaled"),
    ("cctm_nominal", CTM + ", scaled"),
    ("watch_nominal", WATCH + ", scaled"),
    ("watch_unweighted_nominal", "Conformal test martingale, scaled"),
    ("cusum", r"CUSUM \citep{page1954continuous}"),
    ("ensemble", "Ensemble disagreement")]),
    ("as published", [
        ("cairn{}exact", r"CAIRN, $\varepsilon=\varepsilon_{n,\beta}$"),
        ("cctm", CTM), ("watch", WATCH),
        ("watch_unweighted", "Conformal test martingale")])]
WIND = [("cairn_eps0.1", r"CAIRN, $\varepsilon=0.1$"),
        ("cairn_eps0.2", r"CAIRN, $\varepsilon=0.2$"),
        ("cairn_eps0.3", r"CAIRN, $\varepsilon=0.3$"),
        ("cairn_eps0.4", r"CAIRN, $\varepsilon=0.4$"),
        ("cairn_eps0.5", r"CAIRN, $\varepsilon=0.5$"),
        ("cctm_margin0.1", CTM + ", tolerance 0.10"),
        ("cctm_margin0.15", CTM + ", tolerance 0.15"),
        ("cctm_margin0.2", CTM + ", tolerance 0.20"),
        ("cairn_single", r"Single-start gate, $\varepsilon=0.3$"),
        ("dense_gates", r"Gates on full graph, $\varepsilon=0.3$")]
OFFLINE = [("stable_rca", r"StableRCA \citep{lin2026stablerca} (offline)"),
           ("ts_dci", r"tsDCI \citep{ruer2026root} (offline)")]


MAIN = ("calibrated per episode", "set per mechanism", "set on nominal data")


def detector_rows(runs, d, names, rca, sep, episodes=False, main=True,
                  first=MAIN):
    """``names`` holds the variants of CAIRN with a fixed tolerance.
    ``episodes`` adds the fraction of null episodes with any alarm."""
    rows, nc = [], 9 if episodes else 8
    groups = [(t, [(k.format(sep), lab) for k, lab in g])
              for t, g in GROUPS] + [("variants with a fixed tolerance",
                                      names)]
    # The body of the paper shows ``first``, the appendix the other groups.
    groups = [(t, g) for t, g in groups if t.startswith(first) == main]
    todo = [x for t, g in groups for x in [(None, t)] + g]
    det = runs[0]["streams"][0]["det"]
    todo = [x for i, x in enumerate(todo) if x[0] is not None or any(
        k in det for k, _ in itertools.takewhile(
            lambda y: y[0] is not None, todo[i + 1:]))]
    for k, lab in todo:
        if k is None:
            mc = rf"\multicolumn{{{nc}}}{{l}}{{\quad\emph{{"
            rows.append(mc + "Threshold or tolerance "
                        + lab + r"}} \\" if "variants" not in lab else
                        mc + lab.capitalize()
                        .replace("cairn", "CAIRN") + r"}} \\")
            continue
        if k not in runs[0]["streams"][0]["det"]:
            continue
        a = [aggregate([s["det"][k] for s in o["streams"]], d) for o in runs]
        b = [aggregate([s["matched"][k] for s in o["streams"]], d)
             for o in runs]
        rows.append(" & ".join(
            [lab, ms([x["f1"] for x in a]), ms([x["top1"] for x in a]),
             delay([x["delay"] for x in a]),
             ms([x["null_rate"] for x in a]),
             ms([x["healthy_rate"] for x in a])]
            + ([ms([np.mean([s["det"][k]["fp"] > 0 for s in o["streams"]
                             if not s["det"][k]["shifted"]]) for o in runs])]
               if episodes else [])
            + [ms([x["f1"] for x in b]), delay([x["delay"] for x in b])]))
    for k, lab in OFFLINE if main else ():
        t = [np.mean([s[k]["top1"] for s in o["streams"]]) for o in rca]
        rows.append(" & ".join([lab, "--", ms(t)] + ["--"] * (nc - 3)))
    return rows


HEAD = (r" & \multicolumn{5}{c}{threshold as listed} & "
        r"\multicolumn{2}{c}{matched threshold} \\"
        "\n" r"\cmidrule(lr){2-6}\cmidrule(lr){7-8}" "\n"
        r"Method & $F_1$ & top-1 & delay & null alarms & healthy alarms "
        r"& $F_1$ & delay")


def wind(main=True):
    rows = []
    for src, title in (("multi", "trained on \\texttt{multi}, deployed on "
                        "\\texttt{single}"),
                       ("single", "trained on \\texttt{single}, deployed on "
                        "\\texttt{multi}")):
        runs = load(f"wind_{src}_L1_seed*.json")
        rows += [r"\multicolumn{8}{l}{\textbf{" + title.capitalize()
                 + r"}} \\"] + detector_rows(
                runs, 11, WIND, load(f"rca_wind_{src}_seed*.json"), "_",
                main=main)
        if src == "multi":
            rows.append(r"\midrule")
    if not main:
        write("wind_more.tex", "Wind tunnel: published thresholds and fixed "
              "tolerances. Columns as in Table~\\ref{tab:wind}.",
              "tab:windmore", "lccccccc", HEAD, rows)
        return
    write("wind.tex", "Hidden parameter changes in the wind tunnel "
          f"({len(runs)} seeds per direction). Alarm columns give the fraction of "
          "gates that alarm on unshifted streams and the fraction of "
          "unshifted gates that alarm on all streams. The delay is the "
          "median over seeds of the median delay in steps, with missed "
          "shifts counted as infinite. For the scaled tests one factor per run "
          "raises the threshold until at most 5\\% of the gates alarm on the "
          "nominal stretch that also sets the tolerance. The tuned "
          "tolerance is the smallest value of a grid that keeps this stretch "
          "quiet, or the largest value if none does; the latter happens for "
          "conditional CTM in two of three runs of the first direction. The matched columns rescale every "
          "threshold so that at most 5\\% of the gates on unshifted test "
          "streams alarm, which uses test labels and favours detectors "
          "whose own thresholds are poor. The offline methods do not use "
          "the trained model and ran once per direction.", "tab:wind", "lccccccc", HEAD,
          rows)


def cheetah(main=True):
    runs = hc_runs(range(1, 6))
    names = []
    for m, lab in (("cairn", "CAIRN"),
                   ("cairn_lagged_only", "CAIRN, lagged edges only"),
                   ("dense_gates", "Gates on full lagged graph")):
        names += [(f"{m}|{e}", lab + rf", $\varepsilon={e}$")
                  for e in ((0.1, 0.2, 0.3) if m == "cairn" else (0.1, 0.2))]
    names += [(f"band|{z}", f"CAIRN, bands of fixed width {z}")
              for z in (2, 4, 8, 16)]
    head = HEAD.replace("{2-6}", "{2-7}").replace("{7-8}", "{8-9}") \
        .replace("{5}{c}", "{6}{c}") \
        .replace("& healthy alarms", "& healthy alarms & null episodes")
    if not main:
        rows = detector_rows(runs, 17, names, [], "|", True, main, MAIN[:2])
        write("halfcheetah_more.tex", "HalfCheetah: thresholds that control "
              "each gate, published thresholds, and fixed tolerances (seeds 1 to 5). "
              "Columns as in Table~\\ref{tab:wind}; the additional column gives "
              "the fraction of healthy episodes in which any gate alarms.",
              "tab:cheetahmore", "lcccccccc", head, rows)
        return
    both, rows = (runs, hc_runs(FRESH_HC)), []
    for title, group in GROUPS:
        if not title.startswith(MAIN[:2]):
            continue
        rows.append(r"\multicolumn{9}{l}{\quad\emph{Threshold or tolerance "
                    + title + r"}} \\")
        for k, lab in group:
            k, c = k.format("|"), [lab]
            for R in both:
                a = [aggregate([s["det"][k] for s in o["streams"]], 17)
                     for o in R]
                c += [ms([x["f1"] for x in a]), ms([x["top1"] for x in a]),
                      delay([x["delay"] for x in a]),
                      ms([np.mean([s["det"][k]["fp"] > 0 for s in o["streams"]
                                   if not s["tgt"]]) for o in R])]
            rows.append(" & ".join(c))
    for k, lab in OFFLINE:
        t = [np.mean([s[k]["top1"] for s in o["streams"]])
             for o in load("rca_halfcheetah_seed*.json")]
        rows.append(" & ".join([lab, "--", ms(t)] + ["--"] * 6))
    write("halfcheetah.tex", "Silent actuator faults on HalfCheetah "
          "(five seeds in each block, twelve faults and six healthy episodes "
          "per seed). Seeds 6 to 10 were run after all settings were fixed. "
          "$F_1$, top-1, and delay as in Table~\\ref{tab:wind}; ``healthy'' is the "
          "fraction of healthy episodes in which any gate alarms. "
          "One rule, conformal calibration on whole nominal episodes, "
          "sets every method, with one number per method in the first group "
          "and one per mechanism in the second.", "tab:cheetah",
          "lcccccccc", r" & \multicolumn{4}{c}{seeds 1--5} & "
          r"\multicolumn{4}{c}{seeds 6--10} \\" "\n"
          r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}" "\n" "Method"
          + r" & $F_1$ & top-1 & delay & healthy" * 2, rows)


def hc_runs(seeds):
    return [o for o in load("halfcheetah_seed*.json") if o["seed"] in seeds]


def adaptation():
    rows = []
    sets = [("Wind tunnel, to \\texttt{single}",
             load("wind_multi_L1_seed*.json")),
            ("Wind tunnel, to \\texttt{multi}",
             load("wind_single_L1_seed*.json")),
            ("HalfCheetah", hc_runs(range(1, 6)))]
    from cairn.envs.mujoco_fault import VEL
    for lab, k in (("CAIRN, no refit", "stale"), ("CAIRN, local refit",
                                                  "local"),
                   ("CAIRN, full refit", "full"),
                   ("Full graph, no refit", "dense_stale"),
                   ("Full graph, full refit", "dense_full")):
        cells = [lab]
        for title, runs in sets:
            s, h = [], []
            for o in runs:
                if "adapt" in o:
                    it = [(x[k], [VEL[x["fault"]]]) for x in o["adapt"]]
                else:
                    it = [(x["adapt"][k], x["shifted"]) for x in o["streams"]
                          if "adapt" in x]
                a = np.array([x for x, _ in it])
                m = np.zeros_like(a, bool)
                for r, (_, t) in enumerate(it):
                    m[r, t] = True
                s.append(a[m].mean())
                h.append(a[~m].mean())
            cells += [ms(s, 3), ms(h, 3)]
        rows.append(" & ".join(cells))
    head = " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{t}}}"
                              for t, _ in sets) + " \\\\\n" \
        + r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}" + "\n" \
        + "Model " + "& shifted & healthy " * 3
    write("adaptation.tex", "Pinball loss (standardized units) after a "
          "shift, on data not used for the refit. In the wind tunnel the "
          "local refit touches the mechanisms that had alarmed; on "
          "HalfCheetah it is given the name of the faulty mechanism.",
          "tab:adapt", "lcccccc", head, rows)


KINDS = [("monotone", "Monotone effects"), ("even", "Even effects"),
         ("interaction", "Interaction")]


# Runs made after the method had been fixed (see the protocol section).
FRESH = "seed1[0-9].json"
ATTR = [("mix", "CAIRN, both shapes"),
        ("cut", "\\quad learned effect only"),
        ("linear", "\\quad linear shape only"),
        ("ols", r"Joint linear regression \citep{niggemann2026laplacediag}"),
        ("poly", "Cubic polynomial of each input"),
        ("pairs", "Quadratic and pairwise products"),
        ("gam", "Joint additive cubic regression"),
        ("gain", "Gain on one input of the learned network")]

SET = [("mix_covered", "\\quad true edge in the 95\\% set"),
       ("mix_size", "\\quad edges in the set")]


def row(cells):
    """A table row; one that starts with a macro carries its own ending."""
    s = " & ".join(cells)
    return s + r" \\" if s.startswith("\\") else s


def chain_at(streams, k, n):
    """Fraction of streams whose chain ends at the right edge.  The first gate
    that alarms is diagnosed; a missing, early or wrong alarm is a failure.  A
    stream that ends early is scored on all samples it has."""
    return np.mean([next((r[k] for r in reversed(rows) if r["n"] <= n), False)
                    for rows in streams])


def attribution():
    out, ns = [], (50, 100, 200, 400)
    for kind, lab in KINDS:
        seeds = [o["attribution"] for o in load(f"edgefault_{kind}_{FRESH}")]
        at = lambda k, n: [np.mean([r[k] for r in s if r["n"] == n])
                           for s in seeds]
        one = [r for s in seeds for r in s if r["n"] == 50]
        out += [r"\midrule"] * bool(out) + [
            r"\multicolumn{5}{l}{\textbf{" + lab + rf"}} ({len(one)} faults, "
            rf"mechanism given, chance {np.mean([1 / r['J'] for r in one]):.2f})}} \\"]
        out += [row([l] + [ms(at(k, n)) for n in ns]) for k, l in ATTR + SET]
    write("attribution.tex", "Which input edge of a faulty mechanism has "
          "changed: fraction of faults for which the correct edge ranks "
          "first, against the number of samples used. The mechanism is given, and all "
          "methods see the same scores and candidates. The last two rows of each block "
          "describe the confidence set of CAIRN.", "tab:edge",
          "lcccc", "Method & " + " & ".join(f"$n={n}$" for n in ns), out)


def chain():
    """Detection and diagnosis in sequence, on the robot and in the tunnel."""
    out, ns = [], (50, 100, 200, 400)
    robot = [(rf"torque $\times{g}$", [
        # Rows of a wrong first gate hold no hits: treat them as missing.
        [s["chain"]["rows"] if s["chain"]["gate"] in s["tgt"] else []
         for s in o["streams"] if s["gain"] == g]
        for o in hcstruct(FRESH_HC)]) for g in (0.3, 0.6)]
    wind = [(rf"deployed on \texttt{{{dst}}}", [
        [f["rows"] for f in o["c2"]["fault"]]
        for o in load(f"windstruct_{src}_seed*.json")])
        for src, dst in (("multi", "single"), ("single", "multi"))]
    for lab, pair in (("HalfCheetah", robot), ("Wind-tunnel responses", wind)):
        out += [r"\midrule"] * bool(out) + [
            r"\textbf{" + lab + "} & " + " & ".join(
                rf"\multicolumn{{4}}{{c}}{{{l}, {sum(map(len, s))} faults, chance "
                rf"{np.mean([1 / r[0]['J'] if r else 0 for x in s for r in x]):.2f}}}"
                for l, s in pair) + r" \\", r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}"]
        out += [row([l] + [ms([chain_at(x, k, n) for x in s])
                           for _, s in pair for n in ns]) for k, l in ATTR]
        out += [row([l] + [ms([np.mean([q[k] for r in x for q in r
                                        if q["n"] == n]) for x in s])
                           for _, s in pair for n in ns]) for k, l in SET]
    write("chain.tex", "Detection followed by diagnosis. The first gate that "
          "alarms is diagnosed, and a missed fault or a wrong first alarm "
          "counts as a failure. The rows on the confidence set describe the "
          "faults with a correct first alarm. Chance is the accuracy of a random "
          "choice of the edge after the same alarms.",
          "tab:chain", "lcccccccc",
          "Method" + "".join(f" & $n={n}$" for n in ns * 2), out)


FRESH_HC = range(6, 11)


def hcstruct(seeds):
    return [load(f"hcstruct_seed{s}.json")[0] for s in seeds]


def structure():
    rows = []
    names = [("cairn_band", "CAIRN, learned graph, velocity $\\to$ position within a step"),
             ("ordered_band", "Full graph, every velocity $\\to$ every position within a step"),
             ("own_band", "Full graph, own velocity $\\to$ position within a step"),
             ("oneway_band", "Learned graph, position $\\to$ velocity forbidden within a step"),
             ("free_band", "Learned graph, no constraint within a step"),
             ("lagged_band", "Learned graph, lagged edges only"),
             ("full_band", "Full lagged graph"),
             ("shared_band", "One network, inputs of the second row"),
             ("joint_band", "One network for all variables, lagged inputs"),
             ("cctm_margin", "Conditional CTM, one tolerance per score"),
             ("cctm_episode", "Conditional CTM, one threshold"),
             ("cairn_eps0.2", r"CAIRN, one tolerance $\varepsilon=0.2$")]
    for i, (seeds, lab) in enumerate((
            (range(1, 6), "Seeds 1--5, on which the bands had been compared before"),
            (FRESH_HC, "Seeds 6--10, run after all settings were fixed"))):
        R = hcstruct(seeds)
        rows += [r"\midrule"] * (i > 0) + [
            r"\multicolumn{8}{l}{\textbf{" + lab + r"}} \\"]
        for k, l in names:
            c = [l]
            for g in (0.3, 0.6):
                a = [aggregate([s["det"][k] for s in o["streams"]
                                if s["gain"] in (None, g)], 17) for o in R]
                c += [ms([x["f1"] for x in a]), ms([x["top1"] for x in a]),
                      delay([x["delay"] for x in a])]
            c.append(ms([np.mean([s["det"][k]["fp"] > 0 for s in o["streams"]
                                  if s["fault"] is None]) for o in R]))
            rows.append(" & ".join(c))
    write("structure.tex", "HalfCheetah with different models under the same "
          "monitor. The torque of one motor is multiplied by $0.3$ or by "
          "$0.6$. The first nine rows of each block use nominal bands. The last column is the "
          "fraction of healthy episodes with an alarm (six per seed).",
          "tab:structure", "lccccccc",
          r" & \multicolumn{3}{c}{torque $\times0.3$} & "
          r"\multicolumn{3}{c}{torque $\times0.6$} & \\" "\n"
          r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}" "\n"
          "Model and test" + r" & $F_1$ & top-1 & delay" * 2
          + " & healthy episodes", rows)


def wind_structure():
    rows = []
    R = {s: load(f"windstruct_{s}_seed*.json") for s in ("multi", "single")}
    for m, lab in (("cairn", "Learned graph"), ("full", "Full lagged graph"),
                   ("joint", "One network for all variables")):
        for v, l in (("tuned", r"tuned $\varepsilon$"), ("band", "nominal bands")):
            c = [f"{lab}, {l}"]
            for s in R:
                a = [aggregate([x["det"][f"{m}_{v}"] for x in o["c1"]], 11)
                     for o in R[s]]
                c += [ms([x["f1"] for x in a]), delay([x["delay"] for x in a]),
                      ms([x["null_rate"] for x in a]),
                      ms([x["healthy_rate"] for x in a])]
            rows.append(" & ".join(c))
    write("wind_structure.tex", "Wind tunnel with different models under the "
          "same monitor. For the bands, centres and spreads come from four "
          "blocks of $300$ steps and the width from the remaining nominal "
          "steps, all disjoint from the recalibration data. The random draws of "
          "the PIT differ from those of Table~\\ref{tab:wind}, which changes "
          "$F_1$ by up to $0.03$ for the same model. Columns as in "
          "Table~\\ref{tab:wind}.", "tab:windstructure", "lcccccccc",
          r" & \multicolumn{4}{c}{deployed on \texttt{single}} & "
          r"\multicolumn{4}{c}{deployed on \texttt{multi}} \\" "\n"
          r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}" "\n"
          "Model and tolerance" + " & $F_1$ & delay & null alarms & healthy alarms" * 2,
          rows)


REPAIR = [("refit", "Gradient refit"), ("noedge", "No edge (shift, scale)"),
          ("linear", "Linear inputs"), ("cut", "Learned edge effects"),
          ("gain", "Gains on one input of the learned network"),
          ("select", "Selected on held-out data")]


FAULTS = [("drive", r"Weak driver", r"$V\to i$"),
          ("backemf", r"Back-EMF", r"$\omega\to i$"),
          ("torque", r"Torque constant", r"$i\to\omega$"),
          ("coupling", "Mutual heating", r"$T'\to T$"),
          ("heating", r"Winding resistance", r"$i\to T$"),
          ("cooling", r"Failed fan", r"$\omega\to T$")]


def motor(n=100):
    rows = []
    for g, lab in (("known", "Parents from the motor equations"),
                   ("learned", "Learned graph")):
        R = [[r for r in o["attribution"] if r["n"] == n]
             for o in load(f"motorfault_{g}_{FRESH}")]
        rows += [r"\midrule"] * bool(rows) + [
            r"\multicolumn{8}{l}{\textbf{" + lab + r"} (chance "
            + f"{np.mean([1 / r['J'] for s in R for r in s]):.2f}" + r")} \\"]
        for k, l in ATTR + [("present", "Faulty edge in the graph")]:
            rows.append(row([l] + [
                ms([np.mean([r[k] for r in s if f is None or r["fault"] == f])
                    for s in R]) for f in [x[0] for x in FAULTS] + [None]]))
    write("motor.tex", "Two coupled DC motors: fraction of runs in which the "
          f"faulty edge ranks first after ${n}$ samples "
          f"({len(R)} seeds, both motors in turn).", "tab:motor", "lccccccc",
          "Method & " + " & ".join(l for _, l, _ in FAULTS) + " & all \\\\\n & "
          + " & ".join(e for _, _, e in FAULTS) + " & ", rows)


def repair():
    rows, ns = [], (50, 100, 200, 400, 1000)
    for i, (kind, lab) in enumerate(KINDS + [
            ("known", "Two DC motors, known graph"),
            ("robot", "HalfCheetah")]):
        runs = hc_runs(FRESH_HC) if kind == "robot" else load(
            f"motorfault_known_{FRESH}" if kind == "known"
            else f"edgefault_{kind}_{FRESH}")
        R = [[a["repair"] for a in o["adapt"]] if kind == "robot"
             else o["repair"] for o in runs]
        st = [np.mean([r["stale"] for r in s]) for s in R]
        rows += [r"\midrule"] * (i > 0) + [
            r"\multicolumn{6}{l}{\textbf{" + lab + r"} (loss without "
            "repair " + ms(st, 3) + r")} \\"]
        for k, l in REPAIR:
            rows.append(" & ".join([l] + [
                ms([np.mean([r[k][j] for r in s]) for s in R], 3)
                for j in range(len(ns))]))
    write("repair.tex", "Pinball loss of the faulty mechanism on held-out "
          "episodes after a repair from the first $n$ samples (standardized "
          "units).", "tab:repair", "lccccc",
          "Repair & " + " & ".join(f"$n={n:,}$".replace(",", "{,}")
                                   for n in ns), rows)


METHODS = [("cairn", "CAIRN"),
           ("cairn_lagged_only", "CAIRN, lagged edges only"),
           ("cairn_first_order", "CAIRN, first order only"),
           ("sc3d", r"SC3D \citep{das2026sc3d}"),
           ("gs_svar", r"Gumbel--Sinkhorn SVAR \citep{zhao2026learning}"),
           ("dot", r"Transformer gradients \citep{wang2026transformer}"),
           ("dynotears", r"DYNOTEARS \citep{pamfil2020dynotears}"),
           ("varlingam", r"VAR-LiNGAM \citep{hyvarinen2010estimation}"),
           ("pcmci", r"PCMCI / PCMCI$^+$ \citep{runge2020discovering}"),
           ("neural_granger", r"Neural Granger \citep{tank2021neural}"),
           ("granger", r"Granger lasso \citep{granger1969investigating}"),
           ("full", "Full lagged graph"), ("oracle", "True graph")]


def discovery():
    for setting, title in (
            ("first", "Lag one only, Gaussian noise"),
            ("rich", "Lag two and within-step edges, Gaussian noise"),
            ("rich_laplace", "Lag two and within-step edges, Laplace noise")):
        runs = load(f"discovery_{setting}_seed*.json")
        rows = []
        for k, lab in METHODS:
            if k not in runs[0]["methods"]:
                continue
            r = [o["methods"][k] for o in runs]
            con = "--" if setting == "first" \
                else ms([x["graph"]["contemp"]["f1"] for x in r])
            rows.append(" & ".join(
                [lab, ms([x["graph"]["lagged"]["f1"] for x in r]), con,
                 ms([x["graph"]["action"]["f1"] for x in r]),
                 ms([x["loc"]["f1"] for x in r]),
                 ms([x["loc"]["healthy_rate"] for x in r]),
                 f"${np.mean([x['seconds'] for x in r]):.0f}$"]))
        write(f"discovery_{setting}.tex", f"Structure learning ({title.lower()}"
              f"; {len(runs)} seeds). The first three columns are edge $F_1$ "
              "scores. Localization uses the same mechanisms, data and gates "
              "on each graph.".replace("gaussian", "Gaussian")
              .replace("laplace noise", "Laplace noise"),
              f"tab:disc-{setting}".replace("_", "-"), "lcccccc",
              r"Graph from & lagged & within step & action & localization "
              r"$F_1$ & healthy alarms & time (s)", rows)


def wind_graph():
    rows = []
    for k, lab in [("cairn", "CAIRN"),
                   ("cairn_wind", "CAIRN, graph used for monitoring")] + [
            x for x in METHODS if x[0] not in ("cairn", "oracle", "full")]:
        c = [lab]
        for src in ("multi", "single"):
            runs = load(f"windgraph_{src}_seed*.json")
            if k not in runs[0]["methods"]:
                break
            c += [ms([o["methods"][k][q] for o in runs])
                  for q in ("precision", "recall", "f1")]
        else:
            rows.append(" & ".join(c))
    write("wind_graph.tex", "Actuator edges learned from the nominal regimes "
          f"of the wind-tunnel recordings ({len(runs)} seeds; methods without "
          "random elements show no spread), against the published graph of the "
          "device.", "tab:windgraph", "lcccccc",
          r" & \multicolumn{3}{c}{\texttt{multi}} & "
          r"\multicolumn{3}{c}{\texttt{single}} \\" "\n"
          r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}" "\n"
          r"Method & precision & recall & $F_1$ & precision & recall & $F_1$",
          rows)


def corruption():
    runs = load("corrupt_rich_seed*.json")
    rows = []
    for kind, lab in (("none", "True graph"), ("add", "wrong edges added"),
                      ("drop", "true edges removed")):
        for k in ((0,) if kind == "none" else (2, 4, 8)):
            r = [next(c for c in o["corrupt"]
                      if c["kind"] == kind and c["k"] == k) for o in runs]
            rows.append(" & ".join(
                [lab if k == 0 else f"{k} {lab}", ms([x["f1"] for x in r]),
                 ms([x["recall"] for x in r]),
                 ms([x["healthy_rate"] for x in r])]))
    write("corruption.tex", f"Effect of graph errors on localization "
          f"({len(runs)} seeds, lag-two setting).", "tab:corrupt", "lccc",
          r"Graph & localization $F_1$ & recall & healthy alarms", rows)


def unknown():
    rows = []
    for noise in ("laplace", "gaussian"):
        runs = load(f"unknown_{noise}_0.01_seed*.json")
        rows += [r"\multicolumn{6}{l}{\emph{" + noise.capitalize()
                 + r" innovations}} \\"]
        for k, lab in (("innovation", "CAIRN (innovation unmixing)"),
                       ("idol", r"IDOL \citep{li2025identification}"),
                       ("ica_levels", "ICA on the observations"),
                       ("pca", "PCA"), ("true_state", "True state given")):
            r = [o["methods"][k] for o in runs]
            dh = [x["d_hat"] for x in r]
            rows.append(" & ".join(
                [lab, f"{min(dh)}--{max(dh)}" if min(dh) < max(dh)
                 else str(dh[0])]
                + [ms([x[q] for x in r]) for q in
                   ("mcc", "graph_f1", "loc_f1", "null_rate")]))
        if noise == "laplace":
            rows.append(r"\midrule")
    write("unknown.tex", f"State variables not given ({len(runs)} seeds; "
          "64-dimensional observations of eight variables). MCC is the mean "
          "absolute correlation after matching.", "tab:unknown", "lccccc",
          r"Representation & $\hat d$ & MCC & cross-edge $F_1$ "
          r"& localization $F_1$ & null alarms", rows)


def tolerance():
    runs = load("tolerance_case*.json")
    names = [("shaer", r"Conditional CTM \citep{shaer2026testing}"),
             ("dkw_mixture", "Age mixture, DKW tolerance"),
             ("exact_single", "Single start, exact tolerance"),
             ("exact_mixture", "Age mixture, exact tolerance")]

    def label(o):
        t = "from the start" if o["nu"] == 0 else f"after step {o['nu']}"
        if o["sd"] != 1:
            return rf"scale $\times{o['sd']}$ {t}"
        return rf"mean $+{o['shift']}$ {t}" if o["shift"] else "no change"

    rows = []
    for o in runs:
        c = [label(o)]
        for k, _ in names:
            r = o["methods"][k]
            c.append(f"{r['power']:.2f} / "
                     + ("--" if r["delay"] is None else f"{r['delay']:.0f}"))
        rows.append(" & ".join(c))
    worst = max(o["methods"]["exact_mixture"]["false"] or 0 for o in runs)
    write("tolerance.tex", "Fraction of replicates that alarm within "
          "3{,}000 steps of the change, and median delay in steps (a dash "
          f"when fewer than half alarm). {runs[0]['reps']} replicates, "
          r"$n=1{,}000$, $\delta=\beta=0.05$, tolerance "
          f"${runs[0]['eps_dkw']:.3f}$ (DKW) and "
          f"${runs[0]['eps_exact']:.3f}$ (exact). Conditional CTM is the "
          "authors' code. Alarms before the change count as misses; their "
          f"rate is at most ${worst:.4f}$ for the last column.",
          "tab:tolerance", "lcccc",
          "Change & " + " & ".join(n for _, n in names), rows)


if __name__ == "__main__":
    failed = []
    for f in (tolerance, wind, lambda: wind(False), cheetah,
              lambda: cheetah(False), adaptation, attribution, chain, repair,
              motor, structure, wind_structure, discovery, wind_graph,
              corruption, unknown):
        try:
            f()
            print("ok     ", f.__name__)
        except (IndexError, KeyError) as e:
            failed.append(f.__name__)
            print("missing", f.__name__, repr(e))
    if failed:
        sys.exit("tables not updated: " + ", ".join(failed))
