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
from scipy.stats import wilcoxon

ROOT =os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from experiments.scoring import aggregate

RES, OUT = os.path.join(ROOT, "results"), os.path.join(ROOT, "paper", "tables")


def load(pat, count=None):
    out = []
    for p in sorted(glob.glob(os.path.join(RES, pat)),
                    key=lambda q: [int(x) for x in re.findall(r"\d+", q)]):
        with open(p) as f:
            out.append(json.load(f))
    if not out or count not in (None, len(out)):
        raise IndexError(f"no results match {pat} (need {count})")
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


def write(name, caption, label, cols, head, rows, star=False, size=""):
    body = "\n".join(r if r.startswith("\\") else r + r" \\" for r in rows)
    with open(os.path.join(OUT, name), "w") as f:
        f.write("\\begin{table}[tbp]\n\\centering\n" + size + "\\caption{" + caption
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
          "quiet. The matched columns rescale every "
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
FRESH = "seed3[0-9].json"  # diagnosis runs, seeds 30 to 39
DIAG = 10  # files required for each diagnosis system
ATTR = [("mix3", "CAIRN, three signatures"),
        ("cut", "\\quad cut effect only"),
        ("grad", "\\quad gradient effect only"),
        ("linear", "\\quad input only"),
        ("ols", r"LaplaceDiag-inspired joint linear regression \citep{niggemann2026laplacediag}"),
        ("poly", "Cubic polynomial of each input"),
        ("pairs", "Quadratic and pairwise products"),
        ("gam", "Joint additive cubic regression"),
        ("gain", "Gain on one input of the learned network")]

SET = [("mix3_covered", "\\quad CAIRN: true edge in the 95\\% set"),
       ("mix3_size", "\\quad CAIRN: edges in the set"),
       ("full", "\\quad CAIRN: set equals all candidates")]


def _get(r, k):
    """A field of a diagnosis row; ``full`` says whether the set is all candidates."""
    return float(r["mix3_size"] >= r["J"]) if k == "full" else r[k]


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
        seeds = [o["attribution"] for o in load(f"edgefault_{kind}_{FRESH}", DIAG)]
        at = lambda k, n: [np.mean([_get(r, k) for r in s if r["n"] == n])
                           for s in seeds]
        one = [r for s in seeds for r in s if r["n"] == 50]
        out += [r"\midrule"] * bool(out) + [
            r"\multicolumn{5}{l}{\textbf{" + lab + rf"}} ({len(one)} faults, "
            rf"mechanism given, chance {np.mean([1 / r['J'] for r in one]):.2f})}} \\"]
        out += [row([l] + [ms(at(k, n)) for n in ns]) for k, l in ATTR + SET]
    write("attribution.tex", "Which input edge of a faulty mechanism has "
          "changed: fraction of faults for which the correct edge ranks "
          "first, against the number of samples used. The mechanism is given, and all "
          "methods see the same scores and candidates. The last three rows of each block "
          "describe the confidence set of CAIRN. Seeds 30 to 39.", "tab:edge",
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
        out += [row([l] + [ms([np.mean([_get(q, k) for r in x for q in r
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
          ("grad", "Gradient effects"),
          ("average", "Average over cut and gradient"),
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
             for o in load(f"motorfault_{g}_{FRESH}", DIAG)]
        rows += [r"\midrule"] * bool(rows) + [
            r"\multicolumn{8}{l}{\textbf{" + lab + r"} (chance "
            + f"{np.mean([1 / r['J'] for s in R for r in s]):.2f}" + r")} \\"]
        for k, l in ATTR + [("present", "Faulty edge in the graph")]:
            rows.append(row([l] + [
                ms([np.mean([r[k] for r in s if f is None or r["fault"] == f])
                    for s in R]) for f in [x[0] for x in FAULTS] + [None]]))
    write("motor.tex", "Two coupled DC motors: fraction of runs in which the "
          f"faulty edge ranks first after ${n}$ samples "
          f"({len(R)} seeds 30 to 39, both motors in turn).", "tab:motor", "lccccccc",
          "Method & " + " & ".join(l for _, l, _ in FAULTS) + " & all \\\\\n & "
          + " & ".join(e for _, _, e in FAULTS) + " & ", rows)


def repair():
    rows, ns = [], (50, 100, 200, 400, 1000)
    for i, (kind, lab) in enumerate(KINDS + [
            ("known", "Two DC motors, known graph"),
            ("robot", "HalfCheetah")]):
        runs = hc_runs(FRESH_HC) if kind == "robot" else load(
            f"motorfault_known_{FRESH}" if kind == "known"
            else f"edgefault_{kind}_{FRESH}", DIAG)
        R = [[a["repair"] for a in o["adapt"]] if kind == "robot"
             else o["repair"] for o in runs]
        st = [np.mean([r["stale"] for r in s]) for s in R]
        rows += [r"\midrule"] * (i > 0) + [
            r"\multicolumn{6}{l}{\textbf{" + lab + r"} (loss without "
            "repair " + ms(st, 3) + r")} \\"]
        for k, l in REPAIR:
            ok = all(k in r for s in R for r in s)
            rows.append(" & ".join([l] + [
                ms([np.mean([r[k][j] for r in s]) for s in R], 3) if ok else "--"
                for j in range(len(ns))]))
    write("repair.tex", "Pinball loss of the faulty mechanism on held-out "
          "episodes after a repair from the first $n$ samples after the fault "
          "(standardized units). On HalfCheetah these are consecutive steps of one episode of "
          "$1{,}000$ steps per motor, with the motor at $30\\%$ from the first step, and the "
          "loss is measured on three further episodes with the same fault.", "tab:repair", "lccccc",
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


MISS = {"x + x^2": "x+x^2", "sin 2x": r"\sin 2x", "tanh 2x": r"\tanh 2x"}


def misspec():
    rows = []
    R = [x for x in load("theory_checks.json")[0]["shapes"] if x["clip"]]
    for i, f in enumerate(MISS):
        rows += [r"\midrule"] * bool(i)
        for x in (y for y in R if y["f"] == f):
            rows.append(" & ".join([f"${MISS[f]}$, $a={x['gain']}$"]
                                   + [f"{x[k]:.2f}" for k in ("cut", "grad", "linear", "all")]
                                   + [f"{x['size']:.2f}", f"{x['covered']:.2f}"]))
    write("misspec.tex", "A gain inside a known function. The input $x$ of $f$ is "
          "multiplied by the gain $a$; $100$ samples, four correlated candidate "
          "inputs, $300$ simulations per row, scores clipped at $\\pm3.7$. Fraction "
          "of simulations in which the right input ranks first, for one signature "
          "(cut, gradient, input) and for the average over the three (average), and the "
          "$95\\%$ set of the latter (mean size and coverage).", "tab:misspec",
          "lcccccc", r" & \multicolumn{4}{c}{accuracy} & \multicolumn{2}{c}{$95\%$ set} \\"
          "\n" r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}" "\n"
          "Function and gain & cut & grad & linear & average & size & coverage", rows)


def blind():
    R = load("theory_checks.json")[0]["blind"]
    num = lambda v: "--" if v is None else f"${v:.1f}$" if v % 1 else f"${v:.0f}$"
    rows = []
    for i, (mode, lab) in enumerate((("uniform", "PITs stay uniform"),
                                     ("shift", "Unit spread, $b=0$"))):
        rows += [r"\midrule"] * bool(i) + [rf"\multicolumn{{8}}{{l}}{{\textbf{{{lab}}}}} \\"]
        for x in (y for y in R if y["mode"] == mode):
            rows.append(" & ".join([f"${x['kappa']}$",
                                    f"${x['T']:,}$".replace(",", "{,}"),
                                    f"{x['pit_detected']:.2f}", num(x["pit"]),
                                    f"{x['edge_detected']:.2f}", num(x["edge"]),
                                    num(x.get("pit_bound")),
                                    num(2 * np.log(20) / x["kappa"] ** 2) if "pit_bound" in x else "--"]))
    write("blind.tex", "Blind spot of the PIT gate. Each row has $100$ episodes "
          "with a change at the start; a gate alarms when its evidence reaches "
          "$20$. In each step the score $C$ is standard normal and the PIT is "
          "$u=\\Phi(-\\kappa C+s\\varepsilon)$ with $\\varepsilon$ standard normal, "
          "$\\kappa$ the strength of the dependence on $C$, and $s=\\sqrt{1-\\kappa^2}$ "
          "(uniform PITs) or $s=1$ (unit spread). Detected: fraction of episodes with "
          "an alarm after the change. "
          "Delays are medians in steps (a median ending in $.5$ has one decimal), "
          "and -- where fewer than half of the "
          "episodes are detected. The edge gate adds one bet on the score to the "
          "PIT bets. The bounds are $\\log 20$ divided by the "
          "Kullback--Leibler divergences \\eqref{eq:klgauss}: no test of the PITs, or of "
          "the pairs of PIT and score, that alarms with probability one has a smaller "
          "expected delay. Stream "
          "length $T$: $5{,}000$ steps in the uniform mode and "
          "$\\min(20000, 400/\\kappa^3)$ in the shift mode.", "tab:blind",
          "lrrrrrrr", r"$\kappa$ & $T$ & PIT detected & PIT delay & edge detected "
          r"& edge delay & PIT bound & pair bound", rows)


def copies():
    R = load("theory_checks.json")[0]["copies"]
    rows = []
    for life, lab in ((None, "all copies kept"), (4, "$c=4$"), (1, "$c=1$")):
        c = [lab]
        for T in (2000, 8000, 32000):
            x = next(y for y in R if y["T"] == T and y["life"] == life)
            c += [f"{x['live']}", f"{x['us_per_step']:.1f}",
                  f"{x['delay']:.1f}" if x["delay"] % 1 else f"{x['delay']:.0f}"]
        rows.append(" & ".join(c))
    worst = max(x["false"] for x in R)
    note = ("No copy set raised a false alarm before the change." if worst == 0 else
            f"The largest false-alarm rate before the change is ${worst:.3f}$.")
    write("copies.tex", "Gate copies with lifetimes. Each row runs $20$ parallel "
          "streams of $T$ steps with the change at step $T/2$, so $T/2$ steps "
          "come before it and $T/2$ after it. Active copies: copies alive at the "
          "end of a stream. The life $c$ of a copy: copy $j$, started at grid point "
          "$j$ of spacing $25$, bets for $c$ times the largest power of two dividing "
          "$j$ grid points. Time: wall-clock microseconds per step for the $20$ "
          "streams together. Delay: median steps after the change, with a miss "
          f"counted as $T$. {note}", "tab:copies", "lrrrrrrrrr",
          r" & \multicolumn{3}{c}{$T=2{,}000$} & \multicolumn{3}{c}{$T=8{,}000$} "
          r"& \multicolumn{3}{c}{$T=32{,}000$} \\" "\n"
          r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}" "\n"
          r"Copies" + " & active & $\\mu$s per step & delay" * 3, rows)


INPUT_SYS = [("monotone", "Monotone effects"), ("even", "Even effects"),
             ("interaction", "Interaction"), ("motor-known", "Two motors, known graph"),
             ("motor-learned", "Two motors, learned graph"), ("robot", "HalfCheetah")]
INPUT_M = [("pit", "PIT only"), ("cut", "PIT and cut bets (CAIRN)"),
           ("poly", "PIT and quadratic bets"), ("grad", "PIT and gradient bets"),
           ("linear", "PIT and input bets"), ("ctm", CTM),
           ("cusum", r"CUSUM \citep{page1954continuous}")]


def detect(files, m, keep):
    """Delay of every fault with the given remaining gain, pooled over files.
    A fault is detected when its mechanism alarms after the onset; the first
    alarm of a mechanism before the onset makes it missed (delay inf)."""
    return [a[s["node"]] - o["pre"] if a[s["node"]] >= o["pre"] else np.inf
            for o in files for s, a in zip(o["streams"], o["alarms"][m])
            if s.get("keep") == keep]


def healthy(files, m):
    h = [max(a) >= 0 for o in files for s, a in zip(o["streams"], o["alarms"][m])
         if s["node"] is None]
    return sum(h), len(h)


def input_block(s, lab, methods=None):
    """Header line and one line per method for one system."""
    files = load("inputgate_robot_seed*.json" if s == "robot"
                 else f"inputgate_{s}_seed2[0-9].json")
    out = [rf"\multicolumn{{5}}{{l}}{{\textbf{{{lab}}}}}"]
    for m, name in methods or INPUT_M:
        c = [name]
        if not all(m in o["alarms"] for o in files):  # robot: no CTM, CUSUM
            out.append(" & ".join([name] + ["n/a"] * 4))
            continue
        for g in (0.3, 0.6, 0.8):
            d = detect(files, m, g)
            med = np.median(d)
            c.append(f"{np.mean(np.isfinite(d)):.2f} / "
                     + ("--" if np.isinf(med) else f"{med:.0f}"))
        k, n = healthy(files, m)
        c.append(f"{k}/{n}")
        out.append(" & ".join(c))
    return out


def inputs_more():
    """The two combined sets of bets that Table tab:inputs leaves out."""
    M = [("cut+linear", "PIT, cut, and input bets"), ("cut+grad", "PIT, cut, and gradient bets")]
    left = [input_block(s, lab, M) for s, lab in INPUT_SYS[:3]]
    right = [input_block(s, lab, M) for s, lab in INPUT_SYS[3:]]
    rows = []
    for i in range(3):
        rows += [r"\midrule"] * bool(i)
        rows += [row([a, b]) for a, b in zip(left[i], right[i])]
    head = " & ".join(["Method", "$0.3$", "$0.6$", "$0.8$", "healthy alarms"] * 2)
    write("inputs_more.tex", "The two combinations of bets that Table~\\ref{tab:inputs} "
          "leaves out, with the same episodes, seeds, and entries.", "tab:inputsmore",
          "lcccc@{\\hspace{1.5em}}lcccc", head, rows, size="\\small\n")


def inputs():
    # Two halves side by side: three systems each, with equal numbers of lines.
    left = [input_block(s, lab) for s, lab in INPUT_SYS[:3]]
    right = [input_block(s, lab) for s, lab in INPUT_SYS[3:]]
    rows = []
    for i in range(3):
        rows += [r"\midrule"] * bool(i)
        rows += [row([a, b]) for a, b in zip(left[i], right[i])]
    head = " & ".join(["Method", "$0.3$", "$0.6$", "$0.8$", "healthy alarms"] * 2)
    write("inputs.tex", "Detection when only the strength of one input edge changes, "
          "pooled over ten seeds (HalfCheetah: seeds 1 to 10; the others: seeds 20 to "
          "29). A fault multiplies one input of one mechanism by "
          "the remaining gain (columns $0.3$, $0.6$, $0.8$) from step $200$; an "
          "episode has $200$ healthy steps and $800$ further steps. Cells: fraction "
          "of faults detected / median delay in steps (-- if infinite; a missed "
          "fault counts as infinite). Quadratic bets use degree-two polynomials of "
          "all inputs that are parents in the learned graph, products of two included. "
          "The last column: healthy episodes with any alarm, out of all healthy "
          "episodes. On HalfCheetah the conditional CTM and CUSUM were not run with "
          "this protocol: n/a.", "tab:inputs",
          "lcccc@{\\hspace{1.5em}}lcccc", head, rows, size="\\small\n")


LOOP_SYS = [("monotone", "Monotone"), ("even", "Even"), ("interaction", "Interaction"),
            ("motor-known", "Motors known"), ("motor-learned", "Motors learned")]
LOOP_ON, LOOP_OFF = (2000, 5000), 8000  # as in closed_loop.py
LOOP_V = [("none", "No action"), ("closed", "Closed form or healthy model"),
          ("refit", "Refit or healthy model"),
          ("cairn", "CAIRN (closed form, refit, or healthy model)"),
          ("PIT gates", r"\quad same, alarms from the PIT only"),
          ("CUSUM alarms", r"\quad same, alarms from CUSUM"),
          ("no signatures", "Quadratic bets, linear repair, refit"),
          ("forced refit", "Refit without a check"),
          ("all mechanisms", "Refit of all mechanisms"),
          ("periodic refit", r"Refit of all every 1{,}000 steps"),
          ("recursive", "Recursive least squares")]
NO_ALARM = ("periodic refit", "recursive")  # alarm statistics are dashes


def present(runs, kind):
    """Whether every stream of the runs has the variant; a notice otherwise."""
    ok = all(kind in s["variants"] for o in runs for s in o["streams"])
    if not ok:
        print(f"variant {kind!r} absent from the loop files, row skipped")
    return ok


def excess(o, kind):
    """Total excess loss of one loop run, mean over its streams."""
    return np.mean([np.array(s["variants"][kind]["excess"]).sum() for s in o["streams"]])


def first_events(o, kind):
    """For every fault: its first event of the mechanism during the fault, the
    input it blames, whether that input is in the graph, and the onset."""
    for s in o["streams"]:
        ev = s["variants"][kind]["events"]
        for k, (a, b, g) in enumerate(s["targets"]):
            hit = [e for e in ev[a] if LOOP_ON[k] <= e["alarm"] < LOOP_OFF]
            yield (min(hit, key=lambda e: e["alarm"]) if hit else None), b, g, LOOP_ON[k]


def loop():
    R = {s: load(f"loop_{s}_seed2[0-9].json") for s, _ in LOOP_SYS}
    ALL = [o for s, _ in LOOP_SYS for o in R[s]]
    V = [(k, lab) for k, lab in LOOP_V if present(ALL, k)]
    rows = [row([lab] + [ms([excess(o, k) for o in R[s]], 1) for s, _ in LOOP_SYS])
            for k, lab in V]
    write("loop.tex", "Total excess pinball loss over the true conditional "
          "quantiles, summed over the four periods (before the first fault, with "
          "the first fault only, with both faults, after recovery) and over the "
          "nodes. Mean and standard deviation over ten seeds; each seed value is the "
          "mean over three streams with two faults each. Lower is better.",
          "tab:loop", "lccccc", "Variant & " + " & ".join(n for _, n in LOOP_SYS),
          rows)

    N = sum(len(s["targets"]) for o in ALL for s in o["streams"])
    streams = sum(len(o["streams"]) for o in ALL)
    rows = []
    for k, lab in V:
        F = [f for o in ALL for f in first_events(o, k)]
        det = [(e, b, g, on) for e, b, g, on in F if e is not None]
        dl = [e["alarm"] - on for e, _, _, on in det]
        E = [(e["edge"] == b, g) for e, b, g, _ in det if "edge" in e]
        ev = [e for o in ALL for s in o["streams"] for n in s["variants"][k]["events"]
              for e in n]
        ch = [e["change"] for e in ev if "change" in e and e.get("choice") != "current"]
        sec = [e["seconds"] for e in ev if "seconds" in e]
        rep = [e for e in ev if "choice" in e]
        alarm = k not in NO_ALARM
        rows.append(row([lab,
                         f"{len(det)}/{len(F)}" if alarm else "--",
                         "--" if not alarm or not dl else f"{np.median(dl):.0f}",
                         "--" if not rep else f"{sum(e['choice'] != 'current' for e in rep) / streams:.2f}",
                         "--" if not ch else f"{np.mean(np.array(ch) > 0):.2f}",
                         "--" if not alarm or not E else f"{sum(x for x, _ in E)}/{len(E)} "
                         f"({sum(x for x, g in E if g)}/{sum(g for _, g in E)})",
                         "--" if not sec else f"{np.mean(sec):.2f}"]))
    write("loopstats.tex", f"Loop statistics pooled over the five settings and ten "
          f"seeds ($N={N}$ faults). A fault is alarmed when its mechanism raises an "
          "alarm between its onset and the end of the fault, with the delay in steps "
          "from the onset. Replaced: mechanisms put in service other than the current "
          "one, per stream. Harmful: share of the exchanges after which "
          "the prediction became worse. For this we apply the old and the new mechanism to "
          "the same later samples, from the exchange to the next change of the system "
          "(second fault, recovery, or end of the stream), and compare their mean realized "
          "pinball loss; the few exchanges with fewer than $100$ such samples are left "
          "out. Edge named: share of alarmed faults whose "
          "first event blames the true input; in parentheses, the faults whose target "
          "edge is in the graph, since an edge outside it cannot be named. Seconds: "
          "mean time per event. Variants without alarms show dashes in the alarm "
          "columns. A dash also means that no event of the variant has the quantity.",
          "tab:loopstats", "lcccccc",
          "Variant & alarmed & median delay & replaced per stream & harmful "
          "& edge named & seconds per event", rows)

def seed_rates(files, m, g):
    return np.array([np.mean(np.isfinite(detect([o], m, g))) for o in files])


def holm(p):
    """Holm step-down adjustment of the p-values p."""
    p = np.asarray(p, float)
    o, adj, run = np.argsort(p), np.empty(len(p)), 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def wil(d):
    d = np.asarray(d, float)
    return 1.0 if np.all(d == 0) else float(wilcoxon(d).pvalue)


def pfmt(p):
    return "$<$0.01" if p < .01 else f"{p:.3f}"


def family(title, rows):
    """rows: (label, differences over seeds for each system).  Holm within the family."""
    H = holm([wil(d) for _, D in rows for d in D]).reshape(len(rows), -1)
    out = [rf"\multicolumn{{6}}{{l}}{{\textbf{{{title}}}}} \\"]
    for (lab, D), hp in zip(rows, H):
        cells = [lab]
        for d, h in zip(D, hp):
            c = f"{np.mean(d):.3f} ({pfmt(h)})"
            cells.append(rf"\textbf{{{c}}}" if h < .05 else c)
        out.append(" & ".join(cells))
    return out


# Loop variants added after the ablations had been run and tested as one family.
ADDED = ("CUSUM alarms", "no signatures", "periodic refit", "recursive")


def tests():
    SYS = [s for s, _ in LOOP_SYS]
    ATT = {"monotone": f"edgefault_monotone_{FRESH}",
           "even": f"edgefault_even_{FRESH}",
           "interaction": f"edgefault_interaction_{FRESH}",
           "motor-known": f"motorfault_known_{FRESH}",
           "motor-learned": f"motorfault_learned_{FRESH}"}
    att = {s: load(ATT[s], DIAG) for s in SYS}
    inp = {s: load(f"inputgate_{s}_seed2[0-9].json") for s in SYS}
    fams = []
    for m, title in (("pit", "A. Detection: PIT and cut bets against PIT only "
                      "(rate of detection)"), ("cusum", "B. Detection: cut bets against CUSUM")):
        fams.append(family(title, [(f"Gain ${g}$", [
            seed_rates(inp[s], "cut", g) - seed_rates(inp[s], m, g) for s in SYS])
            for g in (0.3, 0.6)]))
    CMP = [("ols", "Joint linear regression"), ("poly", "Cubic polynomial of each input"),
           ("pairs", "Quadratic and pairwise products"),
           ("gam", "Joint additive cubic regression"), ("gain", "Gain on one input")]
    for n, letter in ((50, "C"), (100, "D")):
        fams.append(family(f"{letter}. Diagnosis at $n={n}$: CAIRN (three signatures) "
                           "against the other methods", [(lab, [np.array([np.mean(
                               [r["mix3"] - r[m] for r in o["attribution"] if r["n"] == n])
                               for o in att[s]]) for s in SYS]) for m, lab in CMP]))
    try:
        L = {s: load(f"loop_{s}_seed2[0-9].json") for s in SYS}
        ALL = [o for s in SYS for o in L[s]]
        comps = [(k, lab) for k, lab in (
            ("refit", "Refit or healthy model"), ("forced refit", "Refit without a check"),
            ("all mechanisms", "Refit of all mechanisms"), ("PIT gates", "Same, PIT gates"),
            ("CUSUM alarms", "Same, alarms from CUSUM"),
            ("no signatures", "Quadratic bets, linear repair, refit"),
            ("periodic refit", "Refit of all every 1,000 steps"),
            ("recursive", "Recursive least squares")) if present(ALL, k)]
        for new, title in ((False, "E. Loop: CAIRN against its ablations (total excess loss)"),
                           (True, "F. Loop: CAIRN against the comparators added last "
                                  "(total excess loss)")):
            fams.append(family(title, [
                (lab, [np.array([excess(o, "cairn") - excess(o, k) for o in L[s]])
                       for s in SYS]) for k, lab in comps if (k in ADDED) == new]))
    except IndexError as e:
        print("tests: block E skipped,", e)
    rows = []
    for i, f in enumerate(fams):
        rows += [r"\midrule"] * bool(i) + f
    write("tests.tex", "Paired comparisons over seeds, one Holm family per block. Each "
          "cell gives the mean difference over ten seeds, with the Holm-corrected $p$ "
          "in parentheses (two-sided Wilcoxon signed-rank test); bold where the "
          "corrected $p$ is below $0.05$. A: rate of detection, PIT and cut bets minus "
          "PIT only, at gains $0.3$ and $0.6$. B: rate of detection, cut bets minus "
          "CUSUM. C and D: accuracy of the top edge at $n=50$ and $n=100$, CAIRN "
          "(three signatures) minus the other method, so positive favours CAIRN. The "
          "diagnosis runs use seeds 30 to 39. E and F: total excess loss, CAIRN "
          "minus the other variant, so negative favours CAIRN. The variants in F were "
          "added after those in E had been tested. With ten seeds the smallest "
          "possible uncorrected $p$ is $0.002$. F is exploratory. If E and F are "
          "corrected as one family of $40$ comparisons, none is significant at $0.05$: the "
          "$17$ comparisons whose sign agrees in all ten seeds get $p=0.078$.",
          "tab:tests", "lccccc",
          "Comparison & Monotone & Even & Interaction & Motors known & Motors learned",
          rows, size="\\small\n")

ORDER_V = [("pit", "PIT only"), ("cut", "PIT and cut signature (CAIRN)"),
           ("grad", "PIT and gradient signature"), ("linear", "PIT and linear bets"),
           ("quadratic", "PIT and quadratic bets"), ("cubic", "PIT and cubic bets"),
           ("quartic", "PIT and bets of degree four"),
           ("oracle", "PIT and the true effect"),
           ("ctm", "Conditional CTM, tolerance per score"), ("cusum", "CUSUM")]


def order_delays(files, v, keep):
    """Per file, the delay of every fault with this gain; an alarm before the
    change counts as a miss."""
    out = []
    for o in files:
        a = [x[0] for s, x in zip(o["streams"], o["alarms"][v]) if s["keep"] == keep]
        out.append([x - o["pre"] if x >= o["pre"] else np.inf for x in a])
    return np.array(out, float)


def order():
    R = {k: load(f"order_k{k}_seed2[0-9].json", 10) for k in (2, 3, 4)}
    Q = {k: load(f"quartic_k{k}_seed2[0-9].json", 10) for k in R}
    for k in R:  # the degree-four run repeats the streams of the first run
        for o, q in zip(R[k], Q[k]):
            assert o["seed"] == q["seed"] and o["streams"] == q["streams"]
            assert all(q["info"][v]["same_alarms"] for v in ("cut", "cubic"))
            o["alarms"]["quartic"] = q["alarms"]["quartic"]
    rate = lambda k, v, g: np.isfinite(order_delays(R[k], v, g)).mean(1)
    comp = [(v, k, g) for v in ("quadratic", "cubic") for k in R for g in (0.3, 0.6)]
    d = {c: rate(c[1], "cut", c[2]) - rate(c[1], c[0], c[2]) for c in comp}
    for c, p in zip(comp, holm([wil(d[c]) for c in comp])):
        print("order: cut -", *c, f"{d[c].mean():.3f} p={p:.3f}")
    rows = []
    for v, lab in ORDER_V:
        cells = [lab]
        for k in R:
            for g in (0.3, 0.6):
                D = order_delays(R[k], v, g)
                m = np.median(D)
                cells.append(f"${np.isfinite(D).mean():.2f}$ "
                             f"({'--' if np.isinf(m) else f'{m:.0f}'})")
        null = [x[0] >= 0 for k in R for o in R[k]
                for s, x in zip(o["streams"], o["alarms"][v]) if s["node"] is None]
        rows.append(" & ".join(cells + [f"{sum(null)}/{len(null)}"]))
    # Betting feature of the interacting inputs (columns 1, ..., k of the actions).
    c = [np.mean([abs(o["corr_feature"][o["inputs"].index(j + 2)])
                  for o in Q[k] for j in range(k) if j + 2 in o["inputs"]]) for k in Q]
    for k in Q:
        for v in ("cut", "cubic", "quartic"):
            I = [o["info"][v] for o in Q[k]]
            print("order:", k, v, "bets", sorted({x["bets"] for x in I}), "microseconds per step",
                  f"{np.mean([x['payoff_us'] for x in I]):.1f} + {np.mean([x['gate_us'] for x in I]):.1f}",
                  "certified", all(x["certified"] for x in I))
    write("order.tex", "Detection when only an interaction of $k$ inputs weakens: rate of "
          "detection and, in parentheses, median delay in steps (-- if fewer than half "
          "of the faults are found), for two remaining gains. Ten seeds with $30$ "
          "faulty episodes for each gain. Healthy: healthy episodes with an alarm. The correlation of "
          "the normalized cut signatures of the $k$ inputs with the true effect is on average "
          + ", ".join(f"${x:.2f}$" for x in c) + " for $k=2,3,4$.", "tab:order", "lccccccc",
          r" & \multicolumn{2}{c}{$k=2$} & \multicolumn{2}{c}{$k=3$} & "
          r"\multicolumn{2}{c}{$k=4$} & \\ Bets & "
          + " & ".join(["$0.3$ & $0.6$"] * 3) + " & healthy", rows)


def stress():
    R = {k: load(f"stress_{k}_seed2[0-9].json") for k, _ in KINDS}

    def cells(lab, f):
        return row([lab] + [ms([f(o) for o in R[k]]) for k, _ in KINDS])

    def graph(name, present=None):
        return lambda o: np.mean([r.get("mix3", False) for r in o["graph"]
                                  if r["graph"] == name and (present is None
                                                             or r["present"] == present)])

    def mask(k):
        return lambda o: np.mean([r[k] for r in o["mask"] if r["n"] == 50])

    def pair(n, key):
        return lambda o: np.mean([(not r["any"]) if key == "none" else r[key]
                                  for r in o["pairs"] if r["n"] == n])

    block = lambda t: rf"\multicolumn{{4}}{{l}}{{\textbf{{{t}}}}} \\"
    rows = [block("Graph given to the diagnosis ($n=100$, gain $0.3$, three signatures)")]
    for name, lab in (("true", "True graph"), ("add4", "4 wrong edges added"),
                      ("add8", "8 wrong edges added"), ("full", "Full graph"),
                      ("drop4", "4 true edges removed"), ("drop8", "8 true edges removed")):
        rows.append(cells(lab, graph(name)))
        if name.startswith("drop"):
            rows.append(cells(r"\quad faulty edge still in the graph", graph(name, True)))
    rows += [r"\midrule", block("Masking of the cut signature ($n=50$)")]
    rows += [cells(lab, mask(k)) for k, lab in (
        ("zero", "Training mean (default)"),
        ("marginal", "Average over 32 calibration values"),
        ("conditional", "Prediction from the other inputs"))]
    rows += [r"\midrule", block("Two edges of one mechanism change")]
    for n in (100, 400):
        for key, lab in (("top_one", "top-ranked edge is one of the two"),
                         ("top_two", "the two top-ranked are the two"),
                         ("both", "95\\% set contains both"),
                         ("none", "95\\% set contains none")):
            rows.append(cells(f"$n={n}$: {lab}", pair(n, key)))
    write("stress.tex", "Stress tests of the edge diagnosis, mean and standard "
          "deviation over seeds. Graph: the diagnosis uses a graph refit from "
          "scratch with wrong edges added or true edges removed; the entry is the "
          "top-1 rate over the $18$ single faults at gain $0.3$, a faulty edge missing "
          "from the graph counting as a failure (the indented row only counts faults "
          "whose edge is still in the graph). Masking: top-1 rate of the cut "
          "signature at $n=50$ when the input is set to zero, replaced by values of "
          "the calibration data, or replaced by its prediction from the other "
          "parents. Two edges: both parents of one node weakened to $0.3$ ($18$ pairs "
          "per seed); the $95\\%$ set is the confidence set from the averaged evidence of the three "
          "signatures.", "tab:stress", "lccc", "Model and test & "
          + " & ".join(l for _, l in KINDS), rows)


def stopping():
    R = {k: load(f"stress_{k}_seed2[0-9].json") for k, _ in KINDS}
    L = {k: load(f"stoplearned_{k}_seed2[0-9].json", 10) for k, _ in KINDS}
    rows = []
    for i, (k, lab) in enumerate(KINDS):
        rows += [r"\midrule"] * bool(i) + [rf"\multicolumn{{10}}{{l}}{{\textbf{{{lab}}}}} \\"]
        for g in (0.3, 0.6, 0.8):
            S = [s for o in R[k] for s in o["strength"] if s["gain"] == g]
            top = [ms([np.mean([r["mix3"] for s in o["strength"] if s["gain"] == g
                                for r in s["rows"] if r["n"] == n]) for o in R[k]])
                   for n in (50, 100, 200, 400)]
            stopped = [s["stop_n"] for s in S if s["stop_n"] is not None]
            med = np.median([s["stop_n"] if s["stop_n"] is not None else np.inf for s in S])
            right = [s["stop_right"] for s in S if s["stop_n"] is not None]
            ls = [s for o in L[k] for s in o["records"] if s["gain"] == g]
            lr = [bool(s["right"]) for s in ls if s["stop_n"] is not None]
            rows.append(" & ".join([f"${g}$"] + top + [
                f"{len(stopped) / len(S):.2f}", "--" if np.isinf(med) else f"{med:.0f}",
                f"{sum(right)}/{len(right)}"]
                + [f"{len(lr) / len(ls):.2f}", f"{sum(lr)}/{len(lr)}"]))
    write("stopping.tex", "Stopping: top-1 rate of the three-signature diagnosis for "
          "single faults at four buffer lengths (mean and standard deviation over "
          "seeds), and the first sample count at which the confidence set from the averaged evidence "
          "holds one edge, checked every $10$ samples up to $1{,}000$. Stopped: "
          "fraction of the faults for which this happens, pooled over seeds. Median: "
          "over all faults, a fault that never stops counting as infinite; -- if "
          "the median is infinite. Right edge: stopped faults whose remaining edge is "
          "the faulty one, pooled over seeds. The last two columns repeat the rule on "
          "streams generated from the same seeds, with the learned graph; a faulty edge that this graph misses "
          "counts as wrong when the rule stops.", "tab:stop", "lccccccccc",
          "Gain & $n=50$ & $n=100$ & $n=200$ & $n=400$ & stopped & median $n$ "
          "& right edge & stopped, learned & right, learned", rows)


if __name__ == "__main__":
    failed = []
    for f in (tolerance, wind, lambda: wind(False), cheetah,
              lambda: cheetah(False), adaptation, attribution, chain, repair,
              motor, structure, wind_structure, discovery, wind_graph,
              corruption, unknown, misspec, blind, copies, inputs, inputs_more, loop, tests,
              order, stress, stopping):
        try:
            f()
            print("ok     ", f.__name__)
        except (IndexError, KeyError) as e:
            failed.append(f.__name__)
            print("missing", f.__name__, repr(e))
    if failed:
        sys.exit("tables not updated: " + ", ".join(failed))
