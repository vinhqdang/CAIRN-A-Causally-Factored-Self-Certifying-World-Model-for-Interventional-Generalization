"""Generate the LaTeX tables of the manuscript from the result JSONs.

Never hand-edit paper/tables/*.tex — rerun this script instead:

    python experiments/make_paper_tables.py
"""

from __future__ import annotations

import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "paper", "tables")

LABELS = {
    "cairn": r"CAIRN (learned graph)",
    "cairn_noinv": r"CAIRN w/o $\mathcal{L}^{\mathrm{inv}}$",
    "cairn_oracle": r"CAIRN (oracle graph)",
    "monolithic": r"Monolithic WM",
    "ensemble": r"Probabilistic ensemble",
}
DET_LABELS = {
    "egate": r"CAIRN e-gates",
    "egate_oracle_graph": r"e-gates, oracle graph",
    "cusum": r"CUSUM",
    "ensemble": r"Ensemble disagreement",
}


def load(name):
    with open(os.path.join(RESULTS, name)) as f:
        return json.load(f)


def write(name, content):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as f:
        f.write(content)
    print(f"[saved] paper/tables/{name}")


def seeds(rq):
    """One result per benchmark seed."""
    return [load(f"{rq}{s}.json") for s in ("", "_seed1", "_seed2")]


def ms(v):
    return f"${np.mean(v):.2f}\\pm{np.std(v, ddof=1):.2f}$"


def rq1_table():
    rs = seeds("rq1")
    rows = []
    for group, glabel in [("heldout", "held-out"), ("trained", "trained")]:
        for name in ["cairn", "cairn_noinv", "cairn_oracle", "monolithic",
                     "ensemble"]:
            r = [x["models"][name][group] for x in rs]
            leak = [x["nondesc_rmse"]["3"] - x["nondesc_rmse_no_intervention"]
                    ["3"] for x in r]
            rows.append(" & ".join(
                [glabel, LABELS[name]]
                + [ms([x["rmse_by_horizon"][h] for x in r])
                   for h in (0, 2, 4)]
                + [ms([x["desc_rmse"]["3"] for x in r]), ms(leak)]) + r" \\")
        rows.append(r"\midrule")
    write("rq1.tex", r"""\begin{table}[tbp]
\caption{Interventional generalization (RQ1), mean $\pm$ standard deviation
over three benchmark seeds. Rollout RMSE of the model-mean trajectory against
the true conditional mean under off-support do-interventions
($\mathrm{do}(z^i{=}\pm 4)$), for do-targets never intervened during training
(held-out) and for trained do-targets. At horizon $3$ the error is also given
for descendants of the intervened variable. The last column is the increase of
the error on non-descendants caused by the intervention, which is zero for a
correct structure.}\label{tab:rq1}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llccccc}
\toprule
Targets & Model & $h{=}1$ & $h{=}3$ & $h{=}5$ & descendants & leakage\\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")


def rq2_tables():
    import glob as _glob
    seeds = sorted(_glob.glob(os.path.join(RESULTS, "rq2*.json")))
    rs = [json.load(open(f)) for f in seeds]
    r = rs[0]
    n_seeds = len(rs)

    def agg(path):
        vals = []
        for rr in rs:
            v = rr
            for k in path:
                v = v[k]
            vals.append(v)
        m, sd = float(np.mean(vals)), float(np.std(vals, ddof=1))
        return f"{m:.3f} $\\pm$ {sd:.3f}" if n_seeds > 1 else f"{m:.3f}"

    null_rows = []
    order = ["egate", "egate_oracle_graph", "cusum", "ensemble"]
    for det in order:
        null_rows.append(
            f"{DET_LABELS[det]} & "
            f"{agg(['null', det, 'alarm_fraction'])} & "
            f"{agg(['detectors', det, 'median_delay'])} & "
            f"{agg(['detectors', det, 'localization_f1'])} \\\\")
    glob = agg(["null", "global_egate", "alarm_fraction"])
    gdelay = agg(["global_egate_median_delay"])
    if gdelay.startswith("900.000"):  # the length of the window
        gdelay = "missed"
    null_rows.append(
        rf"Global e-gate (monolithic) & {glob}$^{{\ast}}$ & "
        rf"{gdelay} & undefined \\")
    write("rq2.tex", r"""\begin{table}[tbp]
\caption{Detection and localization (RQ2): mean $\pm$ standard deviation
over """ + str(n_seeds) + r""" independent benchmark seeds, each aggregating
ten unannounced mechanism-shift scenarios and three $6{,}000$-step
stationary null streams at level $\delta=0.05$. The gates use the fixed tolerance $\varepsilon=0.3$; CUSUM and ensemble
thresholds are set on $20$ separate null streams, so that $5\%$ of these streams
cross them per variable. The exact-null
verification (gates fed probability integral transforms from the true
environment conditional) produced an alarm fraction of
$""" + f"{r['oracle_null_alarm_fraction']:.4f}" + r"""$, consistent with
Proposition~\ref{prop:validity}. $^{\ast}$per stream rather than per gate.}
\label{tab:rq2}
\footnotesize\setlength{\tabcolsep}{3.5pt}%
\begin{tabular}{lccc}
\toprule
Detector & Null alarm fraction & Median delay & Localization $F_1$\\
\midrule
""" + "\n".join(null_rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


def rq3_table():
    rs = seeds("rq3")
    cps = rs[0]["checkpoints"]
    rows = []
    labels = {"cairn_local": "CAIRN localized refit",
              "cairn_full_ft": "CAIRN full fine-tune",
              "monolithic_ft": "Monolithic fine-tune"}
    for j, sc in enumerate(rs[0]["scenarios"]):
        s_lab = ",".join(str(x) for x in sc["S"])
        for m, lab in labels.items():
            for key, q in (("shifted", "rmse_curve"),
                           ("all", "rmse_curve_all_nodes")):
                C = np.array([x["scenarios"][j]["methods"][m][q] for x in rs])
                cells = [f"{np.median(v):.2f} [{v.min():.2f}, {v.max():.2f}]"
                         for v in C.T]
                rows.append(" & ".join(
                    [rf"$\{{{s_lab}\}}$" if key == "shifted" else "",
                     lab if key == "shifted" else "", key] + cells) + r" \\")
        rows.append(r"\midrule")
    head = " & ".join(f"$n{{=}}{c}$" for c in [0] + cps)
    write("rq3.tex", r"""\begin{table}[tbp]
\caption{Localized adaptation versus fine-tuning (RQ3): one-step median RMSE
after an unannounced shift of the mechanism set $S$, against the number of
post-shift samples $n$, on the shifted variables and on all variables. Median
and range over three benchmark seeds.}\label{tab:rq3}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lllcccccc}
\toprule
$S$ & Method & Nodes & """ + head + r"""\\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")


def rq4_table():
    rs = seeds("rq4")
    hs = rs[0]["horizons"]
    rows = []

    def row(lab, scope, a, k, q):
        rows.append(" & ".join([lab, scope] + [
            ms([x[a][k][q][str(h)] for x in rs]) for h in hs]) + r" \\")

    for k in ("cairn", "ensemble"):
        row("in-distribution, " + LABELS[k], "all", "nominal", k, "cov90")
    rows.append(r"\midrule")
    for k, lab in (("pre_adapt_no_inflation", "shift, stale intervals"),
                   ("pre_adapt_inflated", "shift, evidence-inflated"),
                   ("post_adapt", "shift, after adaptation")):
        row(lab, "shifted", "shift", k, "cov90_shifted_node")
    for k, lab in (("pre_adapt_no_inflation", "shift, stale intervals"),
                   ("pre_adapt_inflated", "shift, evidence-inflated"),
                   ("post_adapt", "shift, after adaptation"),
                   ("ensemble", "shift, ensemble")):
        row(lab, "all", "shift", k, "cov90")
    write("rq4.tex", r"""\begin{table}[tbp]
\caption{Calibration (RQ4): empirical coverage of nominal $90\%$ rollout
intervals by horizon, on the shifted variable and on all variables, mean
$\pm$ standard deviation over three benchmark seeds.}\label{tab:rq4}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llcccc}
\toprule
Condition & Variables & """ + " & ".join(f"$h{{=}}{h}$" for h in hs) + r"""\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")


def rq6_table():
    rs = seeds("rq6")
    rows = [" & ".join([str(n)] + [ms([x["scores"][j][q] for x in rs])
                                   for q in ("shd_A", "f1_A", "shd_M", "f1_M")])
            + r" \\" for j, n in enumerate(rs[0]["regime_counts"])]
    write("rq6.tex", r"""\begin{table}[tbp]
\caption{Structure recovery versus regime diversity (RQ6): structural Hamming
distance and edge $F_1$ of the learned adjacency $A$ and action-target mask
$M$, mean $\pm$ standard deviation over three benchmark
seeds.}\label{tab:rq6}
\centering
\begin{tabular}{ccccc}
\toprule
Regimes & SHD$(A)$ & $F_1(A)$ & SHD$(M)$ & $F_1(M)$\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


if __name__ == "__main__":
    rq1_table()
    rq2_tables()
    rq3_table()
    rq4_table()
    rq6_table()
