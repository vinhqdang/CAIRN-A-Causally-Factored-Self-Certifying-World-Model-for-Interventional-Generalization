"""Summary figure of the main results, from the stored result files only.

    python experiments/make_figure_summary.py [--out paper/figures/fig_summary.png]
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, SECOND, BASE, GRID, GREY = "#191919", "#666666", "#c2c2c2", "#e7e7e7", "#8a8a8a"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 8,
    "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 6.5, "axes.edgecolor": BASE, "axes.labelcolor": INK,
    "xtick.color": SECOND, "ytick.color": SECOND, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
})


def load(pattern, n):
    files = sorted(glob.glob(os.path.join(RES, pattern)))
    assert len(files) == n, (pattern, len(files))
    out = []
    for name in files:
        with open(name) as f:
            out.append(json.load(f))
    return out


def style(ax, title):
    ax.set_title(title, loc="left")
    ax.grid(axis="y", color=GRID, lw=.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=2)


def below(ax, ncol):
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.46, -.27), ncol=ncol,
              columnspacing=1.0, handlelength=1.8)


def delays(ax):
    with open(os.path.join(RES, "theory_checks.json")) as f:
        R = [r for r in json.load(f)["blind"] if r["mode"] == "shift"]
    for key, col, mark, p, lab in (("pit", GREY, "s", 4, "PIT only"),
                                   ("edge", BLUE, "o", 2, "PIT and one edge bet")):
        P = [(r["kappa"], r[key]) for r in R if r[key] is not None]
        k, d = np.array(P).T
        ax.plot(k, d, color=col, marker=mark, ms=4, lw=1.6, label=lab)
        ax.plot(k, d[0] * (k[0] / k) ** p, color=col, lw=.9, ls=":")
        ax.annotate(rf"$\kappa^{{-{p}}}$", (k[-1], d[0] * (k[0] / k[-1]) ** p),
                    textcoords="offset points", xytext=(-5, 4), color=SECOND)
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlim(.92, .16)
    ax.set_xticks([.8, .6, .4, .3, .2], ["0.8", "0.6", "0.4", "0.3", "0.2"])
    ax.minorticks_off()
    ax.set_xlabel(r"size of the change $\kappa$"), ax.set_ylabel("median delay (steps)")
    below(ax, 1)
    style(ax, "(a) Delay")


def orders(ax):
    ks = (2, 3, 4)
    old = {k: load(f"order_k{k}_seed2[0-9].json", 10) for k in ks}
    new = {k: load(f"quartic_k{k}_seed2[0-9].json", 10) for k in ks}

    def rate(files, v):
        return np.mean([x[0] >= o["pre"] for o in files
                        for s, x in zip(o["streams"], o["alarms"][v]) if s["keep"] == .6
                        and s["node"] is not None])
    V = [("quartic", "degree 4", YELLOW, "D", new), ("cubic", "degree 3", AQUA, "^", old),
         ("quadratic", "degree 2", ORANGE, "v", old), ("pit", "PIT only", GREY, "s", old),
         ("cut", "learned signatures", BLUE, "o", old)]
    for j, (v, lab, col, mark, R) in enumerate(V):
        ax.plot(np.array(ks) + .05 * (j - 2), [rate(R[k], v) for k in ks], color=col,
                marker=mark, ms=4, lw=1.6, label=lab)
    ax.set_xticks(ks), ax.set_xlim(1.7, 4.3), ax.set_ylim(-.04, 1.06)
    ax.set_xlabel("inputs in the product $k$"), ax.set_ylabel("rate of detection")
    below(ax, 2)
    style(ax, "(b) Order of the interaction")


def losses(ax):
    R = [o for s in ("monotone", "even", "interaction", "motor-known", "motor-learned")
         for o in load(f"loop_{s}_seed2[0-9].json", 10)]
    t = np.array([0, 2, 5, 8, 12])  # in 1,000 steps: faults at 2 and 5, recovery at 8
    for v, lab, col, mark in (("none", "no action", GREY, "s"),
                              ("periodic refit", "periodic refit", ORANGE, "v"),
                              ("recursive", "recursive LS", AQUA, "^"),
                              ("cairn", "CAIRN", BLUE, "o")):
        E = np.mean([np.array(s["variants"][v]["excess"]).sum(1)
                     for o in R for s in o["streams"]], 0)
        ax.plot(t, np.r_[0, np.cumsum(E)], color=col, marker=mark, ms=4, lw=1.6, label=lab)
    ax.set_xticks(t)
    ax.set_xlabel("step (thousands)")
    ax.set_ylabel("cumulative excess loss"), ax.set_ylim(0, None)
    below(ax, 2)
    style(ax, "(c) Repeated faults")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "paper", "figures", "fig_summary.png"))
    a = ap.parse_args()
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.75))
    delays(ax[0]), orders(ax[1]), losses(ax[2])
    fig.tight_layout(w_pad=1.2)
    fig.savefig(a.out, dpi=300, bbox_inches="tight", pad_inches=.03)
