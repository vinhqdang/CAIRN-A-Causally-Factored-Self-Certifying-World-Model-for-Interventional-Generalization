"""Simulations that check the statements about evidence growth, blind spots,
misspecified shapes and the number of gate copies.

    python experiments/theory_checks.py
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cairn.edge_gate as edge_gate
from cairn.diagnosis import EdgeDiagnosis, average_shapes
from cairn.edge_gate import edge_payoffs, gate_log_wealth, mixture_log_wealth, pit_payoffs

LOG20 = np.log(20)


def rate(rng, n=4000, reps=40):
    """Slope of log E_true / E_other between n/2 and n against the formula."""
    out = []
    for kappa in (.25, .5, 1.):
        for V in (.5, 2.):
            for rho in (0., .6, .9):
                for s in (.7, 1.):
                    d = []
                    for _ in range(reps):
                        a, b = rng.normal(size=(2, n))
                        C = np.sqrt(V) * np.c_[a, rho * a + np.sqrt(1 - rho ** 2) * b]
                        u = norm.cdf(-kappa * C[:, 0] + s * rng.normal(size=n))
                        dg, e = EdgeDiagnosis(2), []
                        for lo, hi in ((0, n // 2), (n // 2, n)):
                            dg.update(u[lo:hi], C[lo:hi])
                            le = dg.log_evidence
                            e.append(le[0] - le[1])
                        d.append((e[1] - e[0]) / (n / 2))
                    th = .5 * np.log(1 + kappa ** 2 * V * (1 - rho ** 2) / s ** 2)
                    out.append(dict(kappa=kappa, V=V, rho=rho, s=s, measured=float(np.mean(d)),
                                    se=float(np.std(d, ddof=1) / np.sqrt(reps)), theory=float(th)))
    return out


def blind(rng, E=100):
    """Median delay of a gate on the PIT and of one that adds an edge bet."""
    out = []
    for mode in ("shift", "uniform"):
        for kappa in (.8, .6, .4, .3, .2):
            T = int(min(20000, 400 / kappa ** 3)) if mode == "shift" else 5000
            C = rng.normal(size=(E, T))
            s = 1. if mode == "shift" else np.sqrt(1 - kappa ** 2)
            u = norm.cdf(-kappa * C + s * rng.normal(size=(E, T)))
            G = np.concatenate([pit_payoffs(u), edge_payoffs(u, C[..., None], 0., 1.)], -1)
            L = mixture_log_wealth(G, single=True)
            P = gate_log_wealth(L[..., :2], np.zeros(2, int), np.ones(2) / 2)[..., 0]
            Q = gate_log_wealth(L, np.zeros(3, int), np.array([.25, .25, .5]))[..., 0]
            r = dict(mode=mode, kappa=kappa, T=T)
            for k, W in (("pit", P), ("edge", Q)):
                hit = W >= LOG20
                d = np.where(hit.any(1), hit.argmax(1) + 1., np.inf)
                r[k] = float(np.median(d)) if np.isfinite(np.median(d)) else None
                r[k + "_detected"] = float(np.isfinite(d).mean())
            if mode == "shift":
                z = np.linspace(-9, 9, 20001)
                f, g = norm.pdf(z, 0, np.sqrt(1 + kappa ** 2)), norm.pdf(z)
                kl = float(np.sum(f * np.log(np.maximum(f, 1e-300) / g)) * (z[1] - z[0]))
                r["pit_bound"] = LOG20 / kl
            out.append(r)
    return out


def shapes(rng, reps=300, J=4, gains=(.3, .6, .9)):
    """A gain a on one input inside m(x) = sum_j f(x_j): the change is no
    multiple of the cut effect.  ``clip`` truncates the scores at +-3.7."""
    out = []
    F = {"x + x^2": (lambda x: x + x ** 2, lambda x: 1 + 2 * x),
         "sin 2x": (lambda x: np.sin(2 * x), lambda x: 2 * np.cos(2 * x)),
         "tanh 2x": (lambda x: np.tanh(2 * x), lambda x: 2 / np.cosh(2 * x) ** 2)}
    for name, (f, df) in F.items():
        for a in gains:
            for clip in (False, True):
                hit = {k: [] for k in ("cut", "grad", "linear", "all")}
                cov, size = [], []
                for _ in range(reps):
                    z = rng.normal(size=(100, J))
                    x = .7 * z + .7 * rng.normal(size=(100, 1))
                    xi = f(a * x[:, 0]) - f(x[:, 0]) + rng.normal(size=100)
                    if clip:
                        xi = np.clip(xi, norm.ppf(1e-4), -norm.ppf(1e-4))
                    u = norm.cdf(xi)
                    ds = {"cut": f(x) - f(0.), "grad": x * df(x), "linear": x}
                    ds = {k: EdgeDiagnosis(J).update(u, v) for k, v in ds.items()}
                    for k, d in ds.items():
                        hit[k].append(d.best == 0)
                    le, cs = average_shapes(list(ds.values()))
                    hit["all"].append(int(np.argmax(le)) == 0)
                    cov.append(0 in cs)
                    size.append(len(cs))
                x = rng.normal(size=100_000)
                D = f(x) - f(a * x)
                out.append(dict(f=name, gain=a, clip=clip, covered=float(np.mean(cov)),
                                size=float(np.mean(size)),
                                corr_cut=float(np.corrcoef(D, f(x))[0, 1]),
                                corr_grad=float(np.corrcoef(D, x * df(x))[0, 1]),
                                **{k: float(np.mean(v)) for k, v in hit.items()}))
    return out


def wrong_edge(rng, reps=200, sizes=(50, 200)):
    """A fault on input 1 with the form of the effect of a correlated input 2:
    how often the set still contains input 1."""
    out = []
    for n in sizes:
        cov, first = [], []
        for _ in range(reps):
            x1 = rng.normal(size=n)
            x2 = .99 * x1 + np.sqrt(1 - .99 ** 2) * rng.normal(size=n)
            u = norm.cdf(-(x1 ** 2 - 1) + rng.normal(size=n))
            C = np.c_[x1, x2 ** 2 - 1]
            dg = EdgeDiagnosis(2).update(u, C)
            cov.append(0 in average_shapes([dg])[1])
            first.append(dg.best == 0)
        out.append(dict(n=n, covered=float(np.mean(cov)), top1=float(np.mean(first))))
    return out


def copies(rng, delta=25):
    """Time per step, live copies and delay with all copies or with sparse ones."""
    out = []
    for T in (2000, 8000, 32000):
        U = rng.random((20, T))
        U[:, T // 2:] = norm.cdf(norm.ppf(U[:, T // 2:]) + .5)
        G = pit_payoffs(U)
        for life in (None, 4, 1):
            tick = time.perf_counter()
            L = mixture_log_wealth(G, eps=.05, grid=delta, life=life)
            sec = time.perf_counter() - tick
            W = gate_log_wealth(L, np.zeros(2, int), np.ones(2) / 2)[..., 0]
            hit = W[:, T // 2:] >= LOG20
            n = T // delta
            j = np.arange(1, n + 1)
            live = n if life is None else int(np.sum(j + life * (j & -j) > n))
            out.append(dict(T=T, life=life, us_per_step=1e6 * sec / T, live=live,
                            false=float((W[:, :T // 2].max(1) >= LOG20).mean()),
                            delay=float(np.median(np.where(hit.any(1), hit.argmax(1), T)))))
    return out


def ons(rng, E=200, T=6000, pre=2000):
    """Median delay of the mixture gate with the step constant of the gates and
    with the one of the regret bound, for a mean shift of the normal scores."""
    out, own = [], edge_gate._ONS_C
    for eps in (.04, .3):
        for shift in (.2, .5, 1.):
            z = rng.normal(size=(E, T))
            z[:, pre:] += shift
            r = dict(eps=eps, shift=shift)
            for name, c in (("gate", own), ("regret", 16 * (1 + eps) / (1 - eps))):
                edge_gate._ONS_C = c
                W = gate_log_wealth(mixture_log_wealth(pit_payoffs(norm.cdf(z)), eps=eps),
                                    np.zeros(2, int), np.ones(2) / 2)[..., 0]
                hit = W[:, pre:] >= LOG20
                r[name] = float(np.median(np.where(hit.any(1), hit.argmax(1) + 1., np.inf)))
                r[name + "_early"] = float((W[:, :pre].max(1) >= LOG20).mean())
            edge_gate._ONS_C = own
            out.append({k: None if v == np.inf else v for k, v in r.items()})
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(82)
    o = {"rate": rate(rng), "blind": blind(rng), "shapes": shapes(rng), "copies": copies(rng)}
    o["ons"] = ons(np.random.default_rng(84))
    o["wrong_edge"] = wrong_edge(np.random.default_rng(85))
    p = os.path.join(os.path.dirname(__file__), "..", "results", "theory_checks.json")
    with open(p, "w") as f:
        json.dump(o, f, indent=1)
    r = o["rate"]
    print("rate: max |measured - theory| / theory",
          max(abs(x["measured"] / x["theory"] - 1) for x in r),
          "corr", np.corrcoef([x["measured"] for x in r], [x["theory"] for x in r])[0, 1])
    for k in ("blind", "shapes", "copies", "ons", "wrong_edge"):
        for x in o[k]:
            print(k, {a: round(b, 3) if isinstance(b, float) else b for a, b in x.items()})
