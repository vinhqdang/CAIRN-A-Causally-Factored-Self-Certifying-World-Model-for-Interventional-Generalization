"""Gates that bet on the dependence of the PIT on the inputs of a mechanism.

A gate that sees only the PIT values u_t cannot notice a change that leaves
their law uniform but ties them to an input.  An edge bet multiplies the
location payoff by a bounded score of the effect of one edge,

    g_j(u, x) = (2 u - 1) tanh((C_j(x) - m_j) / s_j),

with C_j the edge effect used by the diagnosis and m_j, s_j its mean and
spread on calibration data.  Given the inputs, g_j has mean zero whenever u is
uniform, so the wealth process, the bands and the age mixture of the ordinary
gate apply unchanged.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from cairn.egate import _LAMBDA_MAX, _LOG_WEALTH_CAP, _ONS_C
from cairn.nominal_band import _EPS_CAP, _WIDTHS, _monotone_losses, crc_select


def pit_payoffs(u):
    """(..., 2): location and dispersion payoff."""
    u = np.asarray(u, float)
    return np.stack([2 * u - 1, 6 * (u - .5) ** 2 - .5], -1)


def edge_payoffs(u, C, mean, spread):
    """(..., J): one payoff per column of the edge effects C (..., J)."""
    u, C = np.asarray(u, float), np.asarray(C, float)
    return (2 * u - 1)[..., None] * np.tanh((C - mean) / np.maximum(spread, 1e-6))


def mixture_log_wealth(G, centre=0.0, eps=0.0, grid=25, single=False):
    """Age-mixture log-wealth of every payoff process.

    G (E, T, K) holds E streams of K bounded payoffs; centre and eps broadcast
    to (K,).  Returns (E, T, K).  Processes and streams are independent copies
    of the recursion of ``AgeMixtureGate``.
    """
    G = np.asarray(G, float)
    E, T, K = G.shape
    c, r = np.broadcast_to(centre, K), np.broadcast_to(eps, K)
    J = 1 if single else (T - 1) // grid + 1
    lw, lam, gs = np.zeros((J, E, K)), np.zeros((J, E, K)), np.ones((J, E, K))
    lpi = np.zeros(1) if single else -np.log(np.arange(1, J + 1.) * np.arange(2, J + 2.))
    out = np.empty((E, T, K))
    for t in range(T):
        n = 1 if single else t // grid + 1
        l = lam[:n]
        g = (G[:, t] - c)[None] - r * np.sign(l)
        f = 1 + l * g
        lw[:n] = np.minimum(lw[:n] + np.log(f), _LOG_WEALTH_CAP)
        d = g / f
        gs[:n] += d * d
        lam[:n] = np.clip(l + _ONS_C * d / gs[:n], -_LAMBDA_MAX, _LAMBDA_MAX)
        if single:
            out[:, t] = lw[0]
        else:
            w = np.exp(lw[:n] + lpi[:n, None, None]).sum(0) + 1 / (n + 1.)
            out[:, t] = np.log(w)
    return out


def gate_log_wealth(L, groups, weights):
    """Combine the processes of each gate.  ``groups`` (K,) gives the gate of
    a process and ``weights`` (K,) its weight; they sum to one in each gate."""
    d = int(np.max(groups)) + 1
    return np.stack([logsumexp(L[..., groups == i], axis=-1, b=weights[groups == i])
                     for i in range(d)], -1)


class PayoffBand:
    """Nominal band for any set of bounded payoffs, one width for all."""

    def __init__(self, groups, weights, floor=0.02, delta=0.05, widths=_WIDTHS,
                 alpha=0.05, grid=25):
        self.groups, self.weights = np.asarray(groups), np.asarray(weights, float)
        self.floor, self.delta, self.alpha, self.grid = floor, delta, alpha, grid
        self.widths = tuple(widths)

    def halfwidth(self, z):
        return np.minimum(np.maximum(z * self.scale, self.floor),
                          _EPS_CAP - np.abs(self.centre))

    def path(self, G, z=None):
        """Gate log-wealth divided by log(1 / delta), (E, T, d)."""
        L = mixture_log_wealth(G, self.centre, self.halfwidth(self.width if z is None else z),
                               self.grid)
        return gate_log_wealth(L, self.groups, self.weights) / np.log(1 / self.delta)

    def fit(self, G_fit, G_cal):
        m = np.asarray(G_fit).mean(1)
        self.centre, self.scale = m.mean(0), m.std(0, ddof=1)
        raw = np.array([(self.path(G_cal, z) >= 1).any((1, 2)) for z in self.widths], float)
        k, self.certified = crc_select(_monotone_losses(raw).sum(1), len(G_cal), self.alpha)
        self.width = float(self.widths[k])
        return self


def gate_weights(groups, is_edge, edge_share=0.5):
    """Weights that give the edge bets of a gate ``edge_share`` in total and the
    PIT bets the rest, each split evenly; a gate without edges keeps PIT bets."""
    groups, is_edge = np.asarray(groups), np.asarray(is_edge, bool)
    w = np.zeros(len(groups))
    for i in np.unique(groups):
        g = groups == i
        a, b = g & ~is_edge, g & is_edge
        s = edge_share if b.any() else 0.0
        w[a] = (1 - s) / a.sum()
        if b.any():
            w[b] = s / b.sum()
    return w
