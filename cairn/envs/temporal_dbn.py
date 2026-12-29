"""Ground-truth temporal dynamic Bayesian network with lagged and contemporaneous edges.

Generalises ``cairn.envs.synthetic_dbn.SyntheticDBN`` to a DBN of order L with

    z_{t+1}^i = rho_i z_t^i + tanh(gain_i * (sum_{l=0..L} z_{t+1-l} @ W_l + a_t @ C + b)_i)
                + sigma * noise_gain_i * xi_{t,i},

where W_0 is a strictly acyclic contemporaneous adjacency (edges among the
state at time t+1, ordered by a random topological permutation), W_1 has
self-dependence carried by rho plus ``n_lag1`` random other parents per node,
and W_l (l >= 2) has ``n_lag2`` random parents for a random half of the nodes.
Actions enter only at lag 1 (M_true[0]).  Ground truth is exposed as
``A_true`` (L+1, d, d) with A[l, j, i] = 1 meaning z^j_{t+1-l} -> z^i_{t+1},
including the self edge at lag 1, and ``M_true`` (L, m, d).

Episodes are dicts ``{"z": (T+1, d), "a": (T, m), "do_mask": (T, d),
"regime": int}`` with ``do_mask[t, i] = 1`` meaning ``z[t+1, i]`` was set by
an intervention.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np


class TemporalDBN:
    """Order-L nonlinear DBN with a known ground-truth graph."""

    def __init__(self, d: int = 8, m: int = 3, L: int = 2, n_lag1: int = 1,
                 n_lag2: int = 1, n_contemp: int = 4, sigma: float = 0.2,
                 noise: str = "gaussian", seed: int = 0):
        if noise not in ("gaussian", "laplace"):
            raise ValueError("noise must be 'gaussian' or 'laplace'")
        if L < 1:
            raise ValueError("L must be >= 1")
        if n_contemp > d * (d - 1) // 2:
            raise ValueError("n_contemp exceeds the number of node pairs")
        self.d, self.m, self.L = d, m, L
        self.sigma = float(sigma)
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        rng = self.rng

        # Random topological order; contemporaneous edges only go forward in it.
        self.topo = rng.permutation(d)
        pos = np.empty(d, dtype=int)
        pos[self.topo] = np.arange(d)
        A = np.zeros((L + 1, d, d), dtype=int)

        pairs = [(j, i) for j in range(d) for i in range(d) if pos[j] < pos[i]]
        for c in rng.choice(len(pairs), size=n_contemp, replace=False):
            j, i = pairs[c]
            A[0, j, i] = 1

        for i in range(d):
            A[1, i, i] = 1  # self edge at lag 1 (carried by rho)
            others = [j for j in range(d) if j != i]
            for j in rng.choice(others, size=n_lag1, replace=False):
                A[1, j, i] = 1

        for l in range(2, L + 1):
            for i in rng.choice(d, size=d // 2, replace=False):
                others = [j for j in range(d) if j != i]
                A[l, int(rng.choice(others)), i] = 1

        def weights():
            return (rng.uniform(0.4, 1.2, size=(d, d))
                    * rng.choice([-1.0, 1.0], size=(d, d)))

        W = np.zeros((L + 1, d, d))
        for l in range(L + 1):
            W[l] = weights() * A[l]
        W[1] *= 1 - np.eye(d)  # the lag-1 self edge is rho, not W_1
        self.A_true = A
        self.W = W

        M = np.zeros((L, m, d), dtype=int)
        for k in range(m):
            for i in rng.choice(d, size=rng.integers(1, 3), replace=False):
                M[0, k, i] = 1
        self.M_true = M
        C = (rng.uniform(0.4, 1.2, size=(m, d))
             * rng.choice([-1.0, 1.0], size=(m, d))) * M[0]
        self.C = C

        self.rho = rng.uniform(0.55, 0.75, size=d)
        self.b = rng.normal(0.0, 0.2, size=d)

    # ------------------------------------------------------------------ #

    @property
    def unit_noise_scale(self) -> float:
        return self.sigma

    def _draw_noise(self, rng: np.random.Generator) -> np.ndarray:
        if self.noise == "gaussian":
            return rng.standard_normal(self.d)
        # Laplace with scale 1/sqrt(2) has unit variance.
        return rng.laplace(0.0, 1.0 / np.sqrt(2.0), size=self.d)

    def rollout(self, T: int, shift: dict | None = None, p_do: float = 0.0,
                do_nodes: Iterable[int] | None = None,
                rng: np.random.Generator | None = None,
                action_scale: float = 1.0) -> dict:
        """Simulate one episode of length T.

        shift: None or dict with keys ``nodes`` (iterable), ``gain``,
        ``noise_gain`` and optional ``start`` (first transition index t at
        which the shift applies; default 0) and ``regime``.
        p_do: probability per step of a single-node do-intervention, drawn
        uniformly from ``do_nodes`` (default all nodes), value U(-1.5, 1.5).
        """
        rng = rng or self.rng
        d, m, L = self.d, self.m, self.L
        gain = np.ones(d)
        noise_gain = np.ones(d)
        start, regime = 0, 0
        if shift is not None:
            nodes = np.asarray(list(shift.get("nodes", ())), dtype=int)
            if nodes.size:
                gain[nodes] = float(shift.get("gain", 1.0))
                noise_gain[nodes] = float(shift.get("noise_gain", 1.0))
            start = int(shift.get("start", 0))
            regime = int(shift.get("regime", 0))
        do_list = None if do_nodes is None else np.asarray(list(do_nodes))

        z = np.zeros((T + 1, d))
        z[0] = rng.normal(0.0, 0.5, size=d)
        a = np.zeros((T, m))
        do_mask = np.zeros((T, d))
        a_cur = rng.normal(0.0, action_scale, size=m)
        W0 = self.W[0]

        for t in range(T):
            a_cur = 0.8 * a_cur + 0.2 * rng.normal(0.0, action_scale, size=m)
            a[t] = a_cur
            do_node, do_val = None, 0.0
            if p_do > 0 and rng.random() < p_do:
                do_node = int(rng.integers(d) if do_list is None
                              else rng.choice(do_list))
                do_val = float(rng.uniform(-1.5, 1.5))
                do_mask[t, do_node] = 1.0

            g = gain if t >= start else np.ones(d)
            ng = noise_gain if t >= start else np.ones(d)
            base = a_cur @ self.C + self.b
            for l in range(1, L + 1):
                if t + 1 - l >= 0:
                    base = base + z[t + 1 - l] @ self.W[l]
            xi = self._draw_noise(rng)

            z_new = np.zeros(d)
            for i in self.topo:  # nodes simulated in topological order
                pre = base[i] + z_new @ W0[:, i]
                zi = (self.rho[i] * z[t, i] + np.tanh(g[i] * pre)
                      + self.sigma * ng[i] * xi[i])
                if do_node is not None and i == do_node:
                    zi = do_val
                z_new[i] = zi
            z[t + 1] = z_new

        return {"z": z, "a": a, "do_mask": do_mask, "regime": regime}

    def dataset(self, n_episodes: int, T: int,
                regimes: list[dict | None] | None = None,
                p_do: float = 0.0, seed: int = 0,
                do_nodes: Iterable[int] | None = None) -> list[dict]:
        """Generate ``n_episodes`` episodes, assigned round-robin to ``regimes``
        (a list of shift dicts or None; default: nominal only)."""
        if regimes is None:
            regimes = [None]
        rng = np.random.default_rng(seed)
        out = []
        for k in range(n_episodes):
            r = k % len(regimes)
            ep = self.rollout(T, shift=regimes[r], p_do=p_do,
                              do_nodes=do_nodes, rng=rng)
            ep["regime"] = r
            out.append(ep)
        return out
