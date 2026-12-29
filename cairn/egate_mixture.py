"""Vectorised age-mixture e-gates over d nodes.

Each node i carries a family of e-gates ("components") indexed by k = 0, 1, ...
Component k is started at the node-local age k * grid (its first bet is
placed on the observation with index k * grid, counted from the last reset of
that node).  A started component is one composite e-gate exactly as in
``cairn/egate.py``: two ONS-adapted betting e-processes (location and
dispersion, with the same tolerance ``eps`` and lambda clip) combined by
averaging their wealths.  Component wealths are therefore e-processes started
at 1 at their own start time.

The mixture over components uses the prior weights pi_k = 1 / ((k+1)(k+2)),
which sum to one.  Components that have not started yet have wealth 1, so the
mixture wealth is

    W_mix(t) = sum_{k < J} pi_k W_k(t) + sum_{k >= J} pi_k,

where J is the number of allocated components.  Components beyond J have not
started for any node, so the tail term is exact and equals 1 / (J + 1).  A
mixture of e-processes is an e-process, so Ville's inequality gives the
anytime-valid bound P(exists t: W_mix(t) >= 1/delta) <= delta under the null.

With ``single=True`` there is only one component (weight 1, started at age 0).
Its wealth is exactly the scalar ``EGate`` wealth.

Composite null with a centre.  A gate may be given a per-node, per-payoff
centre c (shape (d, 2)) and tolerance eps (scalar or shape (d, 2)).  The
payoff is then g - c - eps * sign(lam), so the wealth is a supermartingale
whenever |E[g_k | past] - c_k| <= eps_k.  This is how a nominal band is
used: c is the healthy payoff mean and eps the band half-width.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import logsumexp

from cairn.egate import (
    _LAMBDA_MAX,
    _LOG_WEALTH_CAP,
    _ONS_C,
)


def _bet_payoffs(u: np.ndarray) -> np.ndarray:
    """Location and dispersion betting functions (same formulas as cairn/egate.py)."""
    g1 = 2.0 * u - 1.0
    g2 = 6.0 * (u - 0.5) ** 2 - 0.5
    return np.stack([g1, g2], axis=-1)


class AgeMixtureGate:
    """Per-node age-mixture e-gate.

    Parameters
    ----------
    d : number of nodes (independent gates, vectorised).
    delta : false-alarm level; alarm when the mixture wealth reaches 1/delta.
    eps : tolerance of the composite null (as in ``EProcess``).
    grid : spacing between component start ages.
    max_components : optional cap on the number of started components.  Started
        components are never dropped; no new component starts beyond the cap.
    single : keyword-only.  If True, use one component started at age 0 with
        weight 1 (the scalar e-gate).  Ignores ``max_components`` and ``grid``.
    centre : keyword-only.  Payoff centre, scalar or per-node (d, 2) array.
        Non-zero centres or array tolerances require |centre| + eps < 1
        elementwise.  eps may also be a (d, 2) array.
    """

    def __init__(
        self,
        d: int,
        delta: float = 0.05,
        eps: float = 0.1,
        grid: int = 25,
        max_components: int | None = None,
        *,
        single: bool = False,
        centre=0.0,
    ):
        if int(d) < 1:
            raise ValueError("d must be >= 1")
        if not 0.0 < float(delta) < 1.0:
            raise ValueError("delta must lie in (0, 1)")
        eps_arr = np.asarray(eps, dtype=float)
        cen_arr = np.asarray(centre, dtype=float)
        if np.any(eps_arr < 0.0):
            raise ValueError("eps must be non-negative")
        if np.any(~np.isfinite(cen_arr)):
            raise ValueError("centre must be finite")
        if int(grid) < 1:
            raise ValueError("grid must be >= 1")
        if max_components is not None and int(max_components) < 1:
            raise ValueError("max_components must be >= 1")

        self.d = int(d)
        self.delta = float(delta)
        self.grid = int(grid)
        try:
            self._eps = np.broadcast_to(eps_arr, (self.d, 2)).copy()
            self._cent = np.broadcast_to(cen_arr, (self.d, 2)).copy()
        except ValueError as exc:
            raise ValueError("eps and centre must be scalars or broadcast to (d, 2)") from exc
        self.eps = float(eps_arr) if eps_arr.ndim == 0 else eps_arr.copy()
        self.centre = float(cen_arr) if cen_arr.ndim == 0 else cen_arr.copy()
        if eps_arr.ndim > 0 or cen_arr.ndim > 0 or np.any(cen_arr != 0.0):
            if not np.all(np.abs(self._cent) + self._eps < 1.0):
                raise ValueError("require |centre| + eps < 1 elementwise")
        # Payoff bounds: |g - c| <= 1 + |c| and eps shifts the bound (zero centre
        # gives exactly the bounds -1 - eps, 1 + eps of the scalar gate).
        self._lo = -1.0 - np.abs(self._cent) - self._eps
        self._hi = 1.0 + np.abs(self._cent) + self._eps
        self.single = bool(single)
        if self.single:
            self.max_components = 1
        else:
            self.max_components = None if max_components is None else int(max_components)

        self._log_thresh = math.log(1.0 / self.delta)
        self._n = 0  # global number of updates
        self._age = np.zeros(self.d, dtype=np.int64)  # node-local age since reset
        self._alarmed = np.zeros(self.d, dtype=bool)
        self._alarm_time = np.full(self.d, -1, dtype=np.int64)

        J0 = 1 if self.single else 0
        self._lw = np.zeros((J0, self.d, 2))  # bettor log-wealths
        self._lam = np.zeros((J0, self.d, 2))  # ONS bets
        self._gs = np.ones((J0, self.d, 2))  # ONS second-order accumulators
        self._log_pi = np.zeros(J0)
        self._log_w_mix = np.zeros(self.d)
        self._refresh_output()

    # ------------------------------------------------------------------ state
    @property
    def n_components(self) -> int:
        """Number of allocated components (started for at least one node, or pending)."""
        return self._lw.shape[0]

    @property
    def log_wealth(self) -> np.ndarray:
        return self._log_w_mix.copy()

    @property
    def wealth(self) -> np.ndarray:
        return np.exp(np.minimum(self._log_w_mix, _LOG_WEALTH_CAP))

    @property
    def alarmed(self) -> np.ndarray:
        return self._alarmed.copy()

    @property
    def alarm_time(self) -> np.ndarray:
        return self._alarm_time.copy()

    @property
    def ages(self) -> np.ndarray:
        return self._age.copy()

    # --------------------------------------------------------------- internals
    def _grow(self, J_new: int) -> None:
        J = self.n_components
        if J_new <= J:
            return
        extra = J_new - J
        k = np.arange(J, J_new)
        self._lw = np.concatenate([self._lw, np.zeros((extra, self.d, 2))])
        self._lam = np.concatenate([self._lam, np.zeros((extra, self.d, 2))])
        self._gs = np.concatenate([self._gs, np.ones((extra, self.d, 2))])
        self._log_pi = np.concatenate(
            [self._log_pi, -np.log(k + 1.0) - np.log(k + 2.0)]
        )

    def _refresh_output(self) -> None:
        """Recompute the mixture log-wealth per node from the component states."""
        lw = self._lw
        if self.single:
            # One bettor pair: log of the mean of the two wealths (as EGate.log_wealth).
            mx = lw.max(axis=-1)
            comp = mx + np.log(np.exp(lw - mx[..., None]).sum(axis=-1) / 2.0)
            self._log_w_mix = comp[0].copy()
            return
        mx = lw.max(axis=-1)
        comp = mx + np.log(np.exp(lw - mx[..., None]).sum(axis=-1) / 2.0)  # (J, d)
        J = comp.shape[0]
        terms = comp + self._log_pi[:, None]
        tail = np.full((1, self.d), -math.log(J + 1.0))
        self._log_w_mix = logsumexp(np.vstack([terms, tail]), axis=0)

    # ------------------------------------------------------------------ API
    def update(self, u) -> np.ndarray:
        """Feed one PIT value per node.  Returns a bool array of nodes that
        crossed the alarm threshold at this step for the first time."""
        u = np.asarray(u, dtype=float).reshape(self.d)
        if not np.all(np.isfinite(u)):
            raise ValueError("PIT values must be finite")

        if not self.single:
            need = int(self._age.max()) // self.grid + 1
            if self.max_components is not None:
                need = min(need, self.max_components)
            self._grow(need)

        J = self.n_components
        starts = np.arange(J)[:, None] * self.grid  # (J, 1)
        active = (starts <= self._age[None, :])[..., None]  # (J, d, 1)

        g = _bet_payoffs(u)  # (d, 2)
        lam = self._lam
        sign = np.sign(lam)
        gg = np.clip((g - self._cent)[None] - self._eps[None] * sign, self._lo, self._hi)
        new_lw = np.minimum(self._lw + np.log1p(lam * gg), _LOG_WEALTH_CAP)
        grad = gg / (1.0 + lam * gg)
        new_gs = self._gs + grad * grad
        new_lam = np.clip(lam + _ONS_C * grad / new_gs, -_LAMBDA_MAX, _LAMBDA_MAX)

        self._lw = np.where(active, new_lw, self._lw)
        self._gs = np.where(active, new_gs, self._gs)
        self._lam = np.where(active, new_lam, self._lam)

        self._refresh_output()
        newly = (self._log_w_mix >= self._log_thresh) & ~self._alarmed
        self._alarmed |= newly
        self._alarm_time[newly] = self._n
        self._n += 1
        self._age += 1
        return newly

    def reset(self, i: int) -> None:
        """Restart node i: all its components, its age and its alarm latch."""
        i = int(i)
        if not 0 <= i < self.d:
            raise IndexError("node index out of range")
        self._lw[:, i, :] = 0.0
        self._lam[:, i, :] = 0.0
        self._gs[:, i, :] = 1.0
        self._age[i] = 0
        self._alarmed[i] = False
        self._alarm_time[i] = -1
        self._refresh_output()


def run_gate(U, kind: str = "mixture", **kw) -> dict:
    """Run a gate over a (T, d) array of PIT values.

    kind="mixture" uses the age mixture; kind="single" uses one component.
    Extra keyword arguments go to AgeMixtureGate (delta, eps, grid, max_components,
    centre); eps and centre may be scalars or (d, 2) arrays.
    Returns dict(log_wealth (T, d), alarm_time (d,)).
    """
    if kind not in ("mixture", "single"):
        raise ValueError("kind must be 'mixture' or 'single'")
    U = np.asarray(U, dtype=float)
    if U.ndim == 1:
        U = U[:, None]
    T, d = U.shape
    gate = AgeMixtureGate(d, single=(kind == "single"), **kw)
    log_w = np.empty((T, d))
    for t in range(T):
        gate.update(U[t])
        log_w[t] = gate.log_wealth
    return dict(log_wealth=log_w, alarm_time=gate.alarm_time)


def e_bh(e_values, alpha: float) -> np.ndarray:
    """e-BH procedure (Wang & Ramdas 2022).  Returns sorted indices rejected:
    the top k e-values, for the largest k with e_(k) >= n / (alpha k)."""
    e = np.asarray(e_values, dtype=float).ravel()
    n = e.size
    if n == 0:
        return np.array([], dtype=int)
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    order = np.argsort(-e, kind="stable")
    thresh = n / (alpha * np.arange(1, n + 1))
    ok = np.nonzero(e[order] >= thresh)[0]
    if ok.size == 0:
        return np.array([], dtype=int)
    k = int(ok.max()) + 1
    return np.sort(order[:k])


def tolerance_from_calibration(n: int, beta: float, d: int = 1, eta: float = 0.0) -> float:
    """Tolerance eps = 3 (sqrt(log(2 d / beta) / (2 n)) + 1/(n+1) + eta)."""
    if n < 1:
        raise ValueError("n must be >= 1")
    if not 0.0 < beta < 1.0:
        raise ValueError("beta must lie in (0, 1)")
    return 3.0 * (math.sqrt(math.log(2.0 * d / beta) / (2.0 * n)) + 1.0 / (n + 1.0) + eta)
