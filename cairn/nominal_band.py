"""Nominal payoff band for the age-mixture gates.

A band is fitted on nominal (healthy) recalibrated PIT episodes.  Per node and
payoff (location, dispersion) it stores the centre (mean payoff over nominal
episodes), the scale (standard deviation of the episode means) and a floor.
The gate tolerance is the band half-width

    eps = min(max(z * scale, floor), 0.95 - |centre|),

so that |centre| + eps < 1 always holds.  The width z is chosen by conformal
risk control over an ascending grid: the smallest z whose episode-level alarm
rate on held-out nominal episodes is certified below alpha.
"""

from __future__ import annotations

import numpy as np

from cairn.egate_mixture import AgeMixtureGate

_EPS_CAP = 0.95
_WIDTHS = (2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0)


def payoff_means(U_list) -> np.ndarray:
    """Mean payoffs per nominal episode.

    ``U_list`` is a sequence of (T, d) arrays of recalibrated PITs (or a
    (E, T, d) array).  Returns (E, d, 2) with the location payoff 2u - 1 and
    the dispersion payoff 6(u - 1/2)^2 - 1/2 averaged over time.
    """
    out = []
    for U in U_list:
        U = np.asarray(U, dtype=float)
        if U.ndim == 1:
            U = U[:, None]
        if U.shape[0] < 1:
            raise ValueError("episodes must contain at least one step")
        if not np.all(np.isfinite(U)):
            raise ValueError("PIT values must be finite")
        g1 = 2.0 * U - 1.0
        g2 = 6.0 * (U - 0.5) ** 2 - 0.5
        out.append(np.stack([g1.mean(axis=0), g2.mean(axis=0)], axis=-1))
    if not out:
        raise ValueError("no episodes")
    return np.stack(out)


class NominalBand:
    """Centre, scale and floor of the nominal payoff band, with a chosen width."""

    def __init__(self, centre, scale, floor: float, width: float | None = None,
                 certified: bool = False, alarm_fraction: float = float("nan")):
        centre = np.asarray(centre, dtype=float)
        scale = np.asarray(scale, dtype=float)
        if centre.shape != scale.shape or centre.ndim != 2 or centre.shape[1] != 2:
            raise ValueError("centre and scale must have shape (d, 2)")
        if not (np.all(np.isfinite(centre)) and np.all(np.isfinite(scale))):
            raise ValueError("centre and scale must be finite")
        if np.any(scale < 0.0):
            raise ValueError("scale must be non-negative")
        if not (np.isfinite(floor) and floor >= 0.0):
            raise ValueError("floor must be a non-negative number")
        self.centre = centre.copy()
        self.scale = scale.copy()
        self.floor = float(floor)
        self.width = None if width is None else float(width)
        self.certified = bool(certified)
        self.alarm_fraction = float(alarm_fraction)

    def halfwidth(self, z: float | None = None) -> np.ndarray:
        """Band half-width (d, 2) at width z (default: the fitted width)."""
        z = self.width if z is None else float(z)
        if z is None:
            raise ValueError("no width given")
        upper = _EPS_CAP - np.abs(self.centre)
        if np.any(upper <= 0.0):
            raise ValueError("|centre| too large for a band (must be below 0.95)")
        return np.minimum(np.maximum(z * self.scale, self.floor), upper)

    def gate_kwargs(self) -> dict:
        """Keyword arguments for AgeMixtureGate (centre and tolerance)."""
        return dict(centre=self.centre.copy(), eps=self.halfwidth())


def _monotone_losses(raw: np.ndarray) -> np.ndarray:
    """raw (W, E) 0/1 alarms per width (ascending) and episode.  Returns the
    loss at width k as 1 if an alarm occurs at width k or any larger width."""
    return np.flip(np.maximum.accumulate(np.flip(raw, axis=0), axis=0), axis=0)


def crc_select(loss_sums, m: int, alpha: float) -> tuple[int, bool]:
    """Conformal risk control choice over an ascending width grid.

    ``loss_sums[k]`` is the number of calibration episodes with loss 1 at
    width k (non-increasing in k).  Returns (index, certified): the smallest k
    with (loss_sums[k] + 1) / (m + 1) <= alpha, certified=True; if there is no
    such k, the smallest k whose loss sum is minimal, certified=False.
    """
    S = np.asarray(loss_sums, dtype=float)
    if m < 1:
        raise ValueError("m must be >= 1")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    ok = np.nonzero((S + 1.0) / (m + 1.0) <= alpha)[0]
    if ok.size:
        return int(ok[0]), True
    return int(np.argmin(S)), False


def _episode_alarms(U, delta: float, gate_kw: dict) -> bool:
    """True if any node's gate alarms along the episode U (T, d)."""
    U = np.asarray(U, dtype=float)
    if U.ndim == 1:
        U = U[:, None]
    gate = AgeMixtureGate(U.shape[1], delta=delta, **gate_kw)
    for u in U:
        gate.update(u)
        if gate.alarmed.any():
            return True
    return False


def fit_band(U_fit, U_cal, floor: float, delta: float = 0.05,
             widths=_WIDTHS, alpha: float = 0.05) -> NominalBand:
    """Fit centre and scale on ``U_fit`` and choose the width on ``U_cal``.

    Both arguments are lists of (T, d) recalibrated PIT episodes that were not
    used to train the mechanisms.  The loss of a calibration episode at width z
    is 1 if a gate alarms in it at z or at any larger width of the grid.
    """
    widths = np.asarray(widths, dtype=float)
    if widths.ndim != 1 or widths.size < 1 or np.any(widths <= 0) \
            or np.any(np.diff(widths) <= 0):
        raise ValueError("widths must be positive and strictly ascending")
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must lie in (0, 1)")
    means = payoff_means(U_fit)
    if means.shape[0] < 2:
        raise ValueError("need at least two fitting episodes for the scale")
    centre = means.mean(axis=0)
    scale = means.std(axis=0, ddof=1)
    band = NominalBand(centre, scale, floor)

    m = len(U_cal)
    if m < 1:
        raise ValueError("need at least one calibration episode")
    raw = np.zeros((widths.size, m))
    for k, z in enumerate(widths):
        kw = dict(centre=band.centre, eps=band.halfwidth(z))
        for j, U in enumerate(U_cal):
            raw[k, j] = float(_episode_alarms(U, delta, kw))
    loss = _monotone_losses(raw)
    sums = loss.sum(axis=1)
    k, certified = crc_select(sums, m, alpha)
    band.width = float(widths[k])
    band.certified = certified
    band.alarm_fraction = float(sums[k] / m)
    return band
