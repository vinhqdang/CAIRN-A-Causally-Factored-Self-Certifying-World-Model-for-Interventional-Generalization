"""Exact tolerance of a gate that reuses one finite calibration set.

A raw PIT u is replaced by its randomized rank v = (#{cal < u} + R) / (n + 1).
If u has the law H of the calibration PITs, the conditional mean of a payoff
g(v) given the calibration set is

    b_g = (n + 1) * sum_k (U_(k+1) - U_(k)) * (G((k+1)/(n+1)) - G(k/(n+1))),

with G the antiderivative of g and U_(1) <= ... <= U_(n) uniform order
statistics (U_(0) = 0, U_(n+1) = 1).  Its law does not depend on H, so the
quantile of |b_g| can be simulated once for each n.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

# Antiderivatives of g1(u) = 2u - 1 and g2(u) = 6(u - 1/2)^2 - 1/2.
_G = (lambda u: u * u - u,
      lambda u: 2 * (u - 0.5) ** 3 - 0.5 * u + 0.25)


def tune_tolerance(alarm_fraction, grid=(0.1, 0.2, 0.3), delta=0.05):
    """Smallest tolerance whose gates alarm on at most a fraction ``delta``
    of a nominal stretch that is used neither for calibration nor for
    testing; the largest one if none does.  ``alarm_fraction`` maps a
    tolerance to that fraction."""
    for eps in sorted(grid):
        if alarm_fraction(eps) <= delta:
            return eps
    return max(grid)


def payoff_bias(cal_uniform):
    """b_g for both payoffs; cal_uniform (reps, n) -> (reps, 2)."""
    U = np.sort(np.atleast_2d(cal_uniform), axis=1)
    n = U.shape[1]
    one = np.ones((len(U), 1))
    gaps = np.diff(np.concatenate([0 * one, U, one], 1), axis=1)
    e = np.arange(n + 2) / (n + 1)
    return np.stack([gaps @ ((n + 1) * np.diff(G(e))) for G in _G], 1)


@lru_cache(maxsize=None)
def payoff_tolerance(n: int, beta: float = 0.05, reps: int = 20000,
                     seed: int = 0) -> float:
    """Smallest eps with P(max_g |b_g| <= eps) >= 1 - beta (simulated)."""
    rng = np.random.default_rng(seed)
    b, left = [], reps
    while left:
        r = min(left, max(1, 2_000_000 // n))
        b.append(np.abs(payoff_bias(rng.random((r, n)))).max(1))
        left -= r
    # Conservative order statistic, valid for the simulated sample itself.
    k = int(np.ceil((1 - beta) * (reps + 1)))
    return float(np.sort(np.concatenate(b))[k - 1])
