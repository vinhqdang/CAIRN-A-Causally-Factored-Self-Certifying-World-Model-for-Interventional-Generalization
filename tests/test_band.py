import math
import time

import numpy as np
import pytest
import torch

from cairn.egate_mixture import AgeMixtureGate, run_gate
from cairn.nominal_band import (NominalBand, crc_select, fit_band,
                                payoff_means, _monotone_losses)

torch.set_num_threads(1)

# Beta(2, 3): E[u] = 2/5, E[(u - 1/2)^2] = 6/(25 * 6) + 0.01 = 0.05.
BETA_A, BETA_B = 2.0, 3.0
BETA_PAYOFF_MEAN = np.array([2 * 0.4 - 1.0, 6 * 0.05 - 0.5])  # (-0.2, -0.2)


def _gate_alarm_rate(U, centre, eps, delta=0.05):
    """Fraction of independent streams (columns of U) whose gate alarms."""
    T, R = U.shape
    gate = AgeMixtureGate(R, delta=delta, eps=eps, centre=centre)
    for t in range(T):
        gate.update(U[t])
    return float(np.mean(gate.alarmed))


def test_scalar_tolerance_equals_array_tolerance():
    rng = np.random.default_rng(0)
    U = rng.beta(2.0, 1.5, size=(400, 3))
    scalar = run_gate(U, "mixture", delta=0.05, eps=0.1, grid=25)
    arr = run_gate(U, "mixture", delta=0.05, eps=np.full((3, 2), 0.1),
                   centre=np.zeros((3, 2)), grid=25)
    assert np.array_equal(scalar["log_wealth"], arr["log_wealth"])
    assert np.array_equal(scalar["alarm_time"], arr["alarm_time"])


def test_centre_and_tolerance_validity():
    gate = AgeMixtureGate(2, eps=0.2, centre=0.7)  # |c| + eps = 0.9 < 1 is fine
    assert np.allclose(gate._cent, 0.7)
    with pytest.raises(ValueError):
        AgeMixtureGate(2, eps=0.2, centre=0.8)  # 0.8 + 0.2 = 1
    with pytest.raises(ValueError):
        AgeMixtureGate(2, eps=np.array([[0.1, 1.0], [0.1, 0.1]]), centre=0.0)
    with pytest.raises(ValueError):
        AgeMixtureGate(2, eps=np.full((2, 2), 0.1), centre=np.full((3, 2), 0.0))
    with pytest.raises(ValueError):
        AgeMixtureGate(2, eps=-0.1, centre=0.0)


def test_null_inside_band_alarm_rate():
    """Streams whose payoff means sit on the band boundary |E g - c| = eps are
    the worst nulls of the composite hypothesis: the alarm rate stays at delta
    up to sampling slack."""
    delta, eps, T, R = 0.05, 0.05, 500, 300
    rng = np.random.default_rng(1)
    U = rng.beta(BETA_A, BETA_B, size=(T, R))
    # E g - c = +eps or -eps for each stream and payoff.
    sign = rng.choice([-1.0, 1.0], size=(R, 2))
    centre = BETA_PAYOFF_MEAN[None, :] - eps * sign
    rate = _gate_alarm_rate(U, centre, eps, delta)
    se = math.sqrt(delta * (1 - delta) / R)
    print(f"null inside band: alarm rate {rate:.3f} (bound {delta + 3 * se:.3f})")
    assert rate <= delta + 3 * se


def test_power_with_biased_healthy_payoff():
    """A healthy stream whose payoff means lie outside the band is detected."""
    delta, eps, T, R = 0.05, 0.1, 1000, 50
    rng = np.random.default_rng(2)
    U = rng.beta(BETA_A + 1.0, BETA_B - 1.0, size=(T, R))  # mean 0.6, E g1 = 0.2
    gate = AgeMixtureGate(R, delta=delta, eps=eps, centre=0.0)
    first = np.full(R, -1)
    for t in range(T):
        gate.update(U[t])
        newly = gate.alarmed & (first < 0)
        first[newly] = t + 1
    detected = first > 0
    print(f"biased healthy payoff: detected {detected.sum()}/{R}, "
          f"median delay {np.median(first[detected]) if detected.any() else -1}")
    assert detected.mean() >= 0.95
    assert np.median(first[detected]) < 300


def test_payoff_means_values():
    U_const = np.full((10, 2), 0.5)
    m = payoff_means([U_const, U_const])
    assert m.shape == (2, 2, 2)
    assert np.allclose(m[..., 0], 0.0)
    assert np.allclose(m[..., 1], -0.5)
    U = np.random.default_rng(3).uniform(size=(20000, 3))
    mu = payoff_means([U])[0]
    assert np.all(np.abs(mu) < 0.02)


def test_monotone_losses_and_crc_choice():
    raw = np.array([[1, 0],
                    [0, 0],
                    [0, 1]], dtype=float)
    assert np.array_equal(_monotone_losses(raw), np.array([[1, 1], [0, 1], [0, 1]]))

    # Certified: S = [5, 2, 0], m = 10, alpha = 0.2 -> (0+1)/11 <= 0.2 at index 2.
    assert crc_select([5, 2, 0], m=10, alpha=0.2) == (2, True)
    # The smallest qualifying index is taken: index 1 fails ((2+1)/11 > 0.2), index 2 passes.
    assert crc_select([9, 2, 0], m=10, alpha=0.2) == (2, True)
    # Index 1 already qualifies: (1+1)/11 = 0.18 <= 0.2.
    assert crc_select([9, 1, 0], m=10, alpha=0.2) == (1, True)
    # Non-certified: no index qualifies; the smallest index with minimal sum.
    assert crc_select([9, 8, 7], m=5, alpha=0.1) == (2, False)
    assert crc_select([4, 3, 3], m=5, alpha=0.1) == (1, False)
    with pytest.raises(ValueError):
        crc_select([1, 0], m=5, alpha=1.0)


def test_fit_band_certified_on_nominal_episodes():
    rng = np.random.default_rng(4)
    U_fit = [rng.uniform(size=(300, 2)) for _ in range(20)]
    U_cal = [rng.uniform(size=(300, 2)) for _ in range(20)]
    alpha = 0.1
    band = fit_band(U_fit, U_cal, floor=0.02, delta=0.05, alpha=alpha)
    assert isinstance(band, NominalBand)
    assert band.certified
    assert band.width in (2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0)
    m = len(U_cal)
    assert (band.alarm_fraction * m + 1) / (m + 1) <= alpha + 1e-12
    kw = band.gate_kwargs()
    assert kw["centre"].shape == (2, 2) and kw["eps"].shape == (2, 2)
    assert np.all(np.abs(kw["centre"]) + kw["eps"] < 1.0)
    assert np.all(kw["eps"] >= 0.02 - 1e-12)


def test_fit_band_non_certified_branch():
    rng = np.random.default_rng(5)
    U_fit = [rng.uniform(size=(100, 2)) for _ in range(5)]
    U_cal = [np.full((50, 2), 0.999) for _ in range(6)]  # every width alarms
    band = fit_band(U_fit, U_cal, floor=0.02, delta=0.05, alpha=0.1)
    assert not band.certified
    assert band.width == 2.0  # first index of the minimal (all-alarm) loss sum
    assert band.alarm_fraction == 1.0


def test_halfwidth_is_capped_below_one():
    band = NominalBand(np.array([[0.9, -0.5]]), np.array([[0.1, 0.1]]), floor=0.01, width=16.0)
    hw = band.halfwidth()
    assert np.allclose(hw[0, 0], 0.95 - 0.9)
    assert np.allclose(hw[0, 1], min(max(16 * 0.1, 0.01), 0.95 - 0.5))
    assert np.all(np.abs(band.centre) + hw < 1.0)
    with pytest.raises(ValueError):
        NominalBand(np.array([[0.96, 0.0]]), np.array([[0.0, 0.0]]), floor=0.0).halfwidth(2.0)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            t0 = time.perf_counter()
            fn()
            print(f"PASS {name} ({time.perf_counter() - t0:.2f}s)")
