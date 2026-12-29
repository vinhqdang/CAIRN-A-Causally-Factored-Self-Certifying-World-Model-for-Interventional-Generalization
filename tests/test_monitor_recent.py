"""Tests for cairn.monitor_recent: the WATCH monitor.

Each test must be able to fail: false-alarm rates are compared with the nominal level
plus a Monte Carlo margin, and power is checked on a clear shift.
"""

import os
import sys

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cairn.monitor_recent import watch  # noqa: E402

ALPHA = 0.05


def _margin(B, level=ALPHA, k=3.0):
    return level + k * np.sqrt(level * (1 - level) / B)


def test_watch_online_bag_controls_false_alarms():
    rng = np.random.default_rng(103)
    B, n, T = 600, 300, 400
    ref = rng.standard_normal((n, B))
    stream = rng.standard_normal((T, B))
    out = watch(ref, stream, delta=ALPHA, seed=3)
    rate = np.mean(out["alarm_time"] >= 0)
    assert rate <= _margin(B), f"WATCH false-alarm rate {rate:.3f} above nominal {ALPHA}"


def test_watch_detects_half_sd_mean_shift():
    rng = np.random.default_rng(104)
    B, n, T = 200, 500, 400
    ref = rng.standard_normal((n, B))
    stream = rng.standard_normal((T, B)) + 0.5
    out = watch(ref, stream, delta=ALPHA, seed=4)
    a = out["alarm_time"]
    assert np.mean(a >= 0) >= 0.9, "WATCH power on a 0.5 sd shift is too low"


def test_watch_fixed_reference_is_not_valid():
    # Documents the failure that motivates the online bag: with a fixed reference the
    # p-values share the reference, so false alarms exceed the nominal level.
    rng = np.random.default_rng(105)
    B, n, T = 1000, 300, 1000
    ref = rng.standard_normal((n, B))
    stream = rng.standard_normal((T, B))
    out = watch(ref, stream, delta=ALPHA, seed=5, calibration="fixed")
    rate = np.mean(out["alarm_time"] >= 0)
    assert rate > _margin(B, k=2.0), (
        f"fixed-reference rate {rate:.3f} unexpectedly within the nominal level")


def test_watch_covariate_weights_reduce_false_alarms_under_covariate_shift():
    # The monitored score depends on x, and the stream covariates are shifted, so an
    # unweighted monitor alarms although Y | X is unchanged.
    rng = np.random.default_rng(106)
    R, n, T = 40, 400, 400
    weighted, plain = [], []
    for r in range(R):
        rx = rng.standard_normal((n, 1))
        sx = rng.standard_normal((T, 1)) + 1.0
        ref = np.abs(rng.standard_normal((n, 1))) * (1 + np.abs(rx))
        st = np.abs(rng.standard_normal((T, 1))) * (1 + np.abs(sx))
        a = watch(ref, st, seed=r, ref_x=rx, stream_x=sx)["alarm_time"][0]
        weighted.append(a >= 0)
        a = watch(ref, st, seed=r)["alarm_time"][0]
        plain.append(a >= 0)
    w_rate, p_rate = np.mean(weighted), np.mean(plain)
    assert w_rate < p_rate - 0.1, (w_rate, p_rate)
    assert w_rate <= 0.15, f"covariate-weighted false-alarm rate {w_rate:.3f}"
