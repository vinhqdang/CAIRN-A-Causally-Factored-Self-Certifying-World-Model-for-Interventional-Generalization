"""Tests for cairn.monitor_recent: martingale monitors and tsDCI root-cause analysis.

Each test must be able to fail: false-alarm rates are compared with the nominal level
plus a Monte Carlo margin, and power is checked on a clear shift.
"""

import os
import sys

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cairn.monitor_recent import ts_dci, watch  # noqa: E402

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


def _linear_svar(rng, d, m, A, B, T, n_ep, planted=None, start=0):
    """Linear SVAR z_{t+1} = A z_t + B a_t + noise; planted = node whose incoming
    coefficients are sign-flipped from time ``start`` on (anomalous regime)."""
    eps = []
    for _ in range(n_ep):
        z = np.zeros((T + 1, d))
        a = np.zeros((T, m))
        z[0] = rng.normal(size=d)
        ac = rng.normal(size=m)
        for t in range(T):
            ac = 0.8 * ac + 0.2 * rng.normal(size=m)
            a[t] = ac
            A_t = A.copy()
            B_t = B.copy()
            if planted is not None and t >= start:
                A_t[:, planted] *= -1.0
                B_t[:, planted] *= -1.0
            z[t + 1] = A_t.T @ z[t] + B_t.T @ a[t] + 0.5 * rng.normal(size=d)
        eps.append({"z": z, "a": a})
    return eps


def _svar_params(seed, d=5, m=2):
    r = np.random.default_rng(seed)
    A = np.zeros((d, d))          # A[j, i]: z_j(t) -> z_i(t+1)
    for i in range(d):
        A[i, i] = 0.5
    for i, j in [(0, 1), (1, 2), (2, 3), (3, 4)]:
        A[j, i] = r.choice([-1.0, 1.0]) * r.uniform(0.6, 0.9)
    B = np.zeros((m, d))
    B[0, 0] = 0.8
    B[1, 3] = -0.7
    return A, B


def test_ts_dci_finds_planted_changed_coefficient_not_healthy_child():
    rng = np.random.default_rng(107)
    d, m = 5, 2
    A, B = _svar_params(1, d, m)
    normal = _linear_svar(rng, d, m, A, B, T=200, n_ep=8)
    anomalous = _linear_svar(rng, d, m, A, B, T=200, n_ep=1, planted=1)[0]
    out = ts_dci(normal, anomalous, L=1, alpha=ALPHA)
    assert 1 in out["roots"], f"planted root not found, roots={out['roots']}"
    assert int(np.argmax(out["score"])) == 1
    children_of_1 = [i for i in range(d) if A[1, i] != 0 and i != 1]
    assert children_of_1, "test graph must give node 1 a child"
    for c in children_of_1:
        assert c not in out["roots"], f"healthy child {c} flagged as root"


def test_ts_dci_rarely_flags_roots_without_a_change():
    rng = np.random.default_rng(108)
    d, m = 5, 2
    A, B = _svar_params(2, d, m)
    hits = 0
    R = 10
    for _ in range(R):
        normal = _linear_svar(rng, d, m, A, B, T=200, n_ep=6)
        same = _linear_svar(rng, d, m, A, B, T=200, n_ep=1)[0]
        if ts_dci(normal, same, L=1, alpha=ALPHA)["roots"]:
            hits += 1
    assert hits <= 3, f"{hits}/{R} no-change runs flagged a root"
