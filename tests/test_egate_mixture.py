import math
import time

import numpy as np
import torch

from cairn.egate import EGate
from cairn.egate_mixture import AgeMixtureGate, e_bh, run_gate, tolerance_from_calibration

torch.set_num_threads(1)


def test_single_component_matches_scalar_egate():
    rng = np.random.default_rng(0)
    # Healthy prefix, then a shift, then a saturating stretch that reaches the log-wealth cap.
    stream = np.concatenate([
        rng.uniform(size=800),
        rng.beta(3.0, 1.0, size=400),
        np.full(300, 0.999),
    ])
    for eps in (0.0, 0.1):
        gate = EGate(0.05, eps=eps)
        scalar_lw, scalar_alarm = [], None
        for t, u in enumerate(stream):
            fired = gate.update(float(u))
            scalar_lw.append(gate.log_wealth)
            if fired and scalar_alarm is None:
                scalar_alarm = t
        res = run_gate(stream[:, None], kind="single", delta=0.05, eps=eps)
        assert np.allclose(res["log_wealth"][:, 0], scalar_lw, rtol=0, atol=1e-9), eps
        expected_alarm = -1 if scalar_alarm is None else scalar_alarm
        assert res["alarm_time"][0] == expected_alarm, eps
        assert max(scalar_lw) > 79.0  # the cap region was exercised


def test_mixture_matches_bruteforce_components():
    """Mixture wealth equals sum_k pi_k W_k + tail, with W_k explicit EGate objects
    started at age k*grid."""
    rng = np.random.default_rng(3)
    T, grid, eps, delta = 120, 10, 0.1, 0.05
    u = rng.beta(2.0, 1.0, size=T)
    K = 40  # explicit components; components k >= K never start within T steps
    gates = [EGate(delta, eps=eps) for _ in range(K)]
    gate = AgeMixtureGate(1, delta=delta, eps=eps, grid=grid)
    for t in range(T):
        for k in range(K):
            if k * grid <= t:
                gates[k].update(float(u[t]))
        gate.update(u[t:t + 1])
        W = 0.0
        for k in range(K):
            pi = 1.0 / ((k + 1) * (k + 2))
            Wk = math.exp(gates[k].log_wealth) if k * grid <= t else 1.0
            W += pi * Wk
        W += 1.0 / (K + 1)  # tail: components k >= K are unstarted (wealth 1)
        assert abs(gate.log_wealth[0] - math.log(W)) < 1e-9, t


def test_max_components_cap_never_drops_started():
    rng = np.random.default_rng(4)
    T, grid, eps, delta, cap = 100, 10, 0.1, 0.05, 3
    u = rng.uniform(size=T)
    res = run_gate(u[:, None], kind="mixture", delta=delta, eps=eps, grid=grid, max_components=cap)
    gates = [EGate(delta, eps=eps) for _ in range(cap)]
    for t in range(T):
        for k in range(cap):
            if k * grid <= t:
                gates[k].update(float(u[t]))
    W = sum(math.exp(gates[k].log_wealth) / ((k + 1) * (k + 2)) for k in range(cap))
    W += 1.0 / (cap + 1)
    assert abs(res["log_wealth"][-1, 0] - math.log(W)) < 1e-9


def test_reset_restores_fresh_behaviour():
    rng = np.random.default_rng(5)
    a = rng.uniform(size=300)
    b = rng.beta(3.0, 1.0, size=300)
    gate = AgeMixtureGate(2, grid=25)
    for x in a:
        gate.update(np.array([x, x]))
    gate.reset(0)
    fresh = run_gate(b[:, None], kind="mixture", grid=25)
    out = []
    for x in b:
        gate.update(np.array([x, x]))
        out.append(gate.log_wealth[0])
    assert np.allclose(np.array(out), fresh["log_wealth"][:, 0], atol=1e-12)
    assert gate.ages[0] == len(b) and gate.ages[1] == len(a) + len(b)


def test_false_alarm_fraction_under_uniform_null():
    delta, n_streams, T = 0.05, 200, 2000
    rng = np.random.default_rng(6)
    U = rng.uniform(size=(T, n_streams))
    se = math.sqrt(delta * (1 - delta) / n_streams)
    for eps in (0.0, 0.1):
        res = run_gate(U, kind="mixture", delta=delta, eps=eps)
        frac = float(np.mean(res["alarm_time"] >= 0))
        print(f"false-alarm fraction (mixture, eps={eps}): {frac:.4f}  bound {delta + 3 * se:.4f}")
        assert frac <= delta + 3 * se


def test_delay_mixture_vs_single_after_healthy_prefix():
    rng = np.random.default_rng(7)
    n_rep, prefix, post = 50, 3000, 2000
    pre = rng.uniform(size=(prefix, n_rep))
    shifted = rng.beta(3.0, 1.0, size=(post, n_rep))
    U = np.vstack([pre, shifted])
    delta = 0.05
    thresh = math.log(1.0 / delta)
    out = {}
    for kind in ("single", "mixture"):
        res = run_gate(U, kind=kind, delta=delta, eps=0.1, grid=25)
        lw = res["log_wealth"][prefix:]
        above = lw >= thresh
        detected = above.any(axis=0)
        first = np.where(detected, above.argmax(axis=0) + 1, np.nan)  # steps after the shift
        prefix_false = int(np.sum(np.any(res["log_wealth"][:prefix] >= thresh, axis=0)))
        out[kind] = (np.nanmedian(first), np.nanmean(first), int(detected.sum()), prefix_false)
        print(f"{kind:8s}: median delay {out[kind][0]:.0f}, mean delay {out[kind][1]:.1f}, "
              f"detected {out[kind][2]}/{n_rep}, prefix false alarms {prefix_false}")
    assert out["mixture"][0] < out["single"][0]


def test_speed_10000_steps_d11():
    rng = np.random.default_rng(8)
    U = rng.uniform(size=(10000, 11))
    t0 = time.perf_counter()
    run_gate(U, kind="mixture", delta=0.05, eps=0.1, grid=25)
    elapsed = time.perf_counter() - t0
    print(f"10000 steps, d=11, mixture: {elapsed:.2f} s")
    assert elapsed < 20.0


def test_e_bh_and_tolerance():
    e = np.array([0.5, 30.0, 2.0, 100.0, 0.1])
    rej = e_bh(e, alpha=0.1)
    # n=5, alpha=0.1: k=2 satisfies e_(2)=30 >= 5/(0.1*2)=25; k=3 needs 16.7 vs e_(3)=2 -> no.
    assert list(rej) == [1, 3]
    assert e_bh(np.array([0.1, 0.2]), alpha=0.05).size == 0
    tol = tolerance_from_calibration(1000, 0.05, d=2, eta=0.01)
    expected = 3 * (math.sqrt(math.log(2 * 2 / 0.05) / 2000) + 1 / 1001 + 0.01)
    assert abs(tol - expected) < 1e-12


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            t0 = time.perf_counter()
            fn()
            print(f"PASS {name} ({time.perf_counter() - t0:.2f}s)")
