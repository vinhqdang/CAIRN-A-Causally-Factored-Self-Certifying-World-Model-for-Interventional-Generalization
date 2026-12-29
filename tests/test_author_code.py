"""Checks of the adapters around published code; skipped without a clone."""

import os

import numpy as np
import pytest

from experiments import author_code as ac


def need(name):
    if not os.path.isdir(os.path.join(ac.EXT, name)):
        pytest.skip(f"{name} not cloned, see experiments/author_code.py")


def _episode(T, A, B, seed):
    r = np.random.default_rng(seed)
    z, a = np.zeros((T + 1, len(A))), r.standard_normal((T, B.shape[1]))
    for t in range(T):
        z[t + 1] = A @ z[t] + B @ a[t] + r.standard_normal(len(A))
    return {"z": z, "a": a}


def test_ts_dci_names_the_changed_mechanism_and_fast_path_agrees():
    need("pyCIPHOD")
    A = 0.4 * np.eye(4)
    A[1, 0] = A[2, 1] = 0.5
    B = np.zeros((4, 2))
    B[0, 0] = B[3, 1] = 1
    A2 = A.copy()
    A2[1, 0] = -0.5
    n, b = [_episode(1500, A, B, 0)], _episode(1500, A2, B, 1)
    x, y = ac.ts_dci(n, b), ac.ts_dci(n, b, fast=False)
    assert int(np.argmax(x["score"])) == 1
    np.testing.assert_allclose(x["score"], y["score"], rtol=1e-6)


def test_conditional_ctm_equals_the_published_class():
    need("cctm")
    r = np.random.default_rng(0)
    ref, x = r.standard_normal((300, 1)), 0.7 + r.standard_normal((400, 1))
    lw = ac.conditional_ctm(ref, x)[:, 0]
    CondCTM = ac._load("cond_ctm", "cctm").CondCTM
    t = CondCTM(0.1, ref[:, 0], D=0.5, C=0.05, smooth_param=1e-6)
    want = np.cumsum(np.log([t.step(v)[0] for v in x[:, 0]]))
    np.testing.assert_allclose(lw, want)
    assert lw[-1] > np.log(20)


def test_watch_weights_reduce_wealth_under_covariate_shift():
    # With a large calibration set; with 500 points their fixed weighted
    # calibration set alarms as often as the unweighted martingale.
    need("watch")
    g = {"watch": [], "watch_unweighted": []}
    for s in range(4):
        r = np.random.default_rng(s)
        tx, rx = r.standard_normal((500, 1)), r.standard_normal((2400, 1))
        sx = r.standard_normal((700, 1)) + 1.0
        e = [np.abs(r.standard_normal((len(x), 1))) * (1 + np.abs(x))
             for x in (rx, sx)]
        o = ac.watch(*e, tx, rx, sx, seed=s)
        for k in g:
            g[k].append(o[k].max())
    assert np.mean(g["watch"]) < np.mean(g["watch_unweighted"])


def test_watch_level_without_shift_and_power():
    need("watch")
    r = np.random.default_rng(0)
    x = [r.standard_normal((300, 2)) for _ in range(3)]
    ref, st = r.standard_normal((300, 60)), r.standard_normal((300, 60))
    st[:, 30:] += 0.7
    o = ac.watch(ref, st, *x)
    for k in ("watch", "watch_unweighted"):
        a = o[k].max(0) >= np.log(20)
        assert a[:30].mean() <= 0.17 and a[30:].mean() >= 0.9


def test_all_gates_run_in_one_process():
    need("watch"), need("cctm")
    from experiments.recent_monitors import gate_paths
    r = np.random.default_rng(0)
    for k in ("p_values", "martingales", "cond_ctm"):
        ac.sys.modules.pop(k, None)
    x = [r.standard_normal((100, 3)) for _ in range(3)]
    o = gate_paths(r.random((100, 2)), r.random((100, 2)), *x, drop=[0])
    assert set(o) == {"cctm", "watch", "watch_unweighted"}
    assert all(v.shape == (100, 2) and np.isfinite(v).all()
               for v in o.values())


def test_rescaled_jumper_equals_the_published_one_and_stays_finite():
    need("watch")
    M = ac._watch_modules()[1]
    p = np.random.default_rng(0).random(800) ** 1.5
    want = np.log(M.composite_jumper_martingale(p, return_alarm=True)[1])
    np.testing.assert_allclose(ac.composite_jumper(p), want, atol=1e-9)
    assert np.isfinite(ac.composite_jumper(np.full(5000, 1e-3))).all()
