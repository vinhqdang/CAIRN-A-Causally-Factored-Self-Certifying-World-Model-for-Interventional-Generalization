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
    from cond_ctm import CondCTM
    t = CondCTM(0.1, ref[:, 0], D=0.5, C=0.05, smooth_param=1e-6)
    want = np.cumsum(np.log([t.step(v)[0] for v in x[:, 0]]))
    np.testing.assert_allclose(lw, want)
    assert lw[-1] > np.log(20)
