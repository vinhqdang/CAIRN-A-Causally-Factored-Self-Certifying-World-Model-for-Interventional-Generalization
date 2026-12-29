import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
import torch

from cairn.joint import JointModel
from cairn.quantile import N_TAUS
from cairn.temporal import _pinball_per_node, make_windows

torch.set_num_threads(1)


def _linear_system(T=600, seed=0):
    """d = 2 states, m = 1 action: a linear, noisy, lagged system."""
    rng = np.random.default_rng(seed)
    z = np.zeros((T + 1, 2))
    a = rng.standard_normal((T, 1))
    for t in range(T):
        z[t + 1, 0] = 0.7 * z[t, 0] + 0.5 * a[t, 0] + 0.1 * rng.standard_normal()
        z[t + 1, 1] = 0.6 * z[t, 1] + 0.3 * z[t, 0] + 0.1 * rng.standard_normal()
    ep = {"z": z, "a": a, "do_mask": np.zeros((T, 2)), "regime": 0}
    return make_windows([ep], 1)


def _loss(model, win):
    with torch.no_grad():
        q = model._mlp(model._std_x(win["x"]), None)
        return float(_pinball_per_node(q, model._std_y(win["x"], win["y"])).mean())


def test_shapes_and_monotone_quantiles():
    win = _linear_system()
    m = JointModel(2, 1, L=1, hidden=16, diff_vars=[1])
    q = m.predict(win["x"])
    assert q.shape == (win["x"].shape[0], 2, N_TAUS)
    assert torch.all(q[..., 1:] - q[..., :-1] >= 0)
    assert m.structure()[0][0].sum() == 0          # no contemporaneous edges
    assert m.structure()[0][1].all() and m.structure()[1].all()


def test_within_step_inputs_have_no_effect():
    win = _linear_system()
    m = JointModel(2, 1, L=1, hidden=16, diff_vars=[1])
    x = win["x"]
    x2 = x.clone()
    x2[:, :2] += 5.0          # lag-0 states
    assert torch.equal(m.predict(x), m.predict(x2))
    x3 = x.clone()
    x3[:, 2:4] += 5.0         # lag-1 states must matter
    assert not torch.equal(m.predict(x), m.predict(x3))


def test_loss_falls_on_linear_system():
    win = _linear_system()
    m = JointModel(2, 1, L=1, hidden=32)
    m._set_stats(win["x"], win["y"])
    before = _loss(m, win)
    m.fit_mechanisms(win, steps=400, lr=5e-3, seed=0)
    after = _loss(m, win)
    assert after < 0.5 * before


def test_reinit_redraws_from_seed_and_continue_keeps_parameters():
    win = _linear_system()
    m = JointModel(2, 1, L=1, hidden=16)
    m.fit_mechanisms(win, steps=30, seed=1)
    trained = [p.detach().clone() for p in m._mech_params()]
    # reinit=False: the first update starts from the present parameters.
    N = win["x"].shape[0]
    idx = torch.randint(N, (512,), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():  # the training loss: sum over nodes, mean over batch
        Xs, Ys = m._std_x(win["x"][idx]), m._std_y(win["x"][idx], win["y"][idx])
        expected = float(_pinball_per_node(m._mlp(Xs, None), Ys).sum(1).mean())
    res = m.fit_mechanisms(win, steps=1, reinit=False, seed=2)
    assert res["final_loss"] == pytest.approx(expected, rel=1e-4)
    # reinit=True with no steps re-draws the parameters, deterministically.
    m.fit_mechanisms(win, steps=0, reinit=True, seed=3)
    a = [p.detach().clone() for p in m._mech_params()]
    m.fit_mechanisms(win, steps=0, reinit=True, seed=3)
    b = [p.detach().clone() for p in m._mech_params()]
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert not all(torch.equal(x, y) for x, y in zip(a, trained))


def test_nodes_argument_raises():
    win = _linear_system(T=50)
    m = JointModel(2, 1, L=1, hidden=8)
    with pytest.raises(NotImplementedError):
        m.fit_mechanisms(win, steps=1, nodes=[0])
