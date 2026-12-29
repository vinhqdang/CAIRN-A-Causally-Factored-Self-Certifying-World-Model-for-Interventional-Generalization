import copy
import time

import numpy as np
import pytest
import torch
from scipy.special import logsumexp
from scipy.stats import norm

from cairn.diagnosis import (EdgeDiagnosis, edge_effects, input_name,
                             repair_quantiles, select_repair, to_original, _pinball)
from cairn.temporal import TemporalCairn, make_windows

torch.set_num_threads(1)

D, M_ACT = 3, 1


def _roll_att(rng, T, att=1.0):
    """Node 1 depends on z0 at lag 1 with strength att (att < 1 attenuates the edge)."""
    z = np.zeros((T + 1, D))
    z[0] = rng.normal(0, 0.5, D)
    a = rng.normal(0, 1, (T, M_ACT))
    for t in range(T):
        z[t + 1, 0] = 0.5 * z[t, 0] + 0.8 * np.tanh(a[t, 0]) + 0.2 * rng.normal()
        z[t + 1, 1] = 0.4 * z[t, 1] + att * 1.2 * np.tanh(1.5 * z[t, 0]) + 0.2 * rng.normal()
        z[t + 1, 2] = (0.5 * z[t, 2] + 0.8 * np.tanh(z[t, 0]) + 0.8 * np.tanh(z[t, 1])
                       + 0.2 * rng.normal())
    return dict(z=z, a=a, do_mask=np.zeros((T, D)), regime=0)


def _roll_sym(rng, T, prod=False):
    """Symmetric parents z0, z1 of node 2; healthy mechanism additive, broken one a product."""
    z = np.zeros((T + 1, D))
    z[0] = rng.normal(0, 0.5, D)
    a = rng.normal(0, 1, (T, M_ACT))
    for t in range(T):
        z[t + 1, 0] = 0.5 * z[t, 0] + 0.5 * rng.normal()
        z[t + 1, 1] = 0.5 * z[t, 1] + 0.5 * rng.normal()
        mech = (2.0 * z[t, 0] * z[t, 1] if prod
                else 0.8 * np.tanh(2 * z[t, 0]) + 0.8 * np.tanh(2 * z[t, 1]))
        z[t + 1, 2] = 0.5 * z[t, 2] + mech + 0.2 * rng.normal()
    return dict(z=z, a=a, do_mask=np.zeros((T, D)), regime=0)


def _fit(roll, parents, seed=0, steps=1500):
    """Fit mechanisms with a fixed structure.  parents[i] lists the lag-1 parents
    of node i as flat input indices: state lag 1 is D + var, action lag 1 is 2 D + k
    (L = 1).  The self lag-1 edge is always included."""
    torch.manual_seed(seed)
    tr = make_windows([roll(np.random.default_rng(1), 300) for _ in range(20)], 1)
    model = TemporalCairn(D, M_ACT, L=1, hidden=32)
    A = np.zeros((2, D, D), dtype=int)
    Mk = np.zeros((1, M_ACT, D), dtype=int)
    for i in range(D):
        A[1, i, i] = 1
        for j in parents[i]:
            if D <= j < 2 * D:
                A[1, j - D, i] = 1
            elif j >= 2 * D:
                Mk[0, j - 2 * D, i] = 1
            else:
                raise ValueError("parents must be lag-1 inputs")
    model.set_structure(A, Mk)
    model.fit_mechanisms(tr, steps=steps, seed=seed)
    return model


ATT_PARENTS = {0: [6], 1: [3], 2: [3, 4]}  # action -> node 0; z0 -> node 1; z0, z1 -> node 2
SYM_PARENTS = {0: [], 1: [], 2: [3, 4]}


@pytest.fixture(scope="module")
def att_model():
    return _fit(_roll_att, ATT_PARENTS)


@pytest.fixture(scope="module")
def sym_model():
    return _fit(_roll_sym, SYM_PARENTS)


def test_edge_effects_zero_for_non_parents(att_model):
    x = make_windows([_roll_att(np.random.default_rng(20), 300)], 1)["x"][:200]
    inputs, C, q, sd = edge_effects(att_model, x, node=1)
    assert set(inputs) <= {3, 4}
    assert C.shape == (200, len(inputs))
    assert q.shape == (200, 7) and sd.shape == (200,)
    assert np.all(np.abs(C) <= 8.0)
    # Non-parent inputs cannot move the node's quantiles at all.
    x2 = x.clone()
    for j in (0, 1, 2, 5, 6):
        x2[:, j] += 3.0
    assert torch.equal(att_model.predict(x)[:, 1], att_model.predict(x2)[:, 1])


def test_edge_effects_drops_inputs_without_effect(att_model):
    model = copy.deepcopy(att_model)
    with torch.no_grad():
        model.W1[1, 4, :] = 0.0  # input 4 (self lag 1) no longer affects node 1
    x = make_windows([_roll_att(np.random.default_rng(21), 200)], 1)["x"][:100]
    inputs, C, _, _ = edge_effects(model, x, node=1)
    assert inputs == [3]
    assert C.shape == (100, 1)


def test_input_name(att_model):
    assert input_name(att_model, 0) == ("state", 0, 0)
    assert input_name(att_model, 3) == ("state", 1, 0)
    assert input_name(att_model, 4) == ("state", 1, 1)
    assert input_name(att_model, 6) == ("action", 1, 0)


def test_diagnosis_finds_broken_edge(att_model):
    bro = make_windows([_roll_att(np.random.default_rng(5), 400, att=0.3)], 1)
    u = att_model.pits(bro["x"], bro["y"], torch.Generator().manual_seed(0)).numpy()[:, 1]
    inputs, C, _, _ = edge_effects(att_model, bro["x"], 1)
    diag = EdgeDiagnosis(len(inputs)).update(u, C)
    flat = [inputs[j] for j in diag.confidence_set(0.05)]
    print("broken edge: inputs", inputs, "best", inputs[diag.best],
          input_name(att_model, inputs[diag.best]), "confidence set", flat,
          "log evidence", np.round(diag.log_evidence, 1))
    assert inputs[diag.best] == 3
    assert input_name(att_model, inputs[diag.best]) == ("state", 1, 0)
    assert 3 in flat


def test_confidence_set_coverage_under_alternative(att_model):
    """Data drawn from the assumed alternative for the true edge j = 3: (b, kappa, s)
    from the prior, then xi = b - kappa C_3(x) + s e.  The set must contain
    j = 3 with probability at least 0.95."""
    x = make_windows([_roll_att(np.random.default_rng(22), 400)], 1)["x"][:150]
    inputs, C, _, _ = edge_effects(att_model, x, 1)
    j_true = inputs.index(3)
    for n_sub in (150, 40):
        hits, sizes = [], []
        for r in range(200):
            rng = np.random.default_rng(1000 + r)
            s = np.sqrt(2.0 / rng.gamma(2.0))  # s^2 ~ InvGamma(2, 2)
            b, kappa = s * rng.normal(size=2)
            xi = b - kappa * C[:n_sub, j_true] + s * rng.normal(size=n_sub)
            diag = EdgeDiagnosis(len(inputs)).update(norm.cdf(xi), C[:n_sub])
            cs = diag.confidence_set(0.05)
            hits.append(j_true in cs)
            sizes.append(len(cs))
        cov = float(np.mean(hits))
        print(f"coverage n={n_sub}: {cov:.3f}, mean set size {np.mean(sizes):.2f} of {len(inputs)}")
        assert cov >= 0.95


def test_closed_form_matches_monte_carlo_prior():
    """Closed-form log evidence agrees with a Monte Carlo integral over the prior."""
    rng = np.random.default_rng(31)
    n = 30
    C = np.clip(rng.normal(0.0, 1.0, n), -8.0, 8.0)
    xi = 0.4 - 0.6 * C + 0.8 * rng.normal(size=n)
    u = norm.cdf(xi)
    closed = EdgeDiagnosis(1).update(u, C[:, None]).log_evidence[0]

    xi_c = norm.ppf(np.clip(u, 1e-4, 1 - 1e-4))
    base = norm.logpdf(xi_c).sum()
    mc = np.random.default_rng(32)
    K, chunk = 1_000_000, 100_000
    vals = []
    for _ in range(K // chunk):
        s2 = 2.0 / mc.gamma(2.0, size=chunk)
        s = np.sqrt(s2)
        b = s * mc.normal(size=chunk)
        kappa = s * mc.normal(size=chunk)
        mu = b[:, None] - kappa[:, None] * C[None, :]
        ll = -0.5 * np.log(2 * np.pi * s2)[:, None] - 0.5 * (xi_c[None, :] - mu) ** 2 / s2[:, None]
        vals.append(ll.sum(axis=1) - base)
    mc_ev = logsumexp(np.concatenate(vals)) - np.log(K)
    print(f"closed form {closed:.4f}  Monte Carlo {mc_ev:.4f}")
    assert abs(closed - mc_ev) < 0.05


def test_batch_update_equals_one_by_one(att_model):
    bro = make_windows([_roll_att(np.random.default_rng(23), 300, att=0.5)], 1)
    x = bro["x"][:120]
    u = att_model.pits(x, bro["y"][:120], torch.Generator().manual_seed(1)).numpy()[:, 1]
    inputs, C, _, _ = edge_effects(att_model, x, 1)
    batch = EdgeDiagnosis(len(inputs)).update(u, C)
    seq = EdgeDiagnosis(len(inputs))
    for i in range(len(u)):
        seq.update(u[i:i + 1], C[i:i + 1])
    assert np.allclose(batch.log_evidence, seq.log_evidence, rtol=1e-10, atol=1e-9)
    assert np.allclose(batch.log_max, seq.log_max, rtol=1e-10, atol=1e-9)
    assert batch.best == seq.best
    assert batch.confidence_set() == seq.confidence_set()


def test_repair_reduces_pinball_after_attenuation(att_model):
    tr = make_windows([_roll_att(np.random.default_rng(11), 600, att=0.3)], 1)
    u_tr = att_model.pits(tr["x"], tr["y"], torch.Generator().manual_seed(2)).numpy()[:, 1]
    inputs, C_tr, _, _ = edge_effects(att_model, tr["x"], 1)
    diag = EdgeDiagnosis(len(inputs)).update(u_tr, C_tr)

    te = make_windows([_roll_att(np.random.default_rng(12), 400, att=0.3)], 1)
    inputs_te, C_te, q_te, sd_te = edge_effects(att_model, te["x"], 1)
    assert inputs_te == inputs
    rep = to_original(att_model, repair_quantiles(diag, q_te, sd_te, C_te), te["x"], 1)
    y = te["y"][:, 1].numpy()
    raw = att_model.predict(te["x"])[:, 1].numpy()
    assert rep.shape == (len(y), 7)
    assert np.all(np.diff(rep, axis=1) >= -1e-6)
    loss_raw, loss_rep = _pinball(raw, y), _pinball(rep, y)
    print(f"pinball raw {loss_raw:.4f} repaired {loss_rep:.4f}")
    assert loss_rep < loss_raw


def test_repair_without_edges_runs(att_model):
    te = make_windows([_roll_att(np.random.default_rng(13), 200)], 1)
    _, _, q, sd = edge_effects(att_model, te["x"], 1)
    zeros = np.zeros((q.shape[0], 1))
    rep = repair_quantiles(EdgeDiagnosis(1), q, sd, zeros)
    assert rep.shape == (q.shape[0], 7) and np.all(np.isfinite(rep))


def test_factors_of_a_learned_product_are_not_separated():
    """A learned product x1 * x2 that loses strength: weakening either factor
    gives the same data, so both edges must stay in the confidence set."""
    rng = np.random.default_rng(5)
    x = rng.normal(size=(400, 2))
    prod = 2.0 * x[:, 0] * x[:, 1]
    # Cutting either factor removes the whole product.
    C = np.c_[prod, prod, rng.normal(size=400)]
    u = norm.cdf(-0.7 * prod + rng.normal(size=400))
    diag = EdgeDiagnosis(3).update(u, C)
    assert diag.log_evidence[0] == pytest.approx(diag.log_evidence[1])
    assert diag.confidence_set(0.05) == [0, 1]


def test_select_repair_restores_parameters_for_closed_form(att_model):
    model = copy.deepcopy(att_model)
    bro = make_windows([_roll_att(np.random.default_rng(14), 300, att=0.3)], 1)
    u = model.pits(bro["x"], bro["y"], torch.Generator().manual_seed(4)).numpy()[:, 1]
    before = [p.detach().clone() for p in model._mech_params()]
    out = select_repair(model, bro, 1, u, steps=100, lr=1e-3, holdout=0.25, seed=0)
    assert out["choice"] in ("closed_form", "refit")
    assert np.isfinite(out["loss_closed_form"]) and np.isfinite(out["loss_refit"])
    if out["choice"] == "closed_form":
        for p, o in zip(model._mech_params(), before):
            assert torch.equal(p, o)
    with pytest.raises(ValueError):
        select_repair(model, bro, 1, u[:5])


def test_non_finite_inputs_raise(att_model):
    x = make_windows([_roll_att(np.random.default_rng(25), 50)], 1)["x"][:10]
    inputs, C, _, _ = edge_effects(att_model, x, 1)
    u = np.full(10, 0.5)
    u[3] = np.nan
    with pytest.raises(ValueError):
        EdgeDiagnosis(len(inputs)).update(u, C)
    C_bad = C.copy()
    C_bad[0, 0] = np.inf
    with pytest.raises(ValueError):
        EdgeDiagnosis(len(inputs)).update(np.full(10, 0.5), C_bad)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            t0 = time.perf_counter()
            fn()
            print(f"PASS {name} ({time.perf_counter() - t0:.2f}s)")


def test_average_shapes():
    """One shape reproduces the plain diagnosis; with two shapes the set keeps
    the true edge at every n when either shape is the right one."""
    from cairn.diagnosis import average_shapes
    rng = np.random.default_rng(0)
    miss = 0
    for r in range(200):
        x = rng.normal(size=(150, 3))
        C = x ** 2 - 1
        F = C if r % 2 else x
        u = norm.cdf(0.2 - 0.5 * F[:, 1] + 1.1 * rng.normal(size=150))
        a, b = EdgeDiagnosis(3), EdgeDiagnosis(3)
        out = False
        for k in range(0, 150, 10):
            a.update(u[k:k + 10], C[k:k + 10])
            b.update(u[k:k + 10], x[k:k + 10])
            out |= 1 not in average_shapes([a, b])[1]
        miss += out
        le, cs = average_shapes([a, b])
        assert int(np.argmax(le)) == 1
    le, cs = average_shapes([a])
    assert np.allclose(le, a.log_evidence) and cs == a.confidence_set(0.05)
    assert miss <= 10


def test_repair_recovers_a_gaussian_change():
    """Exact Gaussian mechanism N(m, sg^2) that loses 70% of one effect: the
    repaired median follows the changed one."""
    rng = np.random.default_rng(3)
    n, sg = 20000, 0.3
    x = rng.normal(size=n)
    med, z90 = np.tanh(x), norm.ppf(0.9)
    y = 0.3 * med + sg * rng.normal(size=n)
    sd = np.full(n, sg * z90)
    taus = np.array([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
    q = med[:, None] + sg * norm.ppf(taus)[None]
    C = (med / sd)[:, None]
    dg = EdgeDiagnosis(1).update(norm.cdf((y - med) / sg), C)
    rep = repair_quantiles(dg, q, sd, C)
    assert np.abs(rep[:, 3] - 0.3 * med).max() < 0.03
