import numpy as np
import torch
from scipy import stats
from scipy.stats import norm

import json

import pytest

from cairn.diagnosis import EdgeDiagnosis, edge_effects
from cairn.temporal import TemporalCairn, make_windows
from experiments.diagnosis_eval import (attribute, gain_closed, gain_log_evidence,
                                        gain_repair_quantiles, gain_shifts,
                                        group_log_evidence, hermite, merge_attribution,
                                        partial_f, pinball, regressors, repair_curve)

torch.set_num_threads(1)


def test_group_evidence_k1_matches_edge_diagnosis():
    rng = np.random.default_rng(0)
    u = rng.uniform(0.01, 0.99, 300)
    x = rng.normal(size=300)
    ref = EdgeDiagnosis(1).update(u, x).log_evidence[0]
    y = norm.ppf(np.clip(u, 1e-4, 1 - 1e-4))
    assert np.isclose(group_log_evidence(y, x), ref, rtol=1e-9, atol=1e-9)
    assert np.isclose(group_log_evidence(y, -x), ref, rtol=1e-9, atol=1e-9)


def test_group_evidence_prefers_quadratic_group():
    rng = np.random.default_rng(1)
    x1, x2 = rng.normal(size=(2, 400))
    y = hermite(x1)[:, 1] + 0.3 * rng.normal(size=400)
    quad1 = group_log_evidence(y, hermite(x1)[:, 1])
    quad2 = group_log_evidence(y, hermite(x2)[:, 1])
    lin1 = group_log_evidence(y, x1)
    assert quad1 > quad2 + 5
    assert quad1 > lin1 + 5


def test_partial_f_matches_direct_computation():
    rng = np.random.default_rng(2)
    n = 80
    g1, g2 = rng.normal(size=(n, 1)), rng.normal(size=(n, 2))
    y = 0.5 * g1[:, 0] + 0.8 * g2[:, 1] + rng.normal(size=n)
    lp = partial_f(y, [g1, g2])

    def rss(X):
        b = np.linalg.solve(X.T @ X, X.T @ y)
        return float(np.sum((y - X @ b) ** 2))

    one = np.ones((n, 1))
    full = np.c_[one, g1, g2]
    rf = rss(full)
    for k, cols in enumerate([(one, g2), (one, g1)]):
        red = np.concatenate(cols, axis=1)
        df1, df2 = 1 if k == 0 else 2, n - 4
        F = ((rss(red) - rf) / df1) / (rf / df2)
        assert np.isclose(lp[k], stats.f.logsf(F, df1, df2), rtol=1e-8)
    assert lp[0] < np.log(0.01) and lp[1] < np.log(0.01)


def test_partial_f_duplicated_column():
    rng = np.random.default_rng(3)
    n = 120
    g = rng.normal(size=(n, 1))
    h = rng.normal(size=(n, 1))
    y = g[:, 0] + 0.5 * h[:, 0] + rng.normal(size=n)
    lp = partial_f(y, [g, g.copy(), h])
    # dropping either copy leaves the other: no numerator df, log p = 0
    assert lp[0] == 0.0 and lp[1] == 0.0
    # dropping h: reduced fit on [1, g]; full column space [1, g, h]
    X = np.c_[np.ones(n), g]
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    rss_r = np.sum((y - X @ b) ** 2)
    Xf = np.c_[X, h]
    bf = np.linalg.lstsq(Xf, y, rcond=None)[0]
    rss_f = np.sum((y - Xf @ bf) ** 2)
    F = (rss_r - rss_f) / 1 / (rss_f / (n - 3))
    assert np.isclose(lp[2], stats.f.logsf(F, 1, n - 3), rtol=1e-8)


def test_partial_f_residual_df_guard():
    rng = np.random.default_rng(4)
    y = rng.normal(size=5)
    lp = partial_f(y, [rng.normal(size=(5, 3)), rng.normal(size=(5, 3))])
    assert np.all(lp == 0.0)


def _roll(rng, T):
    D = 3
    z = np.zeros((T + 1, D))
    z[0] = rng.normal(0, 0.5, D)
    a = rng.normal(0, 1, (T, 1))
    for t in range(T):
        z[t + 1, 0] = 0.5 * z[t, 0] + 0.8 * np.tanh(a[t, 0]) + 0.2 * rng.normal()
        z[t + 1, 1] = 0.4 * z[t, 1] + 1.2 * np.tanh(1.5 * z[t, 0]) + 0.2 * rng.normal()
        z[t + 1, 2] = 0.5 * z[t, 2] + 0.8 * np.tanh(z[t, 0]) + 0.2 * rng.normal()
    return dict(z=z, a=a, do_mask=np.zeros((T, D)), regime=0)


def test_attribute_keeps_old_keys_and_values():
    torch.manual_seed(0)
    tr = make_windows([_roll(np.random.default_rng(1), 300) for _ in range(10)], 1)
    model = TemporalCairn(3, 1, L=1, hidden=16)
    A = np.zeros((2, 3, 3), dtype=int)
    Mk = np.zeros((1, 1, 3), dtype=int)
    for i in range(3):
        A[1, i, i] = 1
    A[1, 0, 1] = 1  # z0 at lag 1 -> node 1
    model.set_structure(A, Mk)
    model.fit_mechanisms(tr, steps=300, seed=0)
    w = make_windows([_roll(np.random.default_rng(2), 400)], 1)
    u = model.pits(w["x"], w["y"], torch.Generator().manual_seed(0)).numpy()[:, 1]
    rows = attribute(model, w["x"], u, 1, true_input=3)
    assert rows, "node 1 has an edge, so rows are expected"
    old = {"n", "J", "present", "cut", "cut_covered", "cut_size",
           "linear", "linear_covered", "linear_size", "ols", "gain_covered", "gain_size"}
    new = {"quad", "poly", "pairs", "gam", "gain"}
    for r in rows:
        assert set(r) == old | new | {"mix", "mix_covered", "mix_size"}
        assert all(isinstance(r[k], bool) for k in new | {"cut", "linear", "ols"})
    # the old statistics are unchanged: recompute cut directly
    idx, C, X, _, _ = regressors(model, w["x"], 1)
    n = rows[0]["n"]
    dg = EdgeDiagnosis(len(idx)).update(u[:n], C[:n])
    assert rows[0]["cut"] == (idx[dg.best] == 3)


def _nig_numeric(r):
    """log p(r) under b | s^2 ~ N(0, s^2), r = b + s e, e ~ N(0, 1)^n, and
    s^2 ~ InvGamma(2, 2), by quadrature over s^2 (no closed form used)."""
    from scipy.integrate import quad
    n = r.size
    q = float(r @ r) - float(r.sum()) ** 2 / (n + 1)  # r' (I + 11')^-1 r

    def integrand(s2):
        log_lik = (-0.5 * n * np.log(2 * np.pi * s2) - 0.5 * np.log(n + 1)
                   - q / (2 * s2))
        log_prior = np.log(4.0) - 3.0 * np.log(s2) - 2.0 / s2
        return np.exp(log_lik + log_prior)

    val, _ = quad(integrand, 0.0, np.inf, epsabs=0.0, epsrel=1e-10, limit=500)
    return float(np.log(val))


def test_gain_evidence_matches_direct_intercept_model():
    rng = np.random.default_rng(5)
    n = 60
    y = rng.normal(0.3, 1.0, n)
    D = rng.normal(0.0, 0.5, (n, 1, 1))
    got = gain_log_evidence(y, D)[0]
    r = y - D[:, 0, 0]
    # intercept-only regression of y - D, then the correction to N(0, 1) of y
    ref = group_log_evidence(r, np.zeros((n, 0))) + 0.5 * (y @ y - r @ r)
    assert np.isclose(got, ref, rtol=1e-10, atol=1e-10)
    # the same evidence by quadrature over s^2 (the constant 0.5 sum y^2 is
    # the N(0, 1) density of y, the (2 pi)^(n/2) factor is its normaliser)
    quad_ref = _nig_numeric(r) + 0.5 * n * np.log(2 * np.pi) + 0.5 * (y @ y)
    assert np.isclose(got, quad_ref, rtol=1e-6)


def _fitted_chain(steps=800, seed=0):
    """d = 3: node 1 depends nonlinearly on z0 and z2 (lag 1) and on itself."""
    def roll(rng, T, fault=None):
        z = np.zeros((T + 1, 3))
        z[0] = rng.normal(0, 0.5, 3)
        for t in range(T):
            z[t + 1, 0] = 0.5 * z[t, 0] + 0.3 * rng.normal()
            z[t + 1, 2] = 0.6 * z[t, 2] + 0.2 * rng.normal()
            x = z[t].copy()
            if fault is not None:
                x[fault] *= 0.3  # the weakened parent: its value is scaled
            z[t + 1, 1] = (0.4 * z[t, 1] + 1.2 * np.tanh(1.5 * x[0]) * np.cos(x[2])
                           + 0.2 * rng.normal())
        return dict(z=z, a=np.zeros((T, 1)), do_mask=np.zeros((T, 3)), regime=0)

    tr = make_windows([roll(np.random.default_rng(1), 300) for _ in range(10)], 1)
    model = TemporalCairn(3, 1, L=1, hidden=32)
    A = np.zeros((2, 3, 3), dtype=int)
    for i in range(3):
        A[1, i, i] = 1
    A[1, 0, 1] = 1
    A[1, 2, 1] = 1
    model.set_structure(A, np.zeros((1, 1, 3), dtype=int))
    model.fit_mechanisms(tr, steps=steps, seed=seed)
    return model, roll


def test_gain_shifts_vanish_at_unit_gain():
    model, roll = _fitted_chain()
    x = make_windows([roll(np.random.default_rng(2), 300)], 1)["x"]
    idx = regressors(model, x, 1)[0]
    assert len(idx) == 3  # self, z0 and z2 at lag 1
    zero = gain_shifts(model, x, 1, idx, gains=(1.0,))
    assert zero.shape == (len(x), len(idx), 2)
    assert np.allclose(zero, 0.0, atol=1e-6)
    assert np.abs(gain_shifts(model, x, 1, idx, gains=(0.3,))).max() > 1e-3


def test_gain_identifies_the_weakened_parent():
    model, roll = _fitted_chain()
    for fault, true_input in ((0, 3), (2, 5)):  # flat index of z0 / z2 at lag 1
        w = make_windows([roll(np.random.default_rng(100 + fault), 500, fault)], 1)
        u = model.pits(w["x"], w["y"], torch.Generator().manual_seed(0)).numpy()[:, 1]
        rows = attribute(model, w["x"], u, 1, true_input=true_input)
        assert rows
        for r in rows:
            assert isinstance(r["gain"], bool)
        assert all(r["gain"] for r in rows if r["n"] >= 100), \
            [(r["n"], r["gain"]) for r in rows]
        assert all(r["gain_covered"] for r in rows if r["n"] >= 100), \
            [(r["n"], r["gain_size"]) for r in rows]
        assert all(1 <= r["gain_size"] <= 3 for r in rows)


def test_gain_closed_is_the_maximised_likelihood_on_a_grid():
    rng = np.random.default_rng(6)
    n = 40
    y = rng.normal(0.2, 1.1, n)
    D = rng.normal(0.0, 0.4, (n, 1, 1))
    le, lm, b, s = gain_closed(y, D)
    R = y - D[:, 0, 0]

    def loglik(bb, ss):
        # log density of y under N(D + bb, ss^2) relative to N(0, 1)
        z = (R - bb) / ss
        return float(-n * np.log(ss) - 0.5 * np.sum(z * z) + 0.5 * (y @ y))

    grid = [loglik(bb, ss) for bb in np.linspace(-0.6, 0.6, 61)
            for ss in np.exp(np.linspace(np.log(0.05), np.log(3.0), 61))]
    assert lm[0, 0] >= max(grid) - 1e-9
    assert np.isclose(lm[0, 0], loglik(R.mean(), R.std()), rtol=1e-10, atol=1e-10)
    assert np.isclose(b[0, 0], R.sum() / (n + 1), rtol=1e-12)
    bn = 2.0 + 0.5 * (np.sum(R ** 2) - R.sum() ** 2 / (n + 1))
    assert np.isclose(s[0, 0], np.sqrt(bn / (2.0 + n / 2 - 1)), rtol=1e-12)
    assert np.isclose(gain_log_evidence(y, D)[0], le[0, 0], rtol=1e-12)


def _weakened_chain(seed, T, fault=0):
    model, roll = _fitted_chain()
    fit = make_windows([roll(np.random.default_rng(seed), T, fault)], 1)
    u = model.pits(fit["x"], fit["y"], torch.Generator().manual_seed(0)).numpy()[:, 1]
    return model, roll, fit, u


def test_gain_repair_lowers_held_out_loss_against_stale():
    model, roll, fit, u = _weakened_chain(300, 500)
    ev = make_windows([roll(np.random.default_rng(301), 1000, 0)], 1)
    idx = regressors(model, fit["x"], 1)[0]
    ye = model._std_y(ev["x"], ev["y"])[:, 1]
    stale = pinball(edge_effects(model, ev["x"], 1)[2], ye)
    repaired = pinball(gain_repair_quantiles(model, fit["x"], u, ev["x"], 1, idx), ye)
    assert repaired < stale, (repaired, stale)


def test_repair_curve_gain_key_lowers_loss_against_stale():
    model, roll, fit, u = _weakened_chain(302, 500)
    ev = make_windows([roll(np.random.default_rng(303), 1000, 0)], 1)
    curve = repair_curve(model, fit, ev, u, 1, seed=0, buffers=(100, 200, 400),
                         refit=False)
    assert curve["n"] == [100, 200, 400]
    assert all(g < curve["stale"] for g in curve["gain"]), (curve["gain"], curve["stale"])


def test_repair_curve_without_refit_matches_on_shared_keys():
    model, roll, fit, u = _weakened_chain(400, 300)
    ev = make_windows([roll(np.random.default_rng(401), 300, 0)], 1)
    full = repair_curve(model, fit, ev, u, 1, seed=0, buffers=(50, 100), refit=True)
    lite = repair_curve(model, fit, ev, u, 1, seed=0, buffers=(50, 100), refit=False)
    assert set(lite) == {"stale", "n", "cut", "linear", "noedge", "gain"}
    assert set(full) == set(lite) | {"refit", "select", "chose_refit"}
    for k in lite:
        assert lite[k] == full[k], k


def _rows(keys_attr, keys_rep):
    att = {"node": 1, "edge": 0, "n": 50, "J": 2, "present": True, "cut": True,
           "cut_covered": True, "cut_size": 1}
    rep = {"stale": 0.5, "n": [50, 100], "cut": [0.4, 0.3], "linear": [0.4, 0.3],
           "noedge": [0.5, 0.5]}
    return att, rep


def _write(path, obj):
    path.write_text(json.dumps(obj))


def test_merge_writes_gain_and_keeps_refit_keys(tmp_path):
    p = tmp_path / "stored.json"
    att, rep = _rows(None, None)
    stored = {"precision": 1.0, "recall": 0.5, "attribution": [dict(att)],
              "repair": [dict(rep, refit=[0.2, 0.2], select=[0.2, 0.2],
                              chose_refit=[True, True])]}
    _write(p, stored)
    new_att = dict(att, gain=True, gain_covered=True, gain_size=2)
    res = {"precision": 1.0, "recall": 0.5, "attribution": [new_att],
           "repair": [dict(rep, gain=[0.35, 0.25])]}
    merge_attribution(str(p), res, new_keys=("gain", "gain_covered", "gain_size"))
    out = json.loads(p.read_text())
    assert out["attribution"][0]["gain_covered"] is True
    assert out["attribution"][0]["gain_size"] == 2
    row = out["repair"][0]
    assert row["gain"] == [0.35, 0.25]
    assert row["refit"] == [0.2, 0.2] and row["chose_refit"] == [True, True]
    assert row["cut"] == [0.4, 0.3]


def test_merge_refuses_on_repair_mismatch_and_writes_nothing(tmp_path):
    p = tmp_path / "stored.json"
    att, rep = _rows(None, None)
    _write(p, {"precision": 1.0, "recall": 0.5, "attribution": [dict(att)],
               "repair": [dict(rep, refit=[0.2, 0.2])]})
    before = p.read_bytes()
    new_att = dict(att, gain=True, gain_covered=True, gain_size=2)
    res = {"precision": 1.0, "recall": 0.5, "attribution": [new_att],
           "repair": [dict(rep, cut=[0.4, 0.31], gain=[0.35, 0.25])]}
    with pytest.raises(SystemExit) as e:
        merge_attribution(str(p), res, new_keys=("gain", "gain_covered", "gain_size"))
    assert isinstance(e.value.code, str)
    assert p.read_bytes() == before


def test_merge_refuses_on_attribution_mismatch_and_writes_nothing(tmp_path):
    p = tmp_path / "stored.json"
    att, rep = _rows(None, None)
    _write(p, {"precision": 1.0, "recall": 0.5, "attribution": [dict(att)],
               "repair": [dict(rep)]})
    before = p.read_bytes()
    res = {"precision": 1.0, "recall": 0.5,
           "attribution": [dict(att, cut=False, gain=True, gain_covered=True,
                                gain_size=1)],
           "repair": [dict(rep, gain=[0.35, 0.25])]}
    with pytest.raises(SystemExit):
        merge_attribution(str(p), res, new_keys=("gain", "gain_covered", "gain_size"))
    assert p.read_bytes() == before


def test_merge_without_repair_rows(tmp_path):
    p = tmp_path / "stored.json"
    att, _ = _rows(None, None)
    _write(p, {"precision": 1.0, "recall": 0.5, "attribution": [dict(att)], "repair": []})
    res = {"precision": 1.0, "recall": 0.5,
           "attribution": [dict(att, gain=False, gain_covered=False, gain_size=0)],
           "repair": []}
    merge_attribution(str(p), res, new_keys=("gain", "gain_covered", "gain_size"))
    out = json.loads(p.read_text())
    assert out["attribution"][0]["gain_size"] == 0 and out["repair"] == []
