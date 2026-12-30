import numpy as np
import torch

from cairn.diagnosis import edge_effects
from cairn.temporal import TemporalCairn, make_windows
from experiments import diagnosis_stress as DS
from experiments import edge_faults as EF

torch.set_num_threads(1)


def test_unit_multipliers_reproduce_system_rollout():
    for kind in DS.KINDS:
        rng_a = np.random.default_rng(11)
        ref = EF.System(kind, rng_a).rollout(60, rng_a)
        rng_b = np.random.default_rng(11)
        out = DS.rollout(EF.System(kind, rng_b), 60, rng_b)
        np.testing.assert_array_equal(out["z"], ref["z"])
        np.testing.assert_array_equal(out["a"], ref["a"])


def test_corrupted_graphs_have_the_right_edges_and_keep_self_edges():
    rng = np.random.default_rng(3)
    S = EF.System("even", rng)
    true = DS.true_parents(S)
    assert sum(len(p) for p in true) == 18
    rng_g = np.random.default_rng(4)
    cases = {"true": (true, 18),
             "add4": (DS.corrupt(true, "add", 4, rng_g), 22),
             "add8": (DS.corrupt(true, "add", 8, rng_g), 26),
             "drop4": (DS.corrupt(true, "drop", 4, rng_g), 14),
             "drop8": (DS.corrupt(true, "drop", 8, rng_g), 10),
             "full": (DS.full_parents(), EF.D * (EF.D - 1 + EF.M))}
    for name, (P, n_edges) in cases.items():
        A, Mk = DS.graph(P)
        assert np.all(np.diag(A[1]) == 1), name
        non_self = int(A[1].sum() - np.trace(A[1]) + Mk.sum())
        assert non_self == n_edges, name
    added = cases["add4"][0]
    assert sum(len(added[i] - true[i]) for i in range(EF.D)) == 4
    assert all(true[i] <= added[i] for i in range(EF.D))
    dropped = cases["drop8"][0]
    assert all(dropped[i] <= true[i] for i in range(EF.D))
    assert sum(len(true[i] - dropped[i]) for i in range(EF.D)) == 8


def test_zero_mask_equals_edge_effects():
    rng = np.random.default_rng(5)
    S = EF.System("interaction", rng)
    tr = make_windows([S.rollout(200, rng) for _ in range(3)], 1)
    ep = make_windows([S.rollout(150, rng)], 1)
    torch.manual_seed(0)
    m = TemporalCairn(EF.D, EF.M, L=1, hidden=16)
    m.set_structure(*DS.graph(DS.true_parents(S)))
    m.fit_mechanisms(tr, steps=30, seed=0)
    cal_xs = m._std_x(tr["x"]).numpy()
    for node in range(EF.D):
        idx, C = edge_effects(m, ep["x"], node)[:2]
        Cz = DS.mask_effects(m, ep["x"], node, idx, cal_xs, np.random.default_rng(0), "zero")
        assert Cz.shape == C.shape
        np.testing.assert_allclose(Cz, C, atol=1e-6)
