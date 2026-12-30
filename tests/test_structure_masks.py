import json

import numpy as np
import pytest

from cairn.temporal import TemporalCairn
from experiments import halfcheetah
from experiments.halfcheetah import D, DIFF, M, physical_order
from experiments.structure_ablation import merge_extra, own_within, oneway_forbid


def _allowed_within(forbid):
    m = TemporalCairn(D, M, L=1, contemporaneous=True, diff_vars=DIFF, hidden=4,
                      forbid=forbid)
    return m.allow_A[0].numpy()


def test_physical_order_allows_only_velocity_to_position():
    expect = np.zeros((D, D), bool)
    expect[8:, :8] = True
    assert np.array_equal(_allowed_within(physical_order()), expect)


def test_own_edges_are_single_velocity_to_position_edges():
    A0 = own_within()
    assert A0.shape == (D, D) and A0.dtype == bool
    expect = np.zeros((D, D), bool)
    for i in range(8):
        expect[i + 9, i] = True
    assert np.array_equal(A0, expect)
    assert np.all(_allowed_within(physical_order())[A0])


def test_oneway_forbids_only_position_to_velocity():
    fA, fM = oneway_forbid()
    assert fA.shape == (2, D, D) and fM.shape == (1, M, D)
    assert not fA[1].any() and not fM.any()
    expect = ~np.eye(D, dtype=bool)
    expect[:8, 8:] = False
    allowed = _allowed_within(oneway_forbid())
    assert np.array_equal(allowed, expect)
    assert allowed[9, 0] and allowed[10, 9] and allowed[0, 1] and not allowed[0, 9]


def test_free_allows_every_within_step_edge_except_self():
    assert np.array_equal(_allowed_within(None), ~np.eye(D, dtype=bool))


def test_build_default_forbid_is_physical_order(monkeypatch):
    seen = []

    class Fake:
        def __init__(self, *a, **kw):
            seen.append(kw["forbid"])

        def fit_structure(self, *a, **kw):
            pass

        def hard_structure(self):
            return np.zeros((2, D, D), int), np.zeros((1, M, D), int)

        def set_structure(self, *a):
            pass

        def prune(self, *a, **kw):
            pass

        def fit_mechanisms(self, *a, **kw):
            pass

    monkeypatch.setattr(halfcheetah, "TemporalCairn", Fake)
    halfcheetah.build(True, None, None, 0, 1)
    halfcheetah.build(False, None, None, 0, 1)
    halfcheetah.build(True, None, None, 0, 1, forbid=None)
    halfcheetah.build(True, None, None, 0, 1, forbid=oneway_forbid())
    assert np.array_equal(seen[0][0], physical_order()[0])
    assert np.array_equal(seen[0][1], physical_order()[1])
    assert seen[1] is None
    assert seen[2] is None
    assert np.array_equal(seen[3][0], oneway_forbid()[0])


def _stored(path, tgt=(9,)):
    streams = [{"fault": None, "gain": None, "tgt": [], "det": {"cairn_band": {"fp": 0}},
                "chain": None},
               {"fault": 2, "gain": 0.3, "tgt": list(tgt), "det": {}, "chain": None}]
    path.write_text(json.dumps({"seed": 7, "steps": 10, "streams": streams,
                                "models": {"cairn": {"val": [0.1]}}}))


def _res(tgt=(9,)):
    streams = [{"fault": None, "gain": None, "tgt": [], "det": {"own_band": {"fp": 1}}},
               {"fault": 2, "gain": 0.3, "tgt": list(tgt),
                "det": {"own_band": {"fp": 0}}}]
    return {"seed": 7, "steps": 10, "streams": streams,
            "models": {"own": {"val": [0.2], "band": {"width": 1.0}}}}


def test_merge_extra_writes_det_and_models_only(tmp_path):
    p = tmp_path / "hc.json"
    _stored(p)
    merged = merge_extra(str(p), _res())
    out = json.loads(p.read_text())
    assert out["streams"][0]["det"] == {"cairn_band": {"fp": 0}, "own_band": {"fp": 1}}
    assert out["streams"][1]["det"] == {"own_band": {"fp": 0}}
    assert out["streams"][1]["chain"] is None
    assert out["models"]["cairn"] == {"val": [0.1]}
    assert out["models"]["own"]["band"] == {"width": 1.0}
    assert merged == out


def test_merge_extra_refuses_on_mismatch_and_writes_nothing(tmp_path):
    p = tmp_path / "hc.json"
    _stored(p)
    before = p.read_bytes()
    with pytest.raises(SystemExit) as e:
        merge_extra(str(p), _res(tgt=(10,)))
    assert isinstance(e.value.code, str)
    assert p.read_bytes() == before
