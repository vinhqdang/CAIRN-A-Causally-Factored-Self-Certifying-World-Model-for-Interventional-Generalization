import json

import pytest

from experiments.structure_ablation import merge_chain, stored_diffs


def test_identical_and_extra_keys_pass():
    old = {"chain": {"gate": 1, "rows": [{"n": 50, "cut": True}]}}
    new = {"chain": {"gate": 1, "rows": [{"n": 50, "cut": True, "grad": False}]}}
    assert stored_diffs(old, new) == []


def test_changed_missing_and_retyped_values_are_reported():
    old = {"rows": [{"n": 50, "cut": True, "size": 2}]}
    assert stored_diffs(old, {"rows": [{"n": 50, "cut": False, "size": 2}]}) == ["/rows/0/cut"]
    assert stored_diffs(old, {"rows": [{"n": 50, "size": 2}]}) == ["/rows/0/cut"]
    assert stored_diffs(old, {"rows": [{"n": 50, "cut": 1, "size": 2}]}) == ["/rows/0/cut"]
    assert stored_diffs({"a": None}, {"a": 0}) == ["/a"]
    assert stored_diffs({"a": [1, 2]}, {"a": [1]}) == ["/a"]
    assert stored_diffs({"a": {"b": 1}}, {"a": None}) == ["/a"]


def test_nan_matches_nan():
    assert stored_diffs({"x": float("nan")}, {"x": float("nan")}) == []


def _stored(path, chain):
    streams = [{"fault": None, "gain": None, "tgt": [], "det": {"k": 1}, "chain": None},
               {"fault": 2, "gain": 0.3, "tgt": [9], "det": {"k": 2}, "chain": chain}]
    path.write_text(json.dumps({"seed": 6, "steps": 10, "streams": streams,
                                "models": {"cairn": {"val": [0.1]}}}))


def _res(chain, tgt=(9,)):
    streams = [{"fault": None, "gain": None, "tgt": [], "det": {}, "chain": None},
               {"fault": 2, "gain": 0.3, "tgt": list(tgt), "det": {},
                "chain": chain}]
    return {"seed": 6, "steps": 10, "streams": streams, "models": {}}


def test_merge_chain_replaces_only_chain(tmp_path):
    p = tmp_path / "hc.json"
    old_chain = {"gate": 0, "alarm": 5, "rows": [{"n": 50, "cut": True}]}
    _stored(p, old_chain)
    new_chain = {"gate": 0, "alarm": 5, "rows": [{"n": 50, "cut": True, "grad": True}]}
    merge_chain(str(p), _res(new_chain))
    out = json.loads(p.read_text())
    assert out["streams"][1]["chain"] == new_chain
    assert out["streams"][1]["det"] == {"k": 2}
    assert out["streams"][0]["chain"] is None
    assert out["models"] == {"cairn": {"val": [0.1]}}


@pytest.mark.parametrize("chain, tgt", [
    ({"gate": 0, "alarm": 6, "rows": [{"n": 50, "cut": True}]}, (9,)),
    ({"gate": 0, "alarm": 5, "rows": [{"n": 50, "cut": True}]}, (8,)),
])
def test_merge_chain_writes_nothing_on_difference(tmp_path, chain, tgt):
    p = tmp_path / "hc.json"
    _stored(p, {"gate": 0, "alarm": 5, "rows": [{"n": 50, "cut": True}]})
    before = p.read_text()
    with pytest.raises(SystemExit):
        merge_chain(str(p), _res(chain, tgt))
    assert p.read_text() == before
