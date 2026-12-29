"""Causal Chambers wind tunnel (Gamella, Peters and Buehlmann, 2025).

Real recordings from a physical device with a validated causal graph.  The
``regime_jumps_single`` / ``regime_jumps_multi`` experiments contain 32
regimes of 10,000 steps each; in every regime a known subset of hidden
hardware parameters (hatch position, tachometer resolution, barometer
oversampling, reference voltages) is changed.  Those parameters are *not*
given to any model here, so each regime is an unannounced shift of the
mechanisms that are children of the manipulated parameter in the
ground-truth graph.

Data: CC BY 4.0, downloaded on first use and verified by MD5.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
import zipfile

import numpy as np

URL = ("https://causalchamber.s3.eu-central-1.amazonaws.com/"
       "downloadables/wt_walks_v1.zip")
MD5 = "19bb4e92cbe0b8dff49299b9b509ac36"
REGIME_LEN = 10_000

STATE = ["rpm_in", "rpm_out", "current_in", "current_out",
         "pressure_upwind", "pressure_downwind", "pressure_ambient",
         "pressure_intake", "mic", "signal_1", "signal_2"]
ACTION = ["load_in", "load_out", "pot_1", "pot_2"]
# Barometers follow the slowly drifting atmospheric pressure.
DRIFTING = ["pressure_upwind", "pressure_downwind", "pressure_ambient",
            "pressure_intake"]

# Hidden parameter -> measured variables it acts on, and actuator ->
# measured variables, both from the published ground-truth graph.
PARAM_CHILDREN = {
    "hatch": ["rpm_in", "rpm_out", "pressure_upwind", "pressure_downwind",
              "pressure_intake", "mic"],
    "res_in": ["rpm_in"], "res_out": ["rpm_out"],
    "osr_upwind": ["pressure_upwind"], "osr_downwind": ["pressure_downwind"],
    "osr_ambient": ["pressure_ambient"], "osr_intake": ["pressure_intake"],
    "v_in": ["current_in"], "v_out": ["current_out"],
    "v_1": ["signal_1"], "v_2": ["signal_2"],
}
_FANS = ["rpm_in", "rpm_out", "current_in", "current_out",
         "pressure_upwind", "pressure_downwind", "pressure_intake", "mic"]
ACTION_CHILDREN = {"load_in": _FANS, "load_out": _FANS,
                   "pot_1": ["mic", "signal_1", "signal_2"],
                   "pot_2": ["signal_2"]}


def action_graph() -> np.ndarray:
    """(m, d) ground-truth actuator-to-variable matrix."""
    return np.array([[int(s in ACTION_CHILDREN[a]) for s in STATE]
                     for a in ACTION])


def _root(root: str | None) -> str:
    return root or os.environ.get("CAIRN_DATA") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")


def download(root: str | None = None) -> str:
    root = _root(root)
    os.makedirs(root, exist_ok=True)
    path = os.path.join(root, "wt_walks_v1.zip")
    if not os.path.exists(path):
        urllib.request.urlretrieve(URL, path + ".part")
        os.replace(path + ".part", path)
    with open(path, "rb") as f:
        digest = hashlib.md5(f.read()).hexdigest()
    if digest != MD5:
        raise RuntimeError(f"checksum mismatch for {path}: {digest}")
    return path


def load(kind: str = "single", root: str | None = None) -> list[dict]:
    """Regimes of ``regime_jumps_<kind>`` as episode dicts.

    ``z`` has shape (T+1, 11) and ``a`` (T, 4) with a[t] the actuator
    setting in force when z[t+1] was measured.  ``targets`` lists the hidden
    parameters that differ from their reference value and ``shifted`` the
    affected variable indices.  Targets are read from the recorded parameter
    columns, not from a side file.
    """
    import pandas as pd
    cache = os.path.join(_root(root), f"wt_{kind}.npz")
    params = list(PARAM_CHILDREN)
    if os.path.exists(cache):
        c = np.load(cache)
        z, a, p, flag = c["z"], c["a"], c["p"], c["flag"]
    else:
        with zipfile.ZipFile(download(root)) as zf:
            with zf.open(f"wt_walks_v1/regime_jumps_{kind}.csv") as f:
                df = pd.read_csv(f, usecols=STATE + ACTION + params
                                 + ["flag"])
        z, a = df[STATE].to_numpy(float), df[ACTION].to_numpy(float)
        p, flag = df[params].to_numpy(float), df["flag"].to_numpy(int)
        np.savez_compressed(cache, z=z, a=a, p=p, flag=flag)
    out = []
    for r in np.unique(flag):
        ix = np.flatnonzero(flag == r)
        assert np.all(np.diff(ix) == 1)
        changed = [n for k, n in enumerate(params)
                   if p[ix[-1], k] != p[0, k]]
        nodes = sorted({STATE.index(s) for n in changed
                        for s in PARAM_CHILDREN[n]})
        T = len(ix) - 1
        out.append({"z": z[ix], "a": a[ix[1:]],
                    "do_mask": np.zeros((T, len(STATE))),
                    "regime": int(r), "targets": changed, "shifted": nodes})
    return out
