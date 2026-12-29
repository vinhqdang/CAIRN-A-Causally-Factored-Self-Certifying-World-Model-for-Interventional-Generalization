"""Shared scoring of localization detectors.

Every detector gives a path (T, d) of a statistic divided by its own alarm
threshold, so an alarm is a crossing of 1.  The same rules apply to all:

* an alarm before the change is a false alarm, never a detection;
* besides its own calibrated threshold, each detector is also scored with the
  threshold rescaled so that at most ``rate`` of the gates on unshifted
  streams alarm.  That rescaling uses test labels, so it is an oracle that
  favours detectors with poor calibration.
"""

from __future__ import annotations

import numpy as np


def alarms(P, c, n_pre):
    """First crossing relative to the change; nan if there is none."""
    hit = np.asarray(P) >= c
    return np.where(hit.any(0), hit.argmax(0) - float(n_pre), np.nan)


def score(P, c, n_pre, shifted):
    al = alarms(P, c, n_pre)
    d, T = len(al), set(shifted)
    pre = {i for i in range(d) if al[i] < 0}
    post = {i for i in range(d) if al[i] >= 0}
    tp = len(post & T)
    fp = len(pre) + len(post - T)
    out = {"alarm": [None if np.isnan(x) else int(x) for x in al],
           "shifted": sorted(T), "tp": tp, "fp": fp, "fn": len(T) - tp,
           "pre": len(pre),
           "f1": 2 * tp / (tp + fp + len(T)) if T else None}
    if T:
        # Threshold-free: is the largest statistic on a shifted gate?
        out["top1"] = bool(int(np.argmax(np.max(P[n_pre:], 0))) in T)
    return out


def matched_scale(null_paths, rate=0.05):
    """Smallest threshold multiple whose alarm rate on null gates <= rate."""
    m = np.sort(np.concatenate([np.max(P, 0) for P in null_paths]))[::-1]
    return float(np.nextafter(m[int(np.floor(rate * len(m)))], np.inf))


def nominal_scale(paths, rate=0.05):
    """Threshold multiple that lets at most ``rate`` of the gates alarm on
    nominal streams kept apart from the test streams; never below 1.  This is
    for sequential tests the rule by which the tolerance is chosen for CAIRN:
    one number per system and no test labels."""
    return max(1.0, matched_scale(paths, rate))


def aggregate(rows, d):
    """rows: list of score() dicts for one detector over all streams."""
    sh = [r for r in rows if r["shifted"]]
    nu = [r for r in rows if not r["shifted"]]
    dl = [np.inf if r["alarm"][i] is None or r["alarm"][i] < 0
          else r["alarm"][i] for r in sh for i in r["shifted"]]
    return {"f1": float(np.mean([r["f1"] for r in sh])),
            "recall": float(np.mean(np.isfinite(dl))),
            "delay": float(np.median(dl)),
            "top1": float(np.mean([r["top1"] for r in sh])),
            "null_rate": sum(r["fp"] for r in nu) / max(d * len(nu), 1),
            "healthy_rate": sum(
                a is not None for r in rows for i, a in enumerate(r["alarm"])
                if i not in r["shifted"])
            / sum(d - len(r["shifted"]) for r in rows),
            "pre_alarms": sum(r["pre"] for r in rows)}
