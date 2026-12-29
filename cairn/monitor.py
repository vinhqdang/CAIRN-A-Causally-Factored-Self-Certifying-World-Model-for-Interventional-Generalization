"""Deployment monitoring of a fitted :class:`TemporalCairn`: recalibrated
PITs and age-mixture gates in one object."""

from __future__ import annotations

import numpy as np
import torch

from cairn.egate_mixture import run_gate


class Monitor:
    """``calibration`` holds transitions that were not used for fitting."""

    def __init__(self, model, calibration: dict, seed: int = 0):
        self.model = model
        self.gen = torch.Generator().manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.sorted = np.sort(self._raw(calibration), axis=0)

    def _raw(self, w):
        return self.model.pits(w["x"], w["y"], self.gen).numpy()

    def pits(self, w) -> np.ndarray:
        """Randomized ranks of new PITs among the calibration PITs."""
        u = self._raw(w)
        r = np.stack([np.searchsorted(self.sorted[:, i], u[:, i])
                      for i in range(u.shape[1])], 1)
        n = len(self.sorted)
        return ((r + self.rng.random(u.shape)) / (n + 1)).clip(1e-6, 1 - 1e-6)

    def gate(self, w, eps: float, delta: float = 0.05,
             kind: str = "mixture") -> dict:
        """Run fresh gates along the stream ``w``."""
        return run_gate(self.pits(w), kind, delta=delta, eps=eps)
