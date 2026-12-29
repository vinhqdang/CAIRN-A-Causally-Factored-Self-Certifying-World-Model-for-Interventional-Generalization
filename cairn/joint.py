"""Monolithic counterpart of :class:`TemporalCairn`: one shared network.

A single two-hidden-layer SiLU network maps all standardised lagged states and
actions (no within-step inputs) to the d * N_TAUS quantiles of every node.
There are no per-node networks and no learned or per-node input masks: the
full lagged structure is installed in the constructor, so predict, pits and
the diagnostics of the parent class work unchanged.  Standardisation,
differenced variables, the monotone quantile head and the PIT are inherited.
Learning uses the parent's loss, optimiser, cosine schedule and seeding.

Structure learning and rollouts are not defined for a shared network; they
raise NotImplementedError.

:class:`SharedModel` is the ablation with the structure kept: one shared
network whose input is the node's masked inputs (as in TemporalCairn) plus a
one-hot of the node, so the installed structure decides what each node sees.

    from cairn.joint import JointModel
    m = JointModel(d, m_act, L=1, diff_vars=dv)
    m.fit_mechanisms(windows, steps=3000, seed=0)
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cairn.quantile import N_TAUS, monotone_quantiles
from cairn.temporal import TemporalCairn, _pinball_per_node


def _fit_shared(model, windows: dict, steps: int, lr: float, reinit: bool,
                batch: int, seed: int, mask_in) -> dict:
    """Training loop of JointModel and SharedModel: the parent's loss, Adam,
    cosine schedule and seeding.  ``mask_in`` (d, D) is passed to the model's
    _mlp (None for JointModel, which has no masks)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    if not bool(model.stats_set):
        model._set_stats(windows["x"], windows["y"])
    Xs, Ys, w = model._prep(windows)
    if reinit:
        model._reinit_joint(gen)
    params = model._mech_params()
    opt = torch.optim.Adam(params, lr=lr)
    N = Xs.shape[0]
    last = None
    for step in range(steps):
        lr_t = 1e-4 + (lr - 1e-4) * 0.5 * (1 + math.cos(math.pi * step / max(steps - 1, 1)))
        for g_ in opt.param_groups:
            g_["lr"] = lr_t
        idx = torch.randint(N, (batch,), generator=gen)
        q = model._mlp(Xs[idx], mask_in)
        pin = _pinball_per_node(q, Ys[idx])
        loss = (w[idx] * pin).sum(dim=1).mean()
        opt.zero_grad(set_to_none=False)
        loss.backward()
        opt.step()
        last = float(loss.detach())
    return {"final_loss": last}


class JointModel(TemporalCairn):
    """One shared MLP for all nodes; the within-step block of the input is
    ignored, so every node sees only the lagged states and actions."""

    def __init__(self, d: int, m: int, L: int = 1, hidden: int = 256,
                 diff_vars=None):
        super().__init__(d, m, L=L, contemporaneous=False, hidden=hidden,
                         diff_vars=diff_vars)
        # Drop the per-node networks of the parent; only the joint ones remain.
        for name in ("W1", "b1", "W2", "b2", "W3", "b3"):
            delattr(self, name)
        h = self.h
        self.JW1 = nn.Parameter(torch.empty(self.D, h))
        self.Jb1 = nn.Parameter(torch.empty(h))
        self.JW2 = nn.Parameter(torch.empty(h, h))
        self.Jb2 = nn.Parameter(torch.empty(h))
        self.JW3 = nn.Parameter(torch.empty(h, d * N_TAUS))
        self.Jb3 = nn.Parameter(torch.empty(d * N_TAUS))
        self._reinit_joint(None)
        # Full lagged structure, no contemporaneous edges.
        A = np.ones((L + 1, d, d), dtype=int)
        A[0] = 0
        self.set_structure(A, np.ones((L, m, d), dtype=int))

    # ---------------- parameters ---------------- #

    @torch.no_grad()
    def _reinit_joint(self, generator: torch.Generator | None) -> None:
        """Default nn.Linear initialisation of the shared network."""
        h = self.h
        specs = [(self.JW1, self.D), (self.Jb1, self.D), (self.JW2, h),
                 (self.Jb2, h), (self.JW3, h), (self.Jb3, h)]
        for p, fan in specs:
            bound = 1.0 / math.sqrt(fan)
            p.copy_(torch.empty_like(p).uniform_(-bound, bound,
                                                 generator=generator))

    def _mech_params(self) -> list[nn.Parameter]:
        return [self.JW1, self.Jb1, self.JW2, self.Jb2, self.JW3, self.Jb3]

    # ---------------- forward ---------------- #

    def _mlp(self, xs: torch.Tensor, mask_in=None) -> torch.Tensor:
        """xs (N, D) standardised -> standardised quantiles (N, d, N_TAUS).
        The first d inputs (lag-0 states) are set to zero; mask_in is unused."""
        N = xs.shape[0]
        x = torch.cat([torch.zeros_like(xs[:, :self.d]), xs[:, self.d:]], dim=1)
        h1 = F.silu(x @ self.JW1 + self.Jb1)
        h2 = F.silu(h1 @ self.JW2 + self.Jb2)
        raw = (h2 @ self.JW3 + self.Jb3).view(N, self.d, N_TAUS)
        return monotone_quantiles(raw)

    # ---------------- training ---------------- #

    def fit_mechanisms(self, windows: dict, steps: int = 3000, lr: float = 2e-3,
                       reinit: bool = True, nodes=None, batch: int = 512,
                       seed: int = 0) -> dict:
        """Same loss, optimiser, cosine schedule and seeding as the parent.
        ``reinit`` re-draws the shared parameters from ``seed``; with
        ``reinit=False`` training continues from the present parameters."""
        if nodes is not None:
            raise NotImplementedError(
                "JointModel has one shared network; nodes cannot be selected")
        return _fit_shared(self, windows, steps, lr, reinit, batch, seed, None)

    def fit_structure(self, *args, **kw):
        raise NotImplementedError("JointModel has no structure to learn")

    def prune(self, *args, **kw):
        raise NotImplementedError("JointModel has no per-node inputs to prune")

    def rollout(self, *args, **kw):
        raise NotImplementedError("rollout is not implemented for JointModel")


class SharedModel(TemporalCairn):
    """One shared MLP for all nodes, conditioned on the node.

    The input of node i is its D standardised window inputs, multiplied by the
    installed mask row i as in TemporalCairn, concatenated with a one-hot of i.
    The first layer's one-hot block is a per-node bias, so it is added as a
    (d, h) table.  The structure is installed with set_structure and not learned.
    """

    def __init__(self, d: int, m: int, L: int = 1, hidden: int = 256,
                 diff_vars=None, contemporaneous: bool = True, forbid=None):
        super().__init__(d, m, L=L, contemporaneous=contemporaneous,
                         hidden=hidden, diff_vars=diff_vars, forbid=forbid)
        for name in ("W1", "b1", "W2", "b2", "W3", "b3"):
            delattr(self, name)
        h = self.h
        self.SW1 = nn.Parameter(torch.empty(self.D + d, h))
        self.Sb1 = nn.Parameter(torch.empty(h))
        self.SW2 = nn.Parameter(torch.empty(h, h))
        self.Sb2 = nn.Parameter(torch.empty(h))
        self.SW3 = nn.Parameter(torch.empty(h, N_TAUS))
        self.Sb3 = nn.Parameter(torch.empty(N_TAUS))
        self._reinit_joint(None)

    # ---------------- parameters ---------------- #

    @torch.no_grad()
    def _reinit_joint(self, generator: torch.Generator | None) -> None:
        """Default nn.Linear initialisation of the shared network."""
        h = self.h
        specs = [(self.SW1, self.D + self.d), (self.Sb1, self.D + self.d),
                 (self.SW2, h), (self.Sb2, h), (self.SW3, h), (self.Sb3, h)]
        for p, fan in specs:
            bound = 1.0 / math.sqrt(fan)
            p.copy_(torch.empty_like(p).uniform_(-bound, bound,
                                                 generator=generator))

    def _mech_params(self) -> list[nn.Parameter]:
        return [self.SW1, self.Sb1, self.SW2, self.Sb2, self.SW3, self.Sb3]

    # ---------------- forward ---------------- #

    def _mlp(self, xs: torch.Tensor, mask_in: torch.Tensor) -> torch.Tensor:
        """xs (N, D) standardised; mask_in (d, D) -> standardised quantiles (N, d, N_TAUS)."""
        xm = xs.unsqueeze(1) * mask_in.unsqueeze(0)  # (N, d, D), masked as the parent
        h1 = F.silu(xm @ self.SW1[:self.D] + self.SW1[self.D:] + self.Sb1)
        h2 = F.silu(h1 @ self.SW2 + self.Sb2)
        raw = h2 @ self.SW3 + self.Sb3
        return monotone_quantiles(raw)

    # ---------------- training ---------------- #

    def fit_mechanisms(self, windows: dict, steps: int = 3000, lr: float = 2e-3,
                       reinit: bool = True, nodes=None, batch: int = 512,
                       seed: int = 0) -> dict:
        """Same loss, optimiser, cosine schedule and seeding as the parent,
        with the installed hard structure as the mask."""
        if nodes is not None:
            raise NotImplementedError(
                "SharedModel has one shared network; nodes cannot be selected")
        A, M = self._eval_masks()
        mask_in = self._mask_in(A, M).detach()
        return _fit_shared(self, windows, steps, lr, reinit, batch, seed, mask_in)

    def fit_structure(self, *args, **kw):
        raise NotImplementedError("SharedModel has no structure to learn")

    def prune(self, *args, **kw):
        raise NotImplementedError("SharedModel has no per-node inputs to prune")

    def rollout(self, *args, **kw):
        raise NotImplementedError("rollout is not implemented for SharedModel")
