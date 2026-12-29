"""Temporal causal world model: lagged + contemporaneous structure with
per-node quantile mechanisms.

Index convention: z is (T+1, d), a is (T, m), a[t] acts on z[t+1].  A window
for target s = z[t+1] (s in [L, T]) has input layout

    x = [z lag0 | z lag1 | ... | z lagL | a lag1 | ... | a lagL]

with z lag l = z[s-l] and a lag l = a[s-l].  Structure results are
A (L+1, d, d) with A[l, j, i] = 1 meaning z^j at lag l -> z^i at lag 0
(l = 0 contemporaneous), and M (L, m, d) with M[l-1, k, i] = 1 meaning action
coordinate k at action lag l acts on node i.

Mechanisms: one MLP per node (vectorised over nodes) mapping the masked,
standardised input to TAUS quantiles of the standardised next value.  Edges
are learned with straight-through Gumbel-sigmoid masks and a sparsity +
NOTEARS-style acyclicity penalty on the contemporaneous part.  Variables in
``diff_vars`` are modelled as increments (integrated / drifting variables).
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import norm

from cairn.quantile import (N_TAUS, TAUS, monotone_quantiles,
                            pit_value, sample_from_quantiles)

_TAUS_CPU = TAUS.clone()


# ---------------------------------------------------------------------- #
# Windows                                                                 #
# ---------------------------------------------------------------------- #

def make_windows(episodes: list[dict], L: int) -> dict:
    """Build supervised windows for targets s = L..T of every episode.

    Returns float32 tensors: "x" (N, d*(L+1)+m*L), "y" (N, d) = z[s],
    "w" (N, d) = 1 - do_mask at the target, "regime" (N,) int64.
    """
    xs, ys, ws, rs = [], [], [], []
    for ep in episodes:
        z = np.asarray(ep["z"], dtype=np.float64)
        a = np.asarray(ep["a"], dtype=np.float64)
        dm = np.asarray(ep["do_mask"], dtype=np.float64)
        T = a.shape[0]
        s = np.arange(L, T + 1)
        if s.size == 0:
            continue
        cols = [z[s - l] for l in range(L + 1)] + \
               [a[s - l] for l in range(1, L + 1)]
        xs.append(np.concatenate(cols, axis=1))
        ys.append(z[s])
        ws.append(1.0 - dm[s - 1])
        rs.append(np.full(s.size, int(ep.get("regime", 0)), dtype=np.int64))
    if not xs:
        raise ValueError("no windows: episodes too short for L")
    return {
        "x": torch.tensor(np.concatenate(xs), dtype=torch.float32),
        "y": torch.tensor(np.concatenate(ys), dtype=torch.float32),
        "w": torch.tensor(np.concatenate(ws), dtype=torch.float32),
        "regime": torch.tensor(np.concatenate(rs), dtype=torch.long),
    }


# ---------------------------------------------------------------------- #
# Helpers                                                                 #
# ---------------------------------------------------------------------- #

def _gumbel_st(logits: torch.Tensor, temp: float) -> torch.Tensor:
    """Binary Gumbel-sigmoid, hard forward value with soft straight-through grad."""
    u = torch.rand_like(logits).clamp(1e-6, 1 - 1e-6)
    noise = torch.log(u) - torch.log1p(-u)
    soft = torch.sigmoid((logits + noise) / temp)
    hard = (soft > 0.5).to(soft.dtype)
    return hard + soft - soft.detach()


def _pinball_per_node(q: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Pinball loss averaged over quantile levels, per sample and node.

    q: (..., d, N_TAUS); y: (..., d) -> (..., d).  (quantile.pinball_loss
    reduces to a scalar, so the per-element form is computed here with the
    same TAUS.)
    """
    taus = _TAUS_CPU.to(q.device)
    diff = y.unsqueeze(-1) - q
    return torch.maximum(taus * diff, (taus - 1.0) * diff).mean(dim=-1)


def _topo_order(A0: np.ndarray) -> list[int]:
    """Kahn topological order of the graph adj[j, i] = 1 (j -> i)."""
    A0 = np.asarray(A0).astype(bool)
    d = A0.shape[0]
    indeg = A0.sum(axis=0).astype(int)
    ready = [i for i in range(d) if indeg[i] == 0]
    order: list[int] = []
    while ready:
        j = ready.pop(0)
        order.append(j)
        for i in np.flatnonzero(A0[j]):
            indeg[i] -= 1
            if indeg[i] == 0:
                ready.append(int(i))
    if len(order) != d:
        raise ValueError("contemporaneous structure is cyclic")
    return order


def _reaches(adj: np.ndarray, src: int, dst: int) -> bool:
    seen = np.zeros(adj.shape[0], dtype=bool)
    stack = [src]
    while stack:
        k = stack.pop()
        if k == dst:
            return True
        if seen[k]:
            continue
        seen[k] = True
        stack.extend(np.flatnonzero(adj[k]).tolist())
    return False


# ---------------------------------------------------------------------- #
# Model                                                                   #
# ---------------------------------------------------------------------- #

class TemporalCairn(nn.Module):
    """Per-node quantile mechanisms with learned lagged/contemporaneous masks."""

    def __init__(self, d: int, m: int, L: int = 1, contemporaneous: bool = False,
                 hidden: int = 48, diff_vars=None, forbid=None):
        super().__init__()
        if L < 1:
            raise ValueError("L must be >= 1")
        self.d, self.m, self.L, self.h = d, m, L, hidden
        self.contemporaneous = bool(contemporaneous)
        self.D = d * (L + 1) + m * L
        self.N_TAUS = N_TAUS

        allow_A = torch.ones(L + 1, d, d, dtype=torch.bool)
        allow_A[0] = self.contemporaneous
        allow_A[0] &= ~torch.eye(d, dtype=torch.bool)
        allow_M = torch.ones(L, m, d, dtype=torch.bool)
        if forbid is not None:
            fA, fM = forbid
            allow_A &= ~torch.as_tensor(np.asarray(fA), dtype=torch.bool)
            allow_M &= ~torch.as_tensor(np.asarray(fM), dtype=torch.bool)

        dv = torch.zeros(d, dtype=torch.bool)
        if diff_vars is not None:
            dv_arr = np.asarray(diff_vars)
            if dv_arr.dtype == bool:
                dv = torch.as_tensor(dv_arr.copy(), dtype=torch.bool)
            else:
                dv[torch.as_tensor(dv_arr.astype(np.int64))] = True
        forced = torch.zeros(L + 1, d, d, dtype=torch.bool)
        forced[1] = torch.diag(dv.to(torch.float32)).to(torch.bool)
        allow_A |= forced  # implied self lag-1 edges of diff variables

        self.register_buffer("allow_A", allow_A)
        self.register_buffer("allow_M", allow_M)
        self.register_buffer("diff", dv)
        self.register_buffer("forced", forced)

        la = torch.zeros(L + 1, d, d)
        la[1] += torch.eye(d) * 3.0
        self.logits_A = nn.Parameter(la)
        self.logits_M = nn.Parameter(torch.zeros(L, m, d))

        self.W1 = nn.Parameter(torch.empty(d, self.D, hidden))
        self.b1 = nn.Parameter(torch.empty(d, hidden))
        self.W2 = nn.Parameter(torch.empty(d, hidden, hidden))
        self.b2 = nn.Parameter(torch.empty(d, hidden))
        self.W3 = nn.Parameter(torch.empty(d, hidden, N_TAUS))
        self.b3 = nn.Parameter(torch.empty(d, N_TAUS))
        self._reinit(None)

        self.register_buffer("mu_x", torch.zeros(self.D))
        self.register_buffer("sd_x", torch.ones(self.D))
        self.register_buffer("mu_y", torch.zeros(d))
        self.register_buffer("sd_y", torch.ones(d))
        self.register_buffer("stats_set", torch.tensor(False))

        self.register_buffer("fixA", torch.zeros(L + 1, d, d))
        self.register_buffer("fixM", torch.zeros(L, m, d))
        self.has_fixed = False

    # ---------------- parameters ---------------- #

    @torch.no_grad()
    def _reinit(self, nodes: torch.Tensor | None,
                generator: torch.Generator | None = None) -> None:
        """Default nn.Linear initialisation (U(-1/sqrt(fan_in), 1/sqrt(fan_in)))
        for the selected nodes only (all nodes if ``nodes`` is None)."""
        sel = (torch.ones(self.d, dtype=torch.bool) if nodes is None
               else nodes)
        h = self.h
        specs = [(self.W1, self.D), (self.b1, self.D), (self.W2, h),
                 (self.b2, h), (self.W3, h), (self.b3, h)]
        for p, fan in specs:
            bound = 1.0 / math.sqrt(fan)
            new = torch.empty_like(p).uniform_(-bound, bound,
                                               generator=generator)
            p[sel] = new[sel]

    def _mech_params(self) -> list[nn.Parameter]:
        return [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]

    # ---------------- structure ---------------- #

    def _finalize(self, A: torch.Tensor, M: torch.Tensor):
        A = A * self.allow_A.to(A.dtype)
        A = torch.where(self.forced, torch.ones_like(A), A)
        M = M * self.allow_M.to(M.dtype)
        return A, M

    def _sample_masks(self, temp: float):
        A = _gumbel_st(self.logits_A, temp)
        M = _gumbel_st(self.logits_M, temp)
        return self._finalize(A, M)

    @torch.no_grad()
    def hard_structure(self) -> tuple[np.ndarray, np.ndarray]:
        """Deterministic structure from logits: lagged edges with prob > 0.5;
        contemporaneous edges added greedily in decreasing prob, skipping
        any edge that would close a cycle."""
        la = self.logits_A.detach().cpu().numpy()
        allow = self.allow_A.cpu().numpy()
        forced = self.forced.cpu().numpy()
        A = ((la > 0) & allow).astype(int)
        A[1] |= forced[1].astype(int)
        P0 = 1.0 / (1.0 + np.exp(-la[0]))
        cand = [(P0[j, i], j, i) for j in range(self.d) for i in range(self.d)
                if allow[0, j, i] and P0[j, i] > 0.5]
        cand.sort(key=lambda t: -t[0])
        A0 = np.zeros((self.d, self.d), dtype=int)
        for _, j, i in cand:
            if not _reaches(A0, i, j):
                A0[j, i] = 1
        A[0] = A0
        M = ((self.logits_M.detach().cpu().numpy() > 0)
             & self.allow_M.cpu().numpy()).astype(int)
        return A, M

    def _eval_masks(self):
        if self.has_fixed:
            return self.fixA, self.fixM
        A, M = self.hard_structure()
        A_t = torch.as_tensor(A, dtype=torch.float32)
        M_t = torch.as_tensor(M, dtype=torch.float32)
        return self._finalize(A_t, M_t)

    @torch.no_grad()
    def set_structure(self, A, M) -> None:
        """Fix masks (used for fitting and prediction)."""
        A = np.asarray(A)
        M = np.asarray(M)
        if A.shape != (self.L + 1, self.d, self.d) or \
                M.shape != (self.L, self.m, self.d):
            raise ValueError("structure shapes do not match the model")
        _topo_order(A[0])  # raises if cyclic
        A_t = torch.as_tensor((A != 0).astype(np.float32))
        M_t = torch.as_tensor((M != 0).astype(np.float32))
        A_f, M_f = self._finalize(A_t, M_t)
        self.fixA.copy_(A_f)
        self.fixM.copy_(M_f)
        self.has_fixed = True

    def structure(self) -> tuple[np.ndarray, np.ndarray]:
        """Currently used (A, M) as int numpy arrays."""
        A, M = self._eval_masks()
        return (A.detach().cpu().numpy().astype(int),
                M.detach().cpu().numpy().astype(int))

    def _mask_in(self, A: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
        """(d, D) per-node input mask in the window layout."""
        d = self.d
        za = A.permute(2, 0, 1).reshape(d, (self.L + 1) * d)
        am = M.permute(2, 0, 1).reshape(d, self.L * self.m)
        return torch.cat([za, am], dim=1)

    # ---------------- features ---------------- #

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        """Raw window -> transformed features (diff variables)."""
        N, d, L = x.shape[0], self.d, self.L
        z = x[:, :(L + 1) * d].reshape(N, L + 1, d)
        a = x[:, (L + 1) * d:]
        z1 = z[:, 1:2, :]
        dv = self.diff.view(1, 1, d)
        lag_is_one = torch.zeros(1, L + 1, 1, dtype=torch.bool)
        lag_is_one[0, 1, 0] = True
        zt = torch.where(dv & ~lag_is_one, z - z1, z)
        zt = torch.where(dv & lag_is_one, torch.zeros_like(zt), zt)
        return torch.cat([zt.reshape(N, (L + 1) * d), a], dim=1)

    def _std_x(self, x: torch.Tensor) -> torch.Tensor:
        return (self._features(x) - self.mu_x) / self.sd_x

    def _target_raw(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        z1 = x[:, self.d:2 * self.d]
        return y - z1 * self.diff.to(y.dtype)

    def _std_y(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return (self._target_raw(x, y) - self.mu_y) / self.sd_y

    @torch.no_grad()
    def _set_stats(self, x: torch.Tensor, y: torch.Tensor) -> None:
        xt = self._features(x)
        sd = xt.std(dim=0)
        self.mu_x.copy_(xt.mean(dim=0))
        self.sd_x.copy_(torch.where(sd < 1e-8, torch.ones_like(sd), sd))
        yt = self._target_raw(x, y)
        sdy = yt.std(dim=0)
        self.mu_y.copy_(yt.mean(dim=0))
        self.sd_y.copy_(torch.where(sdy < 1e-8, torch.ones_like(sdy), sdy))
        self.stats_set.fill_(True)

    # ---------------- forward ---------------- #

    def _mlp(self, xs: torch.Tensor, mask_in: torch.Tensor) -> torch.Tensor:
        """xs (N, D) standardised; mask_in (d, D) -> standardised quantiles (N, d, 7)."""
        # node-major batched matmuls: (d, N, D) @ (d, D, h) -> (d, N, h) ...
        xm = xs.unsqueeze(0) * mask_in.unsqueeze(1)
        h1 = F.silu(torch.baddbmm(self.b1.unsqueeze(1), xm, self.W1))
        h2 = F.silu(torch.baddbmm(self.b2.unsqueeze(1), h1, self.W2))
        raw = torch.baddbmm(self.b3.unsqueeze(1), h2, self.W3)  # (d, N, 7)
        return monotone_quantiles(raw.transpose(0, 1))

    def _to_y_units(self, q_std: torch.Tensor, z1: torch.Tensor) -> torch.Tensor:
        q = q_std * self.sd_y.view(1, -1, 1) + self.mu_y.view(1, -1, 1)
        return q + (self.diff.to(q.dtype) * z1).unsqueeze(-1)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Quantiles of the next state in original units: (N, d, N_TAUS)."""
        A, M = self._eval_masks()
        mask_in = self._mask_in(A, M)
        q_std = self._mlp(self._std_x(x), mask_in)
        return self._to_y_units(q_std, x[:, self.d:2 * self.d])

    @torch.no_grad()
    def pits(self, x: torch.Tensor, y: torch.Tensor,
             generator: torch.Generator | None = None) -> torch.Tensor:
        """Raw randomised PIT values (N, d)."""
        return pit_value(self.predict(x), y, generator=generator)

    # ---------------- training ---------------- #

    def _prep(self, windows: dict):
        x, y, w = windows["x"], windows["y"], windows["w"]
        if not bool(self.stats_set):
            self._set_stats(x, y)
        with torch.no_grad():
            Xs = self._std_x(x)
            Ys = self._std_y(x, y)
        return Xs, Ys, w

    def fit_structure(self, windows: dict, steps: int = 3000, batch: int = 512,
                      lr: float = 2e-3, lr_struct: float = 1e-2,
                      gamma: float = 5e-4, gamma_acyc: float = 0.0,
                      struct_delay: int = 300, seed: int = 0) -> dict:
        """Joint training of mechanisms and structure logits with
        straight-through Gumbel-sigmoid masks (one mask sample per step).

        Loss = mean_batch sum_i w_i * pinball_i (standardised units)
             + gamma * sum(edge probs, excluding self lag-1)
             + gamma_acyc * (trace(expm(P0*P0)) - d),  P0 = sigmoid(contemp. logits).
        Structure logits receive updates only after ``struct_delay`` steps.
        Temperature is annealed linearly 1 -> 0.3.
        """
        torch.manual_seed(seed)
        gen = torch.Generator().manual_seed(seed)
        self.has_fixed = False
        self._set_stats(windows["x"], windows["y"])
        Xs, Ys, w = self._prep(windows)
        N, d = Xs.shape[0], self.d
        opt_m = torch.optim.Adam(self._mech_params(), lr=lr)
        opt_s = torch.optim.Adam([self.logits_A, self.logits_M], lr=lr_struct)
        eye = torch.eye(d, dtype=torch.float32)
        hist = []
        for step in range(steps):
            frac = step / max(steps - 1, 1)
            temp = 1.0 + (0.3 - 1.0) * frac
            idx = torch.randint(N, (batch,), generator=gen)
            A, M = self._sample_masks(temp)
            mask_in = self._mask_in(A, M)
            q = self._mlp(Xs[idx], mask_in)
            pin = _pinball_per_node(q, Ys[idx])
            data = (w[idx] * pin).sum(dim=1).mean()

            PA = torch.sigmoid(self.logits_A) * self.allow_A.to(torch.float32)
            PA = torch.cat([PA[:1], PA[1:2] * (1 - eye), PA[2:]], dim=0)
            PM = torch.sigmoid(self.logits_M) * self.allow_M.to(torch.float32)
            sparse = gamma * (PA.sum() + PM.sum())
            P0 = PA[0]
            hac = torch.trace(torch.linalg.matrix_exp(P0 * P0)) - d
            loss = data + sparse + gamma_acyc * hac

            opt_m.zero_grad(set_to_none=False)
            opt_s.zero_grad(set_to_none=False)
            loss.backward()
            opt_m.step()
            if step >= struct_delay:
                opt_s.step()
            if step % 100 == 0 or step == steps - 1:
                hist.append((step, float(data.detach()), float(sparse.detach()),
                             float(hac.detach())))
        return {"history": hist}

    def fit_mechanisms(self, windows: dict, steps: int = 3000, lr: float = 2e-3,
                       reinit: bool = True, nodes: Iterable[int] | None = None,
                       batch: int = 512, seed: int = 0) -> dict:
        """Fit node mechanisms with the current (fixed or hard) structure.

        Learning rate is cosine-decayed from ``lr`` to 1e-4.  If ``nodes`` is
        given only those nodes' parameters change (their gradients are the
        only nonzero ones and other rows are never touched; reinit also
        affects only the selected nodes).
        """
        torch.manual_seed(seed)
        gen = torch.Generator().manual_seed(seed)
        if not bool(self.stats_set):
            self._set_stats(windows["x"], windows["y"])
        Xs, Ys, w = self._prep(windows)
        A, M = self._eval_masks()
        mask_in = self._mask_in(A, M).detach()
        d = self.d
        sel = torch.zeros(d, dtype=torch.bool)
        if nodes is None:
            sel[:] = True
        else:
            sel[torch.as_tensor(list(nodes), dtype=torch.long)] = True
        if reinit:
            self._reinit(sel, generator=gen)
        params = self._mech_params()
        opt = torch.optim.Adam(params, lr=lr)
        self_f = sel.to(torch.float32)
        N = Xs.shape[0]
        last = None
        for step in range(steps):
            lr_t = 1e-4 + (lr - 1e-4) * 0.5 * (1 + math.cos(math.pi * step / max(steps - 1, 1)))
            for g_ in opt.param_groups:
                g_["lr"] = lr_t
            idx = torch.randint(N, (batch,), generator=gen)
            q = self._mlp(Xs[idx], mask_in)
            pin = _pinball_per_node(q, Ys[idx])
            loss = ((w[idx] * pin) * self_f).sum(dim=1).mean()
            opt.zero_grad(set_to_none=False)
            loss.backward()
            for p in params:
                p.grad[~sel] = 0.0
            opt.step()
            last = float(loss.detach())
        return {"final_loss": last}

    @torch.no_grad()
    def prune(self, windows_val: dict, alpha: float = 0.001, seed: int = 0):
        """Drop active input edges whose permutation does not significantly
        increase the node's pinball loss (paired one-sided z-test on rows
        with w_i = 1).  The self lag-1 edge is never tested.  The resulting
        structure is also installed with set_structure.

        Returns (A, M) numpy int arrays.
        """
        gen = torch.Generator().manual_seed(seed)
        Xs, Ys, w = self._prep(windows_val)
        A, M = self._eval_masks()
        A_new, M_new = A.clone(), M.clone()
        mask_in = self._mask_in(A, M)
        L, d, m = self.L, self.d, self.m
        n_zac = (L + 1) * d
        for i in range(d):
            rows = torch.nonzero(w[:, i] > 0.5).squeeze(1)
            if rows.numel() < 10:
                continue
            Xi, Yi = Xs[rows], Ys[rows, i]
            q0 = self._mlp(Xi, mask_in)[:, i]
            base = _pinball_per_node(q0.unsqueeze(1), Yi.unsqueeze(1))[:, 0]
            for c in torch.nonzero(mask_in[i] > 0.5).squeeze(1).tolist():
                if c == d + i:  # self lag-1 (or implied for diff vars)
                    continue
                perm = torch.randperm(rows.numel(), generator=gen)
                Xp = Xi.clone()
                Xp[:, c] = Xi[perm, c]
                qp = self._mlp(Xp, mask_in)[:, i]
                pl = _pinball_per_node(qp.unsqueeze(1), Yi.unsqueeze(1))[:, 0]
                diff = (pl - base).double().numpy()
                n = diff.size
                sd = diff.std(ddof=1)
                if sd > 0:
                    p = float(norm.sf(diff.mean() / (sd / math.sqrt(n))))
                else:
                    p = 0.0 if diff.mean() > 0 else 1.0
                if p > alpha:
                    if c < n_zac:
                        l, j = divmod(c, d)
                        A_new[l, j, i] = 0
                    else:
                        cc = c - n_zac
                        l, k = divmod(cc, m)
                        M_new[l, k, i] = 0
        self.set_structure(A_new.cpu().numpy(), M_new.cpu().numpy())
        return self.structure()

    # ---------------- rollout ---------------- #

    @torch.no_grad()
    def rollout(self, z_hist, a_hist, actions, n_samples: int,
                do: dict | None = None, inflation=None,
                generator: torch.Generator | None = None) -> torch.Tensor:
        """Ancestral sampling of H steps.

        z_hist (L, d): most recent state last.  a_hist (L-1, m): most recent
        past action last (a[t-1], ..., a[t-L+1]).  actions (H, m): a[t], ...
        Returns (n_samples, H, d).  ``do`` sets nodes at step 0; ``inflation``
        (d,) scales each node's quantile spread around its median.
        """
        L, d, m = self.L, self.d, self.m
        z_hist = torch.as_tensor(np.asarray(z_hist), dtype=torch.float32)
        a_hist = torch.as_tensor(np.asarray(a_hist, dtype=np.float32)).reshape(L - 1, m)
        actions = torch.as_tensor(np.asarray(actions), dtype=torch.float32).reshape(-1, m)
        H, n = actions.shape[0], int(n_samples)
        A, M = self._eval_masks()
        mask_in = self._mask_in(A, M)
        order = _topo_order(A[0].cpu().numpy())
        infl = (torch.ones(d) if inflation is None
                else torch.as_tensor(np.asarray(inflation), dtype=torch.float32))
        a_seq = torch.cat([a_hist, actions], dim=0)  # index L+h-l for lag l
        z_full = [z_hist[k].expand(n, d) for k in range(L)]
        out = []
        for h in range(H):
            znew = torch.zeros(n, d)
            for i in order:
                if h == 0 and do is not None and i in do:
                    znew[:, i] = float(do[i])
                    continue
                lag_z = [z_full[L + h - l] for l in range(1, L + 1)]
                lag_a = [a_seq[L + h - l].expand(n, m) for l in range(1, L + 1)]
                x_raw = torch.cat([znew] + lag_z + lag_a, dim=1)
                xs = self._std_x(x_raw)
                mrow = mask_in[i]
                xm = xs * mrow
                h1 = F.silu(xm @ self.W1[i] + self.b1[i])
                h2 = F.silu(h1 @ self.W2[i] + self.b2[i])
                q_std = monotone_quantiles(h2 @ self.W3[i] + self.b3[i])
                q = q_std * self.sd_y[i] + self.mu_y[i] \
                    + float(self.diff[i]) * x_raw[:, d + i:d + i + 1]
                u = torch.rand(n, generator=generator)
                znew[:, i] = sample_from_quantiles(
                    q, u=u, inflation=float(infl[i]))
            z_full.append(znew)
            out.append(znew)
        if H == 0:
            return torch.zeros(n, 0, d)
        return torch.stack(out, dim=1)


# ---------------------------------------------------------------------- #
# Metrics                                                                 #
# ---------------------------------------------------------------------- #

def _prf(pred: np.ndarray, true: np.ndarray) -> dict:
    pred = pred.astype(bool)
    true = true.astype(bool)
    tp = int((pred & true).sum())
    fp = int((pred & ~true).sum())
    fn = int((~pred & true).sum())
    prec = tp / (tp + fp) if tp + fp > 0 else 0.0
    rec = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "shd": fp + fn,
            "tp": tp, "fp": fp, "fn": fn}


def _pad_lags(arr: np.ndarray, n: int) -> np.ndarray:
    arr = np.asarray(arr).astype(int)
    if arr.shape[0] >= n:
        return arr
    out = np.zeros((n,) + arr.shape[1:], dtype=int)
    out[:arr.shape[0]] = arr
    return out


def structure_metrics(A_hat, M_hat, A_true, M_true) -> dict:
    """Precision / recall / F1 / SHD for lagged (excluding self lag-1),
    contemporaneous, action, and summary (any lag, j -> i with j != i) edges.

    Arrays with fewer lags are zero-padded.  Precision/recall with empty
    denominators are reported as 0.0.
    """
    A_hat = np.asarray(A_hat).astype(int)
    A_true = np.asarray(A_true).astype(int)
    M_hat = np.asarray(M_hat).astype(int)
    M_true = np.asarray(M_true).astype(int)
    nA = max(A_hat.shape[0], A_true.shape[0])
    nM = max(M_hat.shape[0], M_true.shape[0])
    Ah, At = _pad_lags(A_hat, nA), _pad_lags(A_true, nA)
    Mh, Mt = _pad_lags(M_hat, nM), _pad_lags(M_true, nM)
    d = Ah.shape[1]
    eye = np.eye(d, dtype=bool)

    lag_incl = np.ones((nA - 1, d, d), dtype=bool)
    if nA > 1:
        lag_incl[0] = ~eye  # lag-1 self edge excluded
    lagged = _prf(Ah[1:][lag_incl], At[1:][lag_incl])

    cont_incl = ~eye
    contemp = _prf(Ah[0][cont_incl], At[0][cont_incl])

    action = _prf(Mh, Mt)

    sum_h = Ah.any(axis=0) & ~eye
    sum_t = At.any(axis=0) & ~eye
    summary = _prf(sum_h, sum_t)

    return {"lagged": lagged, "contemp": contemp, "action": action,
            "summary": summary}
