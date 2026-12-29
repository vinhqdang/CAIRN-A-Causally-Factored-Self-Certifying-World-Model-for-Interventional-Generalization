"""Recent (2026) structure-discovery baselines for the temporal causal model.

Implemented from the method descriptions in the papers listed below; deviations
from the papers are documented in each function's docstring.

* ``sc3d``      SC3D, Das et al. (arXiv 2602.02830): node-wise MLP preselection
                with group-lasso (stage 1), then masked MLP refinement with a
                spectral-radius acyclicity penalty on the instantaneous block
                (stage 2).
* ``gs_svar``   Zhao et al. (arXiv 2606.03227): linear SVAR whose instantaneous
                matrix is made acyclic by a Gumbel-Sinkhorn permutation
                relaxation; a Hungarian hard permutation is refit afterwards.
* ``dot``       Decoder-only transformer forecaster; edge scores are the mean
                |input x gradient| of each target's prediction with respect to each
                lagged input (variables and actions). Lagged edges only.

Conventions (identical to ``cairn.discovery``):

* ``A[l, j, i] = 1`` iff z^j_{t+1-l} -> z^i_{t+1}; ``l = 0`` is contemporaneous.
  ``A[0]`` is always a DAG.
* ``M[l-1, k, i] = 1`` iff a^k_{t+1-l} -> z^i_{t+1}, ``l = 1..L``. Actions are
  never targets.
* Every method is split into ``<name>_scores(...) -> (S_A, S_M)`` (nonnegative
  score arrays with the same shapes as A and M) and the binarising main function
  ``<name>(episodes, L, contemporaneous, ..., thresh, thresh_a=None)``.
  ``thresh`` applies to state edges (``A``; ``A[0]`` through the greedy DAG
  extraction), ``thresh_a`` to action edges (default: ``thresh``).
* Rows where node i was intervened are excluded from node i's loss.
* Data are standardised per column with the pooled design of ``cairn.discovery``.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from cairn.discovery import _design, _dims, _greedy_dag, _lag_matrix, _reaches, _standardize


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _prep(episodes, L):
    """Return (d, m, Y, X, W): standardised targets (N, d), standardised lagged
    inputs (N, L*d + L*m) in ``_lag_matrix`` order, and the loss weights
    W (N, d) that are 0 where the target node was intervened."""
    d, m = _dims(episodes)
    D = _design(episodes, L)
    Y, _, _ = _standardize(D["Y"])
    X, _, _ = _standardize(_lag_matrix(D))
    W = (~D["DO"]).astype(np.float64)
    return d, m, Y, X, W


def _binarize(S_A, S_M, contemporaneous, thresh, thresh_a=None):
    """Threshold score arrays into binary graphs. A[0] is the greedy DAG on S_A[0]."""
    if thresh_a is None:
        thresh_a = thresh
    A = np.zeros(S_A.shape, dtype=int)
    if contemporaneous:
        A[0] = _greedy_dag(S_A[0], thresh)
    A[1:] = (S_A[1:] > thresh).astype(int)
    M = (S_M > thresh_a).astype(int)
    return A, M


def _is_acyclic(adj):
    d = adj.shape[0]
    for j in range(d):
        for k in np.flatnonzero(adj[j]):
            if _reaches(adj, int(k), j):
                return False
    return True


def _sinkhorn_log(logits, n_iter):
    """Log-domain Sinkhorn normalisation: alternate row and column normalisation."""
    la = logits
    for _ in range(n_iter):
        la = la - torch.logsumexp(la, dim=1, keepdim=True)
        la = la - torch.logsumexp(la, dim=0, keepdim=True)
    return la


def _spectral_radius(B):
    """Spectral radius of a nonnegative (d, d) tensor with a (sub)gradient.

    The value is the Perron root from ``torch.linalg.eig``. The gradient is the
    eigenvalue derivative u^T dB v / (u^T v), with v, u the right and left
    eigenvectors. The result is zero-gradient when the radius is ~0 (acyclic
    graph), where the radius is not differentiable.
    """
    Bd = B.detach().to(torch.float64)
    if float(Bd.abs().sum()) < 1e-12:
        return B.sum() * 0.0
    ev, V = torch.linalg.eig(Bd.to(torch.complex128))
    k = int(torch.argmax(ev.abs()))
    rho = float(ev[k].abs())
    if rho < 1e-10:
        return B.sum() * 0.0
    evT, U = torch.linalg.eig(Bd.T.to(torch.complex128))
    kt = int(torch.argmax(evT.abs()))
    v, u = V[:, k], U[:, kt]
    denom = torch.sum(u.conj() * v)
    G = ((u.conj()[:, None] * v[None, :]) / denom).real.to(B.dtype)
    # value equals rho; gradient equals G
    return rho + ((B * G).sum() - (B.detach() * G).sum())


# ---------------------------------------------------------------------------
# SC3D (Das et al., arXiv 2602.02830)
# ---------------------------------------------------------------------------

def _sc3d_eta(d):
    if d <= 6:
        return 0.5
    if d <= 20:
        return 0.65
    return 0.8


def sc3d_scores(episodes, L, contemporaneous, lam1=0.15, alpha=0.02, beta=0.001,
                lam2c=0.05, gamma_max=1.0, s_inst=2, hidden=16, obs_var=0.1,
                ridge=1e-2, s1_rel=0.01, lr1=1e-2, steps1=400, lr2=1.25e-3,
                steps2=2500, check_every=25, tau_edge=0.01, seed=0, return_info=False):
    """SC3D scores: S_A (L+1, d, d), S_M (L, m, d), nonnegative group norms.

    Stage 1 (preselection). One MLP per target node, batched over nodes. Inputs are
    the lagged states and actions (``_lag_matrix`` order) and, if
    ``contemporaneous``, the other contemporaneous states (the node's own
    contemporaneous state is masked out). Loss = Gaussian NLL with fixed variance
    ``obs_var`` (mean over valid rows) + ``lam1`` * sum of input-group norms (one
    group per input variable: the norm of its first-layer column over hidden units)
    + ``ridge`` * ||W2||^2. Adam, full batch. Groups with norm below
    ``s1_rel`` * (largest group norm of that node) are masked out.

    Stage 2 (refinement). Same networks restricted to the stage-1 masks, loss =
    NLL + alpha * sum |lagged group norms| + beta * |B|_1 + gamma * rho(B)
    + lam2c * |B o B^T|_1, where B[j, i] is the group norm of contemporaneous
    state j in node i's network. gamma ramps linearly from 0 to ``gamma_max`` over the
    first half of the steps and is frozen once the greedy DAG extracted from B (edges
    with B > tau_edge) is acyclic and keeps at least floor(eta(d) * s_inst * d) edges.

    Deviations (documented): the lagged penalty applies to action groups as well as
    state groups; the acyclicity penalty uses the (nonnegative) group-norm matrix, so
    its spectral radius is the Perron root; the scale-degeneracy guard is a ridge on
    the output layer (W2) only.
    """
    d, m, Y, X, W = _prep(episodes, L)
    n_lag = L * d + L * m
    G = n_lag + (d if contemporaneous else 0)
    Xin = X if not contemporaneous else np.concatenate([X, Y], axis=1)
    Min = np.ones((d, G))
    if contemporaneous:
        Min[np.arange(d), n_lag + np.arange(d)] = 0.0   # no self-loop at lag 0

    g = torch.Generator().manual_seed(seed)
    dt = torch.float64
    Xt = torch.tensor(Xin, dtype=dt)
    Yt = torch.tensor(Y.T, dtype=dt)            # (d, n)
    Wt = torch.tensor(W.T, dtype=dt)            # (d, n)
    cnt = Wt.sum(dim=1).clamp_min(1.0)
    W1 = ((2 * torch.rand(d, hidden, G, generator=g, dtype=dt) - 1) / math.sqrt(G)).requires_grad_()
    b1 = torch.zeros(d, hidden, dtype=dt, requires_grad=True)
    W2 = (torch.randn(d, hidden, generator=g, dtype=dt) / math.sqrt(hidden)).requires_grad_()
    b2 = torch.zeros(d, dtype=dt, requires_grad=True)

    def fwd(Mask):
        W1e = W1 * torch.tensor(Mask, dtype=dt)[:, None, :]
        pre = torch.einsum("ng,dhg->dnh", Xt, W1e) + b1[:, None, :]
        out = torch.einsum("dnh,dh->dn", torch.tanh(pre), W2) + b2[:, None]
        return out, W1e

    def nll(out):
        return (0.5 / obs_var) * ((((out - Yt) ** 2) * Wt).sum(dim=1) / cnt).sum()

    def gnorm(W1e):
        return torch.sqrt((W1e ** 2).sum(dim=1) + 1e-12)          # (d, G)

    # ---- stage 1
    opt = torch.optim.Adam([W1, b1, W2, b2], lr=lr1)
    for _ in range(steps1):
        opt.zero_grad()
        out, W1e = fwd(Min)
        loss = nll(out) + lam1 * gnorm(W1e).sum() + ridge * (W2 ** 2).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        gn1 = gnorm(fwd(Min)[1]).numpy()
    gmax = (gn1 * Min).max(axis=1, keepdims=True)
    keep = ((gn1 > s1_rel * gmax) & (Min > 0)).astype(np.float64)

    # ---- stage 2
    E_min = int(math.floor(_sc3d_eta(d) * s_inst * d))
    opt = torch.optim.Adam([W1, b1, W2, b2], lr=lr2)
    frozen, gamma_frozen, freeze_step = False, None, None
    gamma_ramp = max(1, steps2 // 2)
    cont = slice(n_lag, n_lag + d)
    for step in range(steps2):
        gam = gamma_frozen if frozen else gamma_max * min(1.0, step / gamma_ramp)
        opt.zero_grad()
        out, W1e = fwd(keep)
        gn = gnorm(W1e)
        pen_alpha = alpha * gn[:, :n_lag].sum()
        if contemporaneous:
            Bm = gn[:, cont].T                                         # (src j, tgt i)
            pen_B = beta * Bm.sum() + gam * _spectral_radius(Bm) + lam2c * (Bm * Bm.T).sum()
        else:
            Bm = None
            pen_B = 0.0
        loss = nll(out) + pen_alpha + pen_B
        loss.backward()
        opt.step()
        if contemporaneous and not frozen and step % check_every == 0:
            B = Bm.detach().numpy()
            raw = B > tau_edge
            ext = _greedy_dag(B, tau_edge)
            if _is_acyclic(raw) and int(ext.sum()) >= E_min:
                frozen, gamma_frozen, freeze_step = True, gam, step

    with torch.no_grad():
        gn = np.where(keep > 0, gnorm(fwd(keep)[1]).numpy(), 0.0)
    S_A = np.zeros((L + 1, d, d))
    S_M = np.zeros((L, m, d))
    for l in range(1, L + 1):
        S_A[l] = gn[:, (l - 1) * d: l * d].T                          # [src, tgt]
        S_M[l - 1] = gn[:, L * d + (l - 1) * m: L * d + l * m].T       # [act, tgt]
    if contemporaneous:
        S_A[0] = gn[:, cont].T
    np.fill_diagonal(S_A[0], 0.0)
    info = {"freeze_step": freeze_step, "gamma": float(gamma_frozen) if frozen else gamma_max,
            "E_min": E_min, "stage1_kept": int(keep.sum()), "gn1": gn1, "keep": keep, "gn2": gn}
    if return_info:
        return S_A, S_M, info
    return S_A, S_M


def sc3d(episodes, L, contemporaneous, thresh=0.01, thresh_a=None, return_info=False, **kw):
    """SC3D graph: ``sc3d_scores`` binarised by ``thresh`` (state) / ``thresh_a`` (action)."""
    res = sc3d_scores(episodes, L, contemporaneous, return_info=return_info, **kw)
    S_A, S_M = res[0], res[1]
    A, M = _binarize(S_A, S_M, contemporaneous, thresh, thresh_a)
    if return_info:
        return A, M, res[2]
    return A, M


# ---------------------------------------------------------------------------
# GS-SVAR (Zhao et al., arXiv 2606.03227)
# ---------------------------------------------------------------------------

def _gs_b0(B0, P):
    """Acyclic instantaneous matrix: B0~ = P^T tril(P B0 P^T, -1) P."""
    return P.T @ torch.tril(P @ B0 @ P.T, -1) @ P


def _gs_pred(Y, Zl, Al, B0t, Bl, Cl):
    pred = Y @ B0t.T if B0t is not None else torch.zeros_like(Y)
    for l in range(Bl.shape[0]):
        pred = pred + Zl[:, l] @ Bl[l].T + Al[:, l] @ Cl[l].T
    return pred


def _early_stop_loop(params, loss_fn, lr, steps, check=100, patience=10, min_rel=1e-5):
    opt = torch.optim.Adam(params, lr=lr)
    best, best_state, bad = float("inf"), None, 0
    for step in range(steps):
        opt.zero_grad()
        loss = loss_fn(step)
        loss.backward()
        opt.step()
        if step % check == check - 1:
            val = float(loss.detach())
            if val < best * (1 - min_rel):
                best = val
                best_state = [p.detach().clone() for p in params]
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break
    if best_state is not None:
        with torch.no_grad():
            for p, s in zip(params, best_state):
                p.copy_(s)


def gs_svar_scores(episodes, L, contemporaneous, lam0=1e-3, lam_lag=1e-3, lr=2e-3,
                   steps=6000, refit_steps=3000, n_sinkhorn=20, tau=0.01, tau_start=None,
                   seed=0, return_info=False):
    """GS-SVAR scores: |coef| arrays S_A (L+1, d, d) and S_M (L, m, d) (unpruned).

    Model: x_t = B0~ x_t + sum_l B_l x_{t-l} + sum_l C_l a_{t-l}. Loss = mean squared
    residual over valid rows + lam0 |B0~|_1 + lam_lag sum_l(|B_l|_1 + |C_l|_1).
    B0~ = P^T tril(P B0 P^T, -1) P with P = Sinkhorn((Lambda + Gumbel) / tau) (20
    log-domain iterations). Gumbel noise is drawn per step during training.

    tau: final temperature (0.01 as in the paper). ``tau_start`` (None = fixed at tau):
    if set, tau anneals geometrically from tau_start to tau over the first half of the
    training steps. This is a documented deviation for the case of vanishing gradients.

    After training, the hard permutation is the Hungarian assignment to the
    noise-free soft permutation Sinkhorn(Lambda / tau). B0 is then refit with that
    permutation fixed (Adam, early stopping) and the coefficients are returned as
    absolute values. The contemporaneous block is absent when ``contemporaneous`` is
    False (S_A[0] = 0).
    """
    from scipy.optimize import linear_sum_assignment

    d, m, Y, X, W = _prep(episodes, L)
    N0 = Y.shape[0]
    dt = torch.float64
    torch.manual_seed(seed)
    Yt = torch.tensor(Y, dtype=dt)
    Zl = torch.tensor(X[:, : L * d].reshape(N0, L, d), dtype=dt)
    Al = torch.tensor(X[:, L * d:].reshape(N0, L, m), dtype=dt)
    Wn = torch.tensor(W, dtype=dt)
    N = Yt.shape[0]

    Lam = (0.01 * torch.randn(d, d, dtype=dt)).requires_grad_()
    B0 = (0.01 * torch.randn(d, d, dtype=dt)).requires_grad_() if contemporaneous else None
    Bl = (0.01 * torch.randn(L, d, d, dtype=dt)).requires_grad_()
    Cl = (0.01 * torch.randn(L, d, m, dtype=dt)).requires_grad_()
    diag_mask = torch.ones(d, d, dtype=dt) - torch.eye(d, dtype=dt)

    def loss_fn(B0_, Bl_, Cl_, P):
        B0t = _gs_b0(B0_ * diag_mask, P) if B0_ is not None else None
        pred = _gs_pred(Yt, Zl, Al, B0t, Bl_, Cl_)
        fit = (((Yt - pred) ** 2) * Wn).sum() / N
        reg = lam_lag * (Bl_.abs().sum() + Cl_.abs().sum())
        if B0t is not None:
            reg = reg + lam0 * B0t.abs().sum()
        return fit + reg

    tau_end = float(tau)
    T_an = max(1, steps // 2)

    def tau_at(step):
        if tau_start is None:
            return tau_end
        return float(tau_start) * (tau_end / float(tau_start)) ** min(1.0, step / T_an)

    if contemporaneous:
        def step_loss(step):
            t = tau_at(step)
            gum = -torch.log(-torch.log(torch.rand(d, d, dtype=dt).clamp(1e-12, 1 - 1e-12)))
            P = torch.exp(_sinkhorn_log((Lam + gum) / t, n_sinkhorn))
            return loss_fn(B0, Bl, Cl, P)

        _early_stop_loop([Lam, B0, Bl, Cl], step_loss, lr, steps)
        with torch.no_grad():
            P_soft = torch.exp(_sinkhorn_log(Lam / tau_end, n_sinkhorn)).numpy()
        r, c = linear_sum_assignment(-P_soft)
        Ph = torch.zeros(d, d, dtype=dt)
        Ph[torch.tensor(r), torch.tensor(c)] = 1.0
        # refit B0 under the fixed hard permutation
        def refit_loss(step):
            return loss_fn(B0, Bl, Cl, Ph)
        _early_stop_loop([B0, Bl, Cl], refit_loss, lr, refit_steps)
        with torch.no_grad():
            B0t = _gs_b0(B0 * diag_mask, Ph).numpy()
    else:
        def step_loss(step):
            return loss_fn(None, Bl, Cl, None)
        _early_stop_loop([Bl, Cl], step_loss, lr, steps)
        B0t = None

    with torch.no_grad():
        Bl_np = Bl.numpy()
        Cl_np = Cl.numpy()
    S_A = np.zeros((L + 1, d, d))
    S_M = np.zeros((L, m, d))
    if B0t is not None:
        S_A[0] = np.abs(B0t).T                       # [src, tgt]
    S_A[1:] = np.abs(Bl_np).transpose(0, 2, 1)       # [l, src, tgt]
    S_M[:] = np.abs(Cl_np).transpose(0, 2, 1)        # [l, act, tgt]
    if contemporaneous:
        np.fill_diagonal(S_A[0], 0.0)
    info = {"tau_final": tau_end, "contemp_perm": None}
    if return_info:
        return S_A, S_M, info
    return S_A, S_M


def gs_svar(episodes, L, contemporaneous, thresh=0.01, thresh_a=None, return_info=False, **kw):
    """GS-SVAR graph. ``thresh`` = 0.01 is the paper's pruning level |coef| < 0.01."""
    res = gs_svar_scores(episodes, L, contemporaneous, return_info=return_info, **kw)
    A, M = _binarize(res[0], res[1], contemporaneous, thresh, thresh_a)
    if return_info:
        return A, M, res[2]
    return A, M


# ---------------------------------------------------------------------------
# DOT: decoder-only transformer forecaster (attribution scores)
# ---------------------------------------------------------------------------

class _DOTNet(nn.Module):
    """Causal decoder over the lagged input tokens (oldest first), with one query
    token per target node appended at the end. Queries attend to all input tokens
    and to themselves only."""

    def __init__(self, n_var, L, d_targets, d_model=32, n_layers=2, n_heads=4):
        super().__init__()
        self.n_var, self.L, self.d_targets = n_var, L, d_targets
        self.val = nn.Linear(1, d_model)
        self.var_emb = nn.Embedding(n_var, d_model)
        self.lag_emb = nn.Embedding(L, d_model)
        self.query = nn.Parameter(0.02 * torch.randn(d_targets, d_model))
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=2 * d_model,
                                           dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, 1)
        self.register_buffer("mask", self._build_mask(n_var * L, d_targets))

    @staticmethod
    def _build_mask(T_in, Q):
        """Additive mask (T_in+Q, T_in+Q): inputs are causal and cannot see queries;
        each query sees all inputs and only itself among the queries."""
        T = T_in + Q
        blocked = torch.zeros(T, T, dtype=torch.bool)
        blocked[:T_in, :T_in] = torch.triu(torch.ones(T_in, T_in, dtype=torch.bool), diagonal=1)
        blocked[:T_in, T_in:] = True
        blocked[T_in:, T_in:] = ~torch.eye(Q, dtype=torch.bool)
        return torch.zeros(T, T).masked_fill(blocked, float("-inf"))

    def forward(self, V):
        """V: (B, T_in) scalar inputs in token order. Returns (B, d_targets) predictions."""
        B, T_in = V.shape
        tok = torch.arange(T_in, device=V.device)
        var_idx = tok % self.n_var
        lag_idx = self.L - 1 - tok // self.n_var       # token block p -> lag L - p
        h_in = self.val(V.unsqueeze(-1)) + self.var_emb(var_idx)[None] + self.lag_emb(lag_idx)[None]
        q = self.query[None].expand(B, -1, -1)
        h = self.enc(torch.cat([h_in, q], dim=1), mask=self.mask)
        return self.head(h[:, T_in:]).squeeze(-1)


def dot_scores(episodes, L, contemporaneous=False, d_model=32, n_layers=2, steps=600,
               batch=128, lr=3e-3, seed=0, return_info=False):
    """DOT scores: per-target normalised attributions.

    Input tokens are the lagged states and actions (one per variable and lag, scalar value
    embedded with variable and lag embeddings). Target i's prediction is differentiated
    with respect to every input token; the score of (variable, lag) -> i is the mean over
    samples of |input * gradient|, normalised so that each target's scores sum to one.
    Returns S_A (L+1, d, d) with S_A[0] = 0 (lagged only, as granger_lasso) and
    S_M (L, m, d). ``contemporaneous`` must be False; it is accepted for interface
    uniformity and raises if True.
    """
    if contemporaneous:
        raise ValueError("dot models lagged effects only (contemporaneous must be False)")
    d, m, Ys, X, Wn = _prep(episodes, L)
    N0 = Ys.shape[0]
    n_var = d + m
    Zs = X[:, : L * d].reshape(N0, L, d)
    As = X[:, L * d:].reshape(N0, L, m)
    V = np.concatenate([Zs, As], axis=2)                 # (N, L, d+m), position p -> lag l = p+1
    V = V[:, ::-1, :].reshape(N0, L * n_var)             # oldest first: block p -> lag L - p
    W = torch.tensor(Wn, dtype=torch.float32)
    Yt = torch.tensor(Ys, dtype=torch.float32)
    Vt = torch.tensor(V, dtype=torch.float32)
    torch.manual_seed(seed)
    net = _DOTNet(n_var, L, d, d_model=d_model, n_layers=n_layers)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    N = Vt.shape[0]
    for _ in range(steps):
        idx = torch.randint(0, N, (min(batch, N),), generator=gen)
        pred = net(Vt[idx])
        loss = (((pred - Yt[idx]) ** 2) * W[idx]).sum() / W[idx].sum().clamp_min(1.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    tot = np.zeros((n_var * L, d))
    Vg = Vt.clone().requires_grad_(True)
    pred = net(Vg)
    for i in range(d):
        g_i = torch.autograd.grad(pred[:, i].sum(), Vg, retain_graph=True)[0]
        tot[:, i] = (Vt * g_i).abs().mean(dim=0).detach().numpy()
    # tot rows: token position p (block of n_var) -> lag l = L - p
    by_lag = tot.reshape(L, n_var, d)[::-1]               # by_lag[l-1] for lag l
    # normalise per target over all inputs
    per_t = by_lag.sum(axis=(0, 1))
    by_lag = by_lag / np.maximum(per_t[None, None, :], 1e-12)
    S_A = np.zeros((L + 1, d, d))
    S_A[1:] = by_lag[:, :d, :]                            # [l, src, tgt]
    S_M = by_lag[:, d:, :].copy()                         # [l, act, tgt]
    info = {"final_loss": float(loss.detach())}
    if return_info:
        return S_A, S_M, info
    return S_A, S_M


def dot(episodes, L, contemporaneous=False, rule="threshold", k=2, thresh=None, thresh_a=None,
        return_info=False, **kw):
    """DOT graph from normalised attributions.

    rule="threshold": keep a score when it exceeds ``thresh`` (default 1/(L*p) with
    p = d + m input variables: the uniform share of the normalised score).
    rule="topk": keep the ``k`` largest scores per target, taken jointly over state and
    action inputs. ``thresh_a`` is used only for the threshold rule.
    """
    res = dot_scores(episodes, L, contemporaneous, return_info=return_info, **kw)
    S_A, S_M = res[0], res[1]
    d = S_A.shape[1]
    m = S_M.shape[1]
    p = d + m
    if thresh is None:
        thresh = 1.0 / (L * p)
    if rule == "threshold":
        A, M = _binarize(S_A, S_M, False, thresh, thresh_a)
    elif rule == "topk":
        A = np.zeros(S_A.shape, dtype=int)
        M = np.zeros(S_M.shape, dtype=int)
        for i in range(d):
            scores = np.concatenate([S_A[1:, :, i].ravel(), S_M[:, :, i].ravel()])
            if k <= 0:
                continue
            top = np.argsort(-scores)[:k]
            n_s = S_A[1:, :, i].size
            for idx in top:
                if scores[idx] <= 0:
                    continue
                if idx < n_s:
                    l, j = divmod(idx, d)
                    A[l + 1, j, i] = 1
                else:
                    idx2 = idx - n_s
                    l, kk = divmod(idx2, m)
                    M[l, kk, i] = 1
    else:
        raise ValueError("rule must be 'threshold' or 'topk'")
    if return_info:
        return A, M, res[2]
    return A, M


__all__ = ["sc3d", "sc3d_scores", "gs_svar", "gs_svar_scores", "dot", "dot_scores"]
