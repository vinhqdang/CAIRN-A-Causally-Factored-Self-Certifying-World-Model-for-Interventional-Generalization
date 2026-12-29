"""Adapters for code published by the authors of two baselines.

The repositories carry no licence that allows redistribution here, so they
are not part of this project.  Clone them and point CAIRN_EXTERNAL at the
folder that holds both:

    git clone https://github.com/shaersh/cctm            (commit a9feb79)
    git clone https://github.com/DMIRLAB-Group/idol      (commit 1a997f0)

``ConditionalCTM`` is Shaer et al. (arXiv:2602.13848) and ``IDOL`` is Li et
al. (ICLR 2025).  Hyperparameters are those of the published scripts except
where a class says otherwise.
"""

from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import torch

from cairn.representation import PCABaseline, _mcc_perm

EXT = os.environ.get("CAIRN_EXTERNAL", os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..",
    "external"))


def _use(*path):
    p = os.path.abspath(os.path.join(EXT, *path))
    if not os.path.isdir(p):
        raise FileNotFoundError(f"{p} not found, see {__file__}")
    if p not in sys.path:
        sys.path.append(p)


def conditional_ctm(ref, stream, ci_delta=0.1, D=0.5, C=0.05, smooth=1e-6):
    """log wealth (T, d) of the authors' CondCTM, one test per column.
    Defaults are the settings of the authors' synthetic experiments."""
    _use("cctm")
    from cond_ctm import CondCTM
    out = np.empty(np.shape(stream))
    for j in range(out.shape[1]):
        t = CondCTM(ci_delta, ref[:, j], D=D, C=C, smooth_param=smooth)
        # Same function as theirs, by binary search instead of a full scan.
        s = np.sort(ref[:, j])
        t.cal_ecdf = lambda x, s=s: np.searchsorted(s, x, "right") / len(s)
        out[:, j] = np.cumsum(np.log([t.step(float(x))[0]
                                      for x in stream[:, j]]))
    return out


class IDOL(PCABaseline):
    """Authors' IDOL module, trained on windows of six steps as in their
    data. The number of epochs is chosen on held-out seeds, because our
    training set is far smaller than theirs.  It has no input for actions, so with ``actions=True`` the action
    is appended to the observation and the latent state, and the latents
    that match the actions are dropped after training."""

    def __init__(self, epochs=30, lr=1e-3, beta=3e-3, gamma=1e-2, theta=1e-4,
                 hidden=128, length=6, batch=64, actions=True, seed=0):
        super().__init__(seed=seed)
        self.cfg = dict(lr=lr, beta=beta, gamma=gamma, theta=theta,
                        hidden_dim=hidden)
        self.epochs, self.length, self.batch = epochs, length, batch
        self.actions, self.seed = actions, seed

    def _obs(self, x, a):
        x = (np.asarray(x) - self.mx) / self.sx
        if not self.actions:
            return x
        a = (np.asarray(a) - self.ma) / self.sa
        return np.concatenate([x, np.concatenate([a, a[-1:]])], 1)

    def fit(self, xs, as_):
        _use("idol", "IDOL_synthetic")
        warnings.filterwarnings("ignore")
        from IDOL.modules.instantaneous import InstantaneousProcess
        super().fit(xs, as_)                      # only to choose d_hat
        X, A = np.concatenate(xs), np.concatenate(as_)
        self.mx, self.sx = X.mean(0), X.std(0)
        self.ma, self.sa = A.mean(0), A.std(0)
        O = [self._obs(x, a) for x, a in zip(xs, as_)]
        n = self.length
        W = torch.tensor(np.concatenate(
            [np.lib.stride_tricks.sliding_window_view(o[:-1], n, 0)[::n]
             .transpose(0, 2, 1) for o in O]), dtype=torch.float32)
        k = self.d_hat + (A.shape[1] if self.actions else 0)
        torch.manual_seed(self.seed)
        self.net = InstantaneousProcess(
            input_dim=W.shape[2], z_dim=k, z_dim_fix=k, z_dim_change=0, lag=1,
            nclass=1, embedding_dim=2, **self.cfg)
        opt = self.net.configure_optimizers()[0][0]
        m = self.net
        for _ in range(self.epochs):
            for ix in torch.randperm(len(W)).split(self.batch):
                f = m.forward({"xt": W[ix], "yt": None})
                sp, rec, kn, kf = m.loss_function(*f[:5], None)
                loss = rec + m.beta * kn + m.gamma * kf + m.theta * sp
                opt.zero_grad()
                loss.backward()
                opt.step()
        Z = np.concatenate([self._latent(o) for o in O])
        self.keep = np.arange(k)
        if self.actions:
            U = np.concatenate([np.concatenate([a, a[-1:]]) for a in as_])
            _, perm = _mcc_perm(Z, U)
            self.keep = np.setdiff1d(self.keep, np.asarray(perm))
        self.mz, self.sz = Z[:, self.keep].mean(0), Z[:, self.keep].std(0)
        return self

    @torch.no_grad()
    def _latent(self, o):
        return self.net.net(torch.tensor(o, dtype=torch.float32))[1].numpy()

    def transform(self, x, a=None):
        # Without the action the encoder gets its mean, which is zero.
        a = np.tile(self.ma, (len(x) - 1, 1)) if a is None else a
        return (self._latent(self._obs(x, a))[:, self.keep] - self.mz) \
            / self.sz
