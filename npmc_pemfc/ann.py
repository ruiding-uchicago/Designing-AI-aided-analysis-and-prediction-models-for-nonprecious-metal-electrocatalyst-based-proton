"""Fully connected ANN (PyTorch) as a scikit-learn regressor; needs the [ann] extra.

Single target (MPD) or multi-target (29-point polarization curve). Targets are standardized
with the training rows' mean and standard deviation; missing target entries (NaN) are masked
in the loss. Loss: MSE plus an L2 penalty `l2 * sum(W**2)` on the weight matrices, minimized
with Adam (betas config.ADAM_BETAS). A `val_fraction` of the training rows records the
validation loss per epoch (`history_`). Training uses a CUDA GPU when one is available.
"""
from __future__ import annotations

import sys

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

from . import config as C

_ACT = {"relu": "ReLU", "tanh": "Tanh", "sigmoid": "Sigmoid", "softsign": "Softsign",
        "softplus": "Softplus", "hard_sigmoid": "Hardsigmoid"}


def require_torch():
    try:
        import torch  # noqa: F401
    except ImportError as e:
        raise ImportError("the ANN needs PyTorch: pip install 'npmc-pemfc[ann]'") from e


def _torch():
    import torch
    if sys.platform == "darwin":
        torch.set_num_threads(C.TORCH_THREADS_DARWIN)
    return torch


def _net(n_in, n_out, n_layers, n_neurons, activation, dropout):
    from torch import nn
    layers, width = [], n_in
    for _ in range(n_layers):
        layers += [nn.Linear(width, n_neurons), getattr(nn, _ACT[activation])(), nn.Dropout(dropout)]
        width = n_neurons
    layers.append(nn.Linear(width, n_out))
    return nn.Sequential(*layers)


class TorchMLPRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, n_layers=4, n_neurons=50, activation="relu", dropout=0.0, l2=1e-4,
                 lr=0.002, batch_size=40, epochs=200, val_fraction=0.1):
        self.n_layers = n_layers
        self.n_neurons = n_neurons
        self.activation = activation
        self.dropout = dropout
        self.l2 = l2
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.val_fraction = val_fraction

    def fit(self, X, y):
        torch = _torch()
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        X = torch.as_tensor(np.asarray(X, dtype=np.float32), device=dev)
        Y = np.asarray(y, dtype=np.float64)
        self.single_ = Y.ndim == 1
        Y = Y.reshape(len(Y), -1)
        self.y_mean_ = np.nan_to_num(np.nanmean(Y, axis=0))
        sd = np.nanstd(Y, axis=0)
        self.y_std_ = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
        Z = (Y - self.y_mean_) / self.y_std_
        M = torch.as_tensor(np.isfinite(Z), dtype=torch.float32, device=dev)
        Z = torch.as_tensor(np.nan_to_num(Z), dtype=torch.float32, device=dev)

        n = len(X)
        perm = torch.randperm(n, device=dev)
        n_val = int(round(self.val_fraction * n)) if self.val_fraction else 0
        va, tr = perm[:n_val], perm[n_val:]
        net = _net(X.shape[1], Z.shape[1], self.n_layers, self.n_neurons, self.activation, self.dropout).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr, betas=C.ADAM_BETAS)
        weights = [m.weight for m in net if isinstance(m, torch.nn.Linear)]

        def data_loss(idx):
            m = M[idx]
            return ((net(X[idx]) - Z[idx]) ** 2 * m).sum() / m.sum().clamp(min=1)

        hist = {"train": [], "val": []}
        for _ in range(self.epochs):
            net.train()
            order = tr[torch.randperm(len(tr), device=dev)]
            total = 0.0
            for b in range(0, len(order), self.batch_size):
                idx = order[b:b + self.batch_size]
                loss = data_loss(idx)
                opt.zero_grad()
                (loss + self.l2 * sum((w ** 2).sum() for w in weights)).backward()
                opt.step()
                total += loss.item() * len(idx)
            hist["train"].append(total / max(len(tr), 1))
            if n_val:
                net.eval()
                with torch.no_grad():
                    hist["val"].append(data_loss(va).item())
        self.net_ = net.cpu().eval()
        self.history_ = hist
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        torch = _torch()
        self.net_.eval()
        with torch.no_grad():
            Z = self.net_(torch.as_tensor(np.asarray(X, dtype=np.float32))).numpy()
        Y = Z * self.y_std_ + self.y_mean_
        return Y[:, 0] if self.single_ else Y
