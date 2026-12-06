"""A neural ranker over the same decision unit, as a stress test of the ceiling.

Why this exists
---------------
Every parameterised ranker in the paper is polynomial or bilinear: a degree-two
expansion, its blocks, and the rank-constrained factorisation. A reviewer is entitled
to ask whether the ceiling those models hit is a property of the *task* or of the
function class we happened to search. This module answers it by fitting a plain MLP
on `[observation, plan]` with no structural prior at all.

Two capacities, because the interesting comparison is not "neural vs linear":
  * `matched`  -- about as many coefficients as the 560-term quadratic;
  * `wide`     -- two hidden layers of 64, an order of magnitude more.

Training details that matter for a fair comparison
--------------------------------------------------
1. The target is the within-row deviation from the row mean. DAR is a within-row
   ranking metric, so the absolute level is not identified by the metric and
   spending capacity on it would only make the model look worse than it is.
2. Inputs are standardised with training-split statistics only.
3. A fixed epoch budget, no early stopping on test: the fold is the unit of
   evidence, and an epoch count tuned per fold on the scored split would be leakage.
4. Seeded initialisation and deterministic cuDNN settings, so a rerun reproduces.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np


def _torch():
    import torch
    return torch


class PlanMLP:
    """MLP on [obs (22), plan (H*3)] for every candidate arm, scored independently."""

    kind = "method"

    def __init__(self, hidden: Sequence[int] = (8,), epochs: int = 400,
                 lr: float = 0.02, weight_decay: float = 1e-4, seed: int = 0,
                 device: Optional[str] = None, tag: str = "mlp") -> None:
        self.hidden: Tuple[int, ...] = tuple(int(h) for h in hidden)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.seed = int(seed)
        self.device = device
        self.name = "%s h=%s" % (tag, "x".join(str(h) for h in self.hidden))
        self.net = None
        self.mu = self.sd = None
        self.n_params = -1

    # -- design matrix ------------------------------------------------------- #
    @staticmethod
    def _design(tab) -> np.ndarray:
        """[observation, plan minus the factual plan].

        The deviation, not the raw plan: DAR is a within-row ranking metric, and arm 0
        is the expert's own plan in every row, so the row-level part of a raw plan is
        a constant the metric cannot see. Feeding raw coordinates instead asks the
        network to discover the subtraction, and an undertrained network that has not
        discovered it scores near chance -- which would be a statement about the
        training budget, not about the task.
        """
        obs = np.asarray(tab.obs, dtype=np.float64)            # (n, 22)
        plans = np.asarray(tab.plans, dtype=np.float64)        # (n, k, H, 3)
        n, k = plans.shape[0], plans.shape[1]
        dev = plans - plans[:, [0], :, :]
        flat = dev.reshape(n, k, -1)
        rep = np.repeat(obs[:, None, :], k, axis=1)
        return np.concatenate([rep, flat], axis=2)

    # -- fit / predict ------------------------------------------------------- #
    def fit(self, train, y_train: np.ndarray) -> "PlanMLP":
        torch = _torch()
        x = self._design(train)                                # (n, k, d)
        y = np.asarray(y_train, dtype=np.float64)
        y = y - y.mean(axis=1, keepdims=True)

        flat = x.reshape(-1, x.shape[-1])
        self.mu = flat.mean(axis=0)
        sd = flat.std(axis=0)
        self.sd = np.where(sd > 1e-12, sd, 1.0)
        xs = (x - self.mu) / self.sd

        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(self.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        layers, d = [], xs.shape[-1]
        for h in self.hidden:
            layers += [torch.nn.Linear(d, h), torch.nn.Tanh()]
            d = h
        layers += [torch.nn.Linear(d, 1)]
        net = torch.nn.Sequential(*layers).to(dev)
        self.n_params = int(sum(p.numel() for p in net.parameters()))

        xt = torch.tensor(xs, dtype=torch.float32, device=dev)
        yt = torch.tensor(y, dtype=torch.float32, device=dev).unsqueeze(-1)[..., 0]
        opt = torch.optim.Adam(net.parameters(), lr=self.lr,
                               weight_decay=self.weight_decay)
        for _ in range(self.epochs):
            opt.zero_grad(set_to_none=True)
            pred = net(xt).squeeze(-1)                         # (n, k)
            loss = torch.mean((pred - yt) ** 2)
            loss.backward()
            opt.step()
        self.net = net
        self._dev = dev
        return self

    def predict(self, test) -> np.ndarray:
        torch = _torch()
        x = self._design(test)
        xs = (x - self.mu) / self.sd
        with torch.no_grad():
            xt = torch.tensor(xs, dtype=torch.float32, device=self._dev)
            out = self.net(xt).squeeze(-1)
        return out.detach().cpu().numpy().astype(np.float64)
