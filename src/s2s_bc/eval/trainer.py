# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""Mini-batch trainer for the NumPy Space-Time Transformer.

Objective: CRPS + mean-anchoring MSE, with an optional extra weight on extremes (see
s2s_bc.calibration.losses).  Adam, cosine learning-rate decay, and the weights of the epoch
with the best validation score are kept.
"""
from __future__ import annotations

import time
from typing import Dict, Optional

import numpy as np

from ..autograd import backward
from ..calibration import crps_loss_and_grad, tail_weights
from ..config import TrainConfig
from ..metrics import crps_ensemble
from ..models.optim import Adam


class Trainer:
    def __init__(self, model, cfg: Optional[TrainConfig] = None):
        self.model = model
        self.cfg = cfg or TrainConfig()
        self.opt = Adam(model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)

    def fit(self, fc_tr, truth_tr, fc_val=None, truth_val=None, verbose=True) -> Dict:
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed)
        mean_tr = fc_tr.mean(axis=1)
        std_tr = fc_tr.std(axis=1, ddof=1)
        dev_tr = fc_tr - mean_tr[:, None]
        self.model.set_feature_norm(mean_tr, std_tr)
        thr = float(np.quantile(np.abs(truth_tr), cfg.tail_quantile))
        w_tr = tail_weights(truth_tr, thr, cfg.tail_weight)

        N = fc_tr.shape[0]
        steps = max(1, N // cfg.batch_cases)
        hist = {"epoch": [], "train_loss": [], "val_crps": []}
        c_val_raw = float(crps_ensemble(fc_val, truth_val, member_axis=1).mean()) if fc_val is not None else None
        best, best_params = np.inf, None

        for ep in range(cfg.epochs):
            t0 = time.time()
            self.opt.lr = cfg.lr * 0.5 * (1.0 + np.cos(np.pi * ep / max(1, cfg.epochs)))  # cosine decay
            order = rng.permutation(N)
            running = 0.0
            for s in range(steps):
                idx = order[s * cfg.batch_cases:(s + 1) * cfg.batch_cases]
                head = self.model.forward(mean_tr[idx], std_tr[idx])
                delta, log_infl = self.model.decode(head.data)
                infl = np.exp(np.clip(log_infl, -4.0, 4.0))
                loss, dd, dl, _ = crps_loss_and_grad(mean_tr[idx] + delta, infl, dev_tr[idx],
                                                     truth_tr[idx], w_tr[idx], mse_weight=cfg.mse_weight)
                self.opt.zero_grad()
                backward(head, seed=self.model.head_grad_from_fields(dd, dl))
                self.opt.step(grad_clip=cfg.grad_clip)
                running += loss
            val_crps = np.nan
            if fc_val is not None:
                val_crps = float(crps_ensemble(self.model.correct_ensemble(fc_val), truth_val, member_axis=1).mean())
                if val_crps < best:
                    best = val_crps
                    best_params = [p.data.copy() for p in self.model.parameters()]
            hist["epoch"].append(ep)
            hist["train_loss"].append(running / steps)
            hist["val_crps"].append(val_crps)
            if verbose:
                extra = f"  val_CRPSS={1 - val_crps / c_val_raw:+.3f}" if fc_val is not None else ""
                print(f"epoch {ep + 1:2d}/{cfg.epochs} loss={running/steps:.4f}{extra} ({time.time()-t0:.1f}s)")
        if best_params is not None:               # restore best-validation weights
            for p, bp in zip(self.model.parameters(), best_params):
                p.data = bp
        hist["crps_val_raw"] = c_val_raw
        hist["best_val_crps"] = float(best) if np.isfinite(best) else None
        return hist
