# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""Adam optimizer operating on a list of autograd Tensors."""
from __future__ import annotations

from typing import List

import numpy as np

from ..autograd import Tensor


class Adam:
    def __init__(self, params: List[Tensor], lr=2e-3, betas=(0.9, 0.999),
                 eps=1e-8, weight_decay=0.0):
        self.params = list(params)
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]
        self.t = 0

    def zero_grad(self):
        for p in self.params:
            p.grad = np.zeros_like(p.data)

    def step(self, grad_clip: float = 0.0):
        self.t += 1
        if grad_clip and grad_clip > 0:
            total = np.sqrt(sum(float(np.sum(p.grad ** 2)) for p in self.params))
            scale = grad_clip / (total + 1e-12)
            if scale < 1.0:
                for p in self.params:
                    p.grad *= scale
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad + self.wd * p.data
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * (g * g)
            mhat = self.m[i] / (1 - self.b1 ** self.t)
            vhat = self.v[i] / (1 - self.b2 ** self.t)
            p.data -= self.lr * mhat / (np.sqrt(vhat) + self.eps)
