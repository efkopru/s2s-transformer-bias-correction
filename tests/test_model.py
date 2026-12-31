# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""Tests for the Space-Time Transformer + training loop.

Includes an end-to-end finite-difference gradient check through the model and the analytic
CRPS-loss head, an identity-at-init check, and a training-improves-skill check.
Runs under pytest or directly: ``python tests/test_model.py``.
"""
import numpy as np

from s2s_bc.config import SyntheticConfig, ModelConfig, TrainConfig
from s2s_bc.data import generate_s2s_dataset, temporal_split
from s2s_bc.models import SpaceTimeTransformer
from s2s_bc.autograd import backward
from s2s_bc.calibration import crps_loss_and_grad, tail_weights
from s2s_bc.eval import Trainer
from s2s_bc.metrics import crps_ensemble


def test_forward_and_decode_shapes():
    m = SpaceTimeTransformer((6, 16, 16), ModelConfig(d_model=32, depth=1, patch=4))
    rng = np.random.default_rng(0)
    mean = rng.standard_normal((4, 6, 16, 16)); std = np.abs(rng.standard_normal((4, 6, 16, 16)))
    head = m.forward(mean, std)
    assert head.data.shape == (4, 6 * 16, 17)              # (B, S, P*P+1)
    delta, log_infl = m.decode(head.data)
    assert delta.shape == (4, 6, 16, 16) and log_infl.shape == (4, 6, 16, 16)


def test_identity_at_init():
    # the head starts at zero => corrected ensemble == raw ensemble
    m = SpaceTimeTransformer((6, 16, 16), ModelConfig(d_model=32, depth=1, patch=4))
    rng = np.random.default_rng(1)
    fc = rng.standard_normal((5, 16, 6, 16, 16))
    assert np.allclose(m.correct_ensemble(fc), fc, atol=1e-10)


def test_loss_equals_library_crps():
    rng = np.random.default_rng(2)
    B, M = 3, 12
    cm = rng.standard_normal((B, 6, 8, 8))
    infl = np.exp(0.1 * rng.standard_normal((B, 6, 8, 8)))
    dev = rng.standard_normal((B, M, 6, 8, 8)); dev -= dev.mean(1, keepdims=True)
    y = rng.standard_normal((B, 6, 8, 8))
    loss, *_ = crps_loss_and_grad(cm, infl, dev, y, weights=None, mse_weight=0.0)
    x = cm[:, None] + infl[:, None] * dev
    assert abs(loss - crps_ensemble(x, y, member_axis=1).mean()) < 1e-10


def test_end_to_end_gradient_check():
    rng = np.random.default_rng(3)
    m = SpaceTimeTransformer((6, 16, 16), ModelConfig(d_model=32, depth=2, patch=4))
    B, Mn = 3, 8
    mean = rng.standard_normal((B, 6, 16, 16)); std = np.abs(rng.standard_normal((B, 6, 16, 16))) + 0.3
    dev = rng.standard_normal((B, Mn, 6, 16, 16)); dev -= dev.mean(1, keepdims=True)
    truth = 1.5 * rng.standard_normal((B, 6, 16, 16))
    w = tail_weights(truth, 1.5, 2.5)

    def loss_of(model):
        head = model.forward(mean, std)
        d, l = model.decode(head.data)
        loss, dd, dl, _ = crps_loss_and_grad(mean + d, np.exp(l), dev, truth, w, mse_weight=0.3)
        return loss, head, dd, dl

    loss, head, dd, dl = loss_of(m)
    backward(head, seed=m.head_grad_from_fields(dd, dl))
    for p in (m.W_head, m.layers[0]["Wq"], m.pos_embed, m.lead_embed, m.W_in):
        v = rng.standard_normal(p.data.shape); g = p.grad.copy(); base = p.data.copy()
        p.data = base + 1e-6 * v; lp = loss_of(m)[0]
        p.data = base - 1e-6 * v; lm = loss_of(m)[0]
        p.data = base
        num = (lp - lm) / 2e-6; ana = float(np.sum(g * v))
        assert abs(num - ana) / (abs(num) + abs(ana) + 1e-12) < 1e-4


def test_training_beats_raw():
    ds = generate_s2s_dataset(SyntheticConfig(n_weeks=312, warmup=52))
    tr, te = temporal_split(ds, 0.7)
    fc_tr, ob_tr, fc_te, ob_te = ds.fc[tr], ds.truth[tr], ds.fc[te], ds.truth[te]
    m = SpaceTimeTransformer((6, 16, 16), ModelConfig(d_model=48, depth=2, patch=4))
    hist = Trainer(m, TrainConfig(epochs=8, batch_cases=24, lr=2.5e-3)).fit(
        fc_tr, ob_tr, fc_te, ob_te, verbose=False)
    raw = crps_ensemble(fc_te, ob_te, member_axis=1).mean()
    corr = crps_ensemble(m.correct_ensemble(fc_te), ob_te, member_axis=1).mean()
    assert corr < raw                                      # transformer improves probabilistic skill
    assert hist["train_loss"][-1] < hist["train_loss"][0]  # loss decreased


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn(); print("PASS", fn.__name__)
    print(f"\n{len(fns)} model tests passed.")
