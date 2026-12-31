# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""The PyTorch version against the NumPy version: same output, same gradients, same training.

Small differences remain: with float32 data the NumPy version works partly in float32, and its GELU
approximates the error function (to about 1e-7).  Skipped when PyTorch is missing.  Runs under pytest or directly: ``python tests/test_torch_version.py``.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from s2s_bc.autograd import backward
from s2s_bc.calibration import crps_loss_and_grad, tail_weights
from s2s_bc.config import ModelConfig, SyntheticConfig, TrainConfig
from s2s_bc.data import generate_s2s_dataset, temporal_split
from s2s_bc.eval import Trainer
from s2s_bc.models import SpaceTimeTransformer
from s2s_bc.models.transformer_torch import SpaceTimeTransformerTorch, train_torch, training_loss

GRID = (3, 8, 12)
CFG = ModelConfig(d_model=32, depth=2)


def _two_models(shift=0.0):
    """A NumPy model with random weights and a PyTorch model (float64) with the same weights."""
    rng = np.random.default_rng(0)
    np_model = SpaceTimeTransformer(GRID, CFG)
    for p in np_model.parameters():                        # also the head, which is zero in a new model
        p.data = p.data + 0.05 * rng.standard_normal(p.data.shape)
    np_model.b_head.data[-1] += shift                      # moves the log of every spread factor
    np_model.feat_mu, np_model.feat_sd = 0.3, 1.7
    model = SpaceTimeTransformerTorch(GRID, CFG).double()
    model.copy_weights(np_model)
    return np_model, model


def _correct(model, fc):
    with torch.no_grad():
        return model.correct_ensemble(torch.as_tensor(fc)).numpy()


def _numpy_loss(np_model, fc, truth, w, mse_weight):
    """Loss of the NumPy model; leaves the gradients in its parameters (as in s2s_bc.eval.trainer)."""
    mean = fc.mean(axis=1)
    head = np_model.forward(mean, fc.std(axis=1, ddof=1))
    delta, log_infl = np_model.decode(head.data)
    infl = np.exp(np.clip(log_infl, -4.0, 4.0))
    loss, dd, dl, _ = crps_loss_and_grad(mean + delta, infl, fc - mean[:, None], truth, w, mse_weight)
    backward(head, seed=np_model.head_grad_from_fields(dd, dl))
    return loss


def test_same_output():
    for shift, size in ((0.0, 2.0), (4.5, 0.02)):          # then with the spread factors at their upper limit
        np_model, model = _two_models(shift)
        fc = size * np.random.default_rng(1).standard_normal((40, 8, *GRID))
        corrected = np_model.correct_ensemble(fc)
        assert np.abs(corrected - fc).max() > 1.0          # the weights do change the forecast
        assert np.abs(_correct(model, fc) - corrected).max() < 1e-6
    assert sum(p.numel() for p in model.parameters()) == np_model.n_params()
    with pytest.raises(ValueError):                        # other heads: the weights would fit, the output would not
        model.copy_weights(SpaceTimeTransformer(GRID, ModelConfig(d_model=32, depth=2, n_heads=8)))


def test_same_loss_and_gradients():
    rng = np.random.default_rng(2)
    fc, truth = 2.0 * rng.standard_normal((4, 8, *GRID)), 2.0 * rng.standard_normal((4, *GRID))
    # without and with a tail weight, then with about a third of the spread factors at their lower limit
    for tail_weight, shift in ((0.0, 0.0), (2.5, 0.0), (2.5, -3.5)):
        np_model, model = _two_models(shift)
        w = tail_weights(truth, 2.0, tail_weight)
        expected = _numpy_loss(np_model, fc, truth, w, mse_weight=0.3)
        corrected = model.correct_ensemble(torch.as_tensor(fc))
        loss = training_loss(corrected, torch.as_tensor(truth), torch.as_tensor(w), 0.3)
        loss.backward()
        assert abs(loss.item() - expected) < 1e-7
        # copy_weights also brings the NumPy gradients into the layout of the PyTorch weights
        for p in np_model.parameters():
            p.data = p.grad
        gradients = SpaceTimeTransformerTorch(GRID, CFG).double()
        gradients.copy_weights(np_model)
        for p, g in zip(model.parameters(), gradients.parameters()):
            assert (p.grad - g).abs().max() < 1e-7


def test_same_training():
    """Three epochs from two new models with other settings than the defaults; some steps reach the clip limit."""
    ds = generate_s2s_dataset(SyntheticConfig(n_weeks=312, warmup=52))
    tr, va = temporal_split(ds, 0.7)
    grid, cfg = ds.fc.shape[2:], ModelConfig(d_model=16, depth=1, seed=3)
    for precision, tail_weight, truth_val, best in (
            (torch.float64, 1.5, ds.truth[va], 2),
            (torch.float32, 0.0, ds.fc[va].mean(axis=1), 0)):    # nothing to correct: the first epoch is best
        train_cfg = TrainConfig(epochs=3, batch_cases=24, lr=2.5e-3, weight_decay=1e-2, grad_clip=0.7,
                                tail_weight=tail_weight, mse_weight=0.5, tail_quantile=0.8, seed=5)
        np_model, model = SpaceTimeTransformer(grid, cfg), SpaceTimeTransformerTorch(grid, cfg).to(precision)
        data = ds.fc[tr], ds.truth[tr], ds.fc[va], truth_val
        expected = Trainer(np_model, train_cfg).fit(*data, verbose=False)
        history = train_torch(model, *data, train_cfg, verbose=False)
        assert np.argmin(history["val_crps"]) == best
        assert history.keys() == expected.keys()
        for key in expected:
            assert np.allclose(history[key], expected[key], rtol=0, atol=1e-6)
        assert np.abs(_correct(model, ds.fc[va]) - np_model.correct_ensemble(ds.fc[va])).max() < 1e-5


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn(); print("PASS", fn.__name__)
    print(f"\n{len(fns)} PyTorch tests passed.")
