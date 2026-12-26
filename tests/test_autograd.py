# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""Finite-difference gradient checks for the NumPy autograd engine.

Each primitive is verified with a random directional derivative:
    (f(x + eps v) - f(x - eps v)) / (2 eps)   vs   <grad, v>.
Runs under pytest or directly: ``python tests/test_autograd.py``.
"""
import numpy as np

from s2s_bc.autograd import Tensor, backward, linear, gelu, softmax, layernorm

RNG = np.random.default_rng(0)


def _check(build, inputs, eps=1e-6, tol=1e-5):
    """build(list_of_Tensors) -> scalar Tensor.  Checks grad of each input."""
    ts = [Tensor(a.copy()) for a in inputs]
    out = build(ts)
    assert out.data.ndim == 0, "build must return a scalar"
    backward(out)
    grads = [t.grad.copy() for t in ts]
    for i, a in enumerate(inputs):
        v = RNG.standard_normal(a.shape)

        def f(delta):
            mod = [x.copy() for x in inputs]
            mod[i] = a + delta * v
            return float(build([Tensor(x) for x in mod]).data)

        num = (f(eps) - f(-eps)) / (2 * eps)
        ana = float(np.sum(grads[i] * v))
        rel = abs(num - ana) / (abs(num) + abs(ana) + 1e-12)
        assert rel < tol, f"input {i}: num={num:.6e} ana={ana:.6e} rel={rel:.2e}"


def test_add_mul_sub():
    R = RNG.standard_normal((4, 5))
    _check(lambda t: ((t[0] + t[1]) * t[0] - t[1]).mul_R(R).sum() if False else
           (((t[0] + t[1]) * t[0]) - t[1]).__mul__(Tensor(R, requires_grad=False)).sum(),
           [RNG.standard_normal((4, 5)), RNG.standard_normal((4, 5))])


def test_matmul_batched():
    R = RNG.standard_normal((3, 4, 6))
    _check(lambda t: (t[0] @ t[1]).__mul__(Tensor(R, requires_grad=False)).sum(),
           [RNG.standard_normal((3, 4, 5)), RNG.standard_normal((3, 5, 6))])


def test_sum_mean_reshape_transpose():
    R = RNG.standard_normal((5, 4))
    _check(lambda t: t[0].reshape(5, 4).transpose((1, 0)).transpose((1, 0))
           .__mul__(Tensor(R, requires_grad=False)).sum(),
           [RNG.standard_normal((4, 5))])
    _check(lambda t: t[0].mean(axis=1).sum(), [RNG.standard_normal((6, 7))])


def test_linear():
    R = RNG.standard_normal((8, 3))
    _check(lambda t: linear(t[0], t[1], t[2]).__mul__(Tensor(R, requires_grad=False)).sum(),
           [RNG.standard_normal((8, 4)), RNG.standard_normal((4, 3)), RNG.standard_normal((3,))])


def test_gelu():
    R = RNG.standard_normal((6, 7))
    _check(lambda t: gelu(t[0]).__mul__(Tensor(R, requires_grad=False)).sum(),
           [RNG.standard_normal((6, 7))])


def test_softmax():
    R = RNG.standard_normal((4, 9))
    _check(lambda t: softmax(t[0], axis=-1).__mul__(Tensor(R, requires_grad=False)).sum(),
           [RNG.standard_normal((4, 9))])


def test_layernorm():
    R = RNG.standard_normal((5, 8))
    _check(lambda t: layernorm(t[0], t[1], t[2]).__mul__(Tensor(R, requires_grad=False)).sum(),
           [RNG.standard_normal((5, 8)), RNG.standard_normal((8,)), RNG.standard_normal((8,))])


def test_attention_like():
    # a small scaled-dot-product attention block, end-to-end gradient check
    B, S, D = 2, 4, 6
    R = RNG.standard_normal((B, S, D))

    def build(t):
        q, k, v = t
        scores = (q @ k.transpose((0, 2, 1))) * (1.0 / np.sqrt(D))
        a = softmax(scores, axis=-1)
        return (a @ v).__mul__(Tensor(R, requires_grad=False)).sum()

    _check(build, [RNG.standard_normal((B, S, D)) for _ in range(3)])


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn(); print("PASS", fn.__name__)
    print(f"\n{len(fns)} autograd tests passed.")
