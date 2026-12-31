# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""A minimal reverse-mode tensor autograd engine in pure NumPy.

Just enough to build, train and gradient-check a Space-Time Transformer without any
deep-learning framework -- which keeps the demo reproducible with NumPy alone and shows
how the backward pass of a framework such as PyTorch works.

Each :class:`Tensor` records the operation that produced it and a closure that
back-propagates the gradient to its parents.  ``backward(root, seed)`` walks the graph in
reverse topological order.  Gradient buffers are allocated lazily (only inside
``backward``), so a pure forward pass -- used for inference -- needs no memory for gradients.
Every primitive below is verified against finite differences in ``tests/test_autograd.py``.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np


def _NOOP():
    return None


class Tensor:
    """An array and its gradient.  `requires_grad` is only a label: `backward` fills every gradient."""
    __slots__ = ("data", "grad", "_backward", "_prev", "requires_grad")

    def __init__(self, data, requires_grad: bool = True, _prev: Tuple = ()):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = None
        self._backward = lambda: None
        self._prev = set(_prev)
        self.requires_grad = requires_grad

    @property
    def shape(self):
        return self.data.shape

    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)
        out = Tensor(self.data + other.data, _prev=(self, other))

        def _backward():
            self.grad += _unbroadcast(out.grad, self.data.shape)
            other.grad += _unbroadcast(out.grad, other.data.shape)
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)
        out = Tensor(self.data * other.data, _prev=(self, other))

        def _backward():
            self.grad += _unbroadcast(out.grad * other.data, self.data.shape)
            other.grad += _unbroadcast(out.grad * self.data, other.data.shape)
        out._backward = _backward
        return out

    def __matmul__(self, other):
        out = Tensor(self.data @ other.data, _prev=(self, other))

        def _backward():
            a, b, g = self.data, other.data, out.grad
            self.grad += _unbroadcast(g @ np.swapaxes(b, -1, -2), a.shape)
            other.grad += _unbroadcast(np.swapaxes(a, -1, -2) @ g, b.shape)
        out._backward = _backward
        return out

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)
        return self + (-other)

    __radd__ = __add__
    __rmul__ = __mul__

    def sum(self, axis=None, keepdims=False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), _prev=(self,))

        def _backward():
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self.grad += np.broadcast_to(g, self.data.shape).copy()
        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims=False):
        n = self.data.size if axis is None else np.prod(np.array(self.data.shape)[list(_as_tuple(axis))])
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / float(n))

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        out = Tensor(self.data.reshape(shape), _prev=(self,))

        def _backward():
            self.grad += out.grad.reshape(self.data.shape)
        out._backward = _backward
        return out

    def transpose(self, axes):
        out = Tensor(np.transpose(self.data, axes), _prev=(self,))
        inv = np.argsort(axes)

        def _backward():
            self.grad += np.transpose(out.grad, inv)
        out._backward = _backward
        return out


def _as_tuple(axis):
    return axis if isinstance(axis, (tuple, list)) else (axis,)


def _unbroadcast(grad: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """Sum `grad` so it matches `shape` after NumPy broadcasting."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for i, s in enumerate(shape):
        if s == 1 and grad.shape[i] != 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad


def _toposort(root: "Tensor") -> List["Tensor"]:
    topo: List[Tensor] = []
    visited = set()

    def build(v):
        if id(v) not in visited:
            visited.add(id(v))
            for p in v._prev:
                build(p)
            topo.append(v)
    build(root)
    build = None                 # it refers to itself, which would keep every tensor alive
    return topo


def _free(topo) -> None:
    """Break Tensor <-> closure reference cycles so the graph is refcount-collectable."""
    for v in topo:
        v._backward = _NOOP
        v._prev = set()


def free_graph(root: "Tensor") -> None:
    """Release the autograd graph rooted at `root` (used after a forward-only pass)."""
    _free(_toposort(root))


def backward(root: Tensor, seed: Optional[np.ndarray] = None, retain_graph: bool = False) -> None:
    """Back-propagate from `root` (seeding its grad with `seed`, or ones).

    Unless `retain_graph`, the graph is freed afterwards to avoid leaking the reference
    cycles created by the per-Tensor backward closures.
    """
    topo = _toposort(root)
    for v in topo:
        v.grad = np.zeros_like(v.data)
    root.grad = np.ones_like(root.data) if seed is None else np.asarray(seed, dtype=np.float64)
    for v in reversed(topo):
        v._backward()
    if not retain_graph:
        _free(topo)


def linear(x: Tensor, W: Tensor, b: Optional[Tensor] = None) -> Tensor:
    out = x @ W
    return out + b if b is not None else out


def _erf(x: np.ndarray) -> np.ndarray:
    sign = np.sign(x); ax = np.abs(x); t = 1.0 / (1.0 + 0.3275911 * ax)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                - 0.284496736) * t + 0.254829592) * t * np.exp(-ax * ax)
    return sign * y


def gelu(x: Tensor) -> Tensor:
    xd = x.data
    Phi = 0.5 * (1.0 + _erf(xd / np.sqrt(2.0)))
    phi = np.exp(-0.5 * xd ** 2) / np.sqrt(2.0 * np.pi)
    out = Tensor(xd * Phi, _prev=(x,))

    def _backward():
        x.grad += out.grad * (Phi + xd * phi)
    out._backward = _backward
    return out


def softmax(x: Tensor, axis: int = -1) -> Tensor:
    z = x.data - x.data.max(axis=axis, keepdims=True)
    e = np.exp(z); s = e / e.sum(axis=axis, keepdims=True)
    out = Tensor(s, _prev=(x,))

    def _backward():
        g = out.grad
        x.grad += s * (g - (g * s).sum(axis=axis, keepdims=True))
    out._backward = _backward
    return out


def layernorm(x: Tensor, gamma: Tensor, beta: Tensor, eps: float = 1e-5) -> Tensor:
    xd = x.data
    mu = xd.mean(axis=-1, keepdims=True)
    var = xd.var(axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    xhat = (xd - mu) * inv
    out = Tensor(gamma.data * xhat + beta.data, _prev=(x, gamma, beta))

    def _backward():
        g = out.grad
        gamma.grad += _unbroadcast(g * xhat, gamma.data.shape)
        beta.grad += _unbroadcast(g, beta.data.shape)
        dxhat = g * gamma.data
        x.grad += inv * (dxhat - dxhat.mean(axis=-1, keepdims=True)
                         - xhat * (dxhat * xhat).mean(axis=-1, keepdims=True))
    out._backward = _backward
    return out
