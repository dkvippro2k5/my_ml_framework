"""
Gradient-based optimizers that consume a list of trainable layers (each
exposing get_params()/get_grads(), like deep_learning.layers.Dense) and
update their parameters in-place. Kept separate from the layers
themselves so any layer/optimizer combination can be mixed and matched.
"""

import numpy as np


class Optimizer:
    """Base class for optimizers."""

    def __init__(self, learning_rate: float = 0.01) -> None:
        self.learning_rate = learning_rate

    def step(self, layers: list) -> None:
        raise NotImplementedError


class SGD(Optimizer):
    """theta <- theta - lr * grad (or with momentum: v <- momentum*v - lr*grad; theta <- theta + v)"""

    def __init__(self, learning_rate: float = 0.01, momentum: float = 0.0) -> None:
        super().__init__(learning_rate)
        self.momentum = momentum
        self._velocity: dict = {}

    def step(self, layers: list) -> None:
        for idx, layer in enumerate(layers):
            if not getattr(layer, "trainable", False):
                continue
            grads = layer.get_grads()
            key = id(layer)
            if key not in self._velocity:
                self._velocity[key] = {name: np.zeros_like(g) for name, g in grads.items()}

            for name, grad in grads.items():
                v = self._velocity[key][name]
                v = self.momentum * v - self.learning_rate * grad
                self._velocity[key][name] = v
                setattr(layer, name, getattr(layer, name) + v)


class Adam(Optimizer):
    """
    m_t = beta1*m_(t-1) + (1-beta1)*g_t; v_t = beta2*v_(t-1) + (1-beta2)*g_t^2
    m_hat = m_t/(1-beta1^t); v_hat = v_t/(1-beta2^t)
    theta <- theta - lr * m_hat / (sqrt(v_hat) + eps)
    """

    def __init__(self, learning_rate: float = 0.001, beta1: float = 0.9,
                 beta2: float = 0.999, eps: float = 1e-8) -> None:
        super().__init__(learning_rate)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self._m: dict = {}
        self._v: dict = {}
        self._t: int = 0

    def step(self, layers: list) -> None:
        self._t += 1
        for layer in layers:
            if not getattr(layer, "trainable", False):
                continue
            grads = layer.get_grads()
            key = id(layer)
            if key not in self._m:
                self._m[key] = {name: np.zeros_like(g) for name, g in grads.items()}
                self._v[key] = {name: np.zeros_like(g) for name, g in grads.items()}

            for name, grad in grads.items():
                m = self.beta1 * self._m[key][name] + (1 - self.beta1) * grad
                v = self.beta2 * self._v[key][name] + (1 - self.beta2) * (grad ** 2)
                self._m[key][name], self._v[key][name] = m, v

                m_hat = m / (1 - self.beta1 ** self._t)
                v_hat = v / (1 - self.beta2 ** self._t)

                update = self.learning_rate * m_hat / (np.sqrt(v_hat) + self.eps)
                setattr(layer, name, getattr(layer, name) - update)


class RMSprop(Optimizer):
    """E[g^2]_t = decay*E[g^2]_(t-1) + (1-decay)*g_t^2; theta <- theta - lr*g_t/(sqrt(E[g^2]_t)+eps)"""

    def __init__(self, learning_rate: float = 0.001, decay_rate: float = 0.9,
                 eps: float = 1e-8) -> None:
        super().__init__(learning_rate)
        self.decay_rate = decay_rate
        self.eps = eps
        self._cache: dict = {}

    def step(self, layers: list) -> None:
        for layer in layers:
            if not getattr(layer, "trainable", False):
                continue
            grads = layer.get_grads()
            key = id(layer)
            if key not in self._cache:
                self._cache[key] = {name: np.zeros_like(g) for name, g in grads.items()}

            for name, grad in grads.items():
                cache = self._cache[key][name]
                cache = self.decay_rate * cache + (1 - self.decay_rate) * (grad ** 2)
                self._cache[key][name] = cache

                update = self.learning_rate * grad / (np.sqrt(cache) + self.eps)
                setattr(layer, name, getattr(layer, name) - update)
