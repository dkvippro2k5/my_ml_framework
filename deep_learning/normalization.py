"""
Normalization layers (BatchNorm) implementing the standard Layer
forward/backward interface, used to stabilize and accelerate training of
deep networks by controlling the distribution of layer activations.
"""

import numpy as np
from deep_learning.layers import Layer


class BatchNorm(Layer):
    """
    X_hat = (X - mu) / sqrt(var + eps); Y = gamma * X_hat + beta
    dX = (1/N) * (1/sqrt(var+eps)) * (N*dX_hat - sum(dX_hat) - X_hat*sum(dX_hat*X_hat))
    """

    def __init__(self, n_features: int, momentum: float = 0.9, eps: float = 1e-5) -> None:
        super().__init__()
        self.trainable = True
        self.eps = eps
        self.momentum = momentum

        self.gamma = np.ones((1, n_features))
        self.beta = np.zeros((1, n_features))
        self.running_mean = np.zeros((1, n_features))
        self.running_var = np.ones((1, n_features))

        self.training = True
        self.dgamma: np.ndarray = None
        self.dbeta: np.ndarray = None

        # cached forward-pass quantities, reused in backward()
        self._x_hat = None
        self._var = None
        self._x_centered = None

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        if self.training:
            mu = np.mean(inputs, axis=0, keepdims=True)
            var = np.var(inputs, axis=0, keepdims=True)

            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * mu
            self.running_var = self.momentum * self.running_var + (1 - self.momentum) * var
        else:
            mu, var = self.running_mean, self.running_var

        self._x_centered = inputs - mu
        self._var = var
        self._x_hat = self._x_centered / np.sqrt(var + self.eps)

        return self.gamma * self._x_hat + self.beta

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        N = grad_output.shape[0]

        self.dgamma = np.sum(grad_output * self._x_hat, axis=0, keepdims=True)
        self.dbeta = np.sum(grad_output, axis=0, keepdims=True)

        dx_hat = grad_output * self.gamma
        std_inv = 1.0 / np.sqrt(self._var + self.eps)

        dx = (1.0 / N) * std_inv * (
            N * dx_hat
            - np.sum(dx_hat, axis=0, keepdims=True)
            - self._x_hat * np.sum(dx_hat * self._x_hat, axis=0, keepdims=True)
        )
        return dx

    def get_params(self) -> dict:
        return {"gamma": self.gamma, "beta": self.beta}

    def get_grads(self) -> dict:
        return {"gamma": self.dgamma, "beta": self.dbeta}
