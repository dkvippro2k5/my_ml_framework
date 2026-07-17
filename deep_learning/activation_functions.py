"""
Activation function layers implementing the same forward/backward
interface as deep_learning.layers.Layer, so they can be freely composed
into a Sequential network alongside Dense, Conv, etc.
"""

import numpy as np
from deep_learning.layers import Layer
from utils.math_utils import sigmoid as _sigmoid, softmax as _softmax


class ReLU(Layer):
    """f(x) = max(0, x); f'(x) = 1 if x > 0 else 0"""

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        self.inputs = inputs
        return np.maximum(0, inputs)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        return grad_output * (self.inputs > 0)


class Sigmoid(Layer):
    """f(x) = 1 / (1 + e^-x); f'(x) = f(x) * (1 - f(x))"""

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        self.output = _sigmoid(inputs)
        return self.output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        return grad_output * self.output * (1 - self.output)


class Tanh(Layer):
    """f(x) = tanh(x); f'(x) = 1 - tanh(x)^2"""

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        self.output = np.tanh(inputs)
        return self.output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        return grad_output * (1 - self.output ** 2)


class Softmax(Layer):
    """
    softmax(x)_i = e^(x_i - max(x)) / sum_j e^(x_j - max(x))

    Note: when paired with CrossEntropyLoss, the combined softmax+CE
    gradient simplifies to (y_pred - y_true); this layer's standalone
    backward() implements the full Jacobian-vector product for generality.
    """

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        self.output = _softmax(inputs, axis=-1)
        return self.output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """dX_i = S_i * (grad_output_i - sum_j(grad_output_j * S_j))"""
        s = self.output
        dot = np.sum(grad_output * s, axis=-1, keepdims=True)
        return s * (grad_output - dot)


class LeakyReLU(Layer):
    """f(x) = x if x > 0 else alpha * x"""

    def __init__(self, alpha: float = 0.01) -> None:
        super().__init__()
        self.alpha = alpha

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        self.inputs = inputs
        return np.where(inputs > 0, inputs, self.alpha * inputs)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        return grad_output * np.where(self.inputs > 0, 1.0, self.alpha)
