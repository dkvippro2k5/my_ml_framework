"""
Core building blocks of the Deep Learning engine: the abstract `Layer`
base class and the `Dense` (fully-connected) layer implementation,
supporting forward propagation and backpropagation with He/Xavier
weight initialization.
"""

from abc import ABC, abstractmethod
import numpy as np
from deep_learning.initializers import he_init, xavier_init, zeros_init
from core.exceptions import InvalidParameterError


class Layer(ABC):
    """
    Abstract base class for every layer in the Deep Learning engine
    (Dense, Conv, RNN cells, Attention, Normalization, Activations, ...).
    forward(inputs) caches whatever is needed for backward(grad_output),
    which returns dL/d(input) and stores any dL/d(param) on the instance.
    """

    def __init__(self) -> None:
        self.inputs = None
        self.trainable = False  # subclasses with parameters set this True

    @abstractmethod
    def forward(self, inputs: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class Dense(Layer):
    """Fully-connected (Dense / Linear) layer: Z = X @ W + b"""

    def __init__(self, input_dim: int, output_dim: int, init: str = "he",
                 random_state: int = None) -> None:
        super().__init__()
        if init not in ("he", "xavier"):
            raise InvalidParameterError("init must be 'he' or 'xavier'.")

        self.trainable = True
        self.input_dim = input_dim
        self.output_dim = output_dim

        rng = np.random.default_rng(random_state)
        if init == "he":
            self.W = he_init(input_dim, output_dim, rng)
        else:
            self.W = xavier_init(input_dim, output_dim, rng)
        self.b = zeros_init((1, output_dim))

        self.dW: np.ndarray = None
        self.db: np.ndarray = None

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        self.inputs = inputs
        return inputs @ self.W + self.b

    def backward(self, grad_output: np.ndarray, learning_rate: float = None) -> np.ndarray:
        """
        dL/dW = X.T @ dL/dZ, dL/db = sum over batch of dL/dZ, dL/dX = dL/dZ @ W.T

        If `learning_rate` is provided, this layer performs an immediate
        SGD parameter update as a convenience for simple training loops;
        otherwise dW/db are just stored for an external Optimizer to use.
        """
        batch_size = self.inputs.shape[0]

        self.dW = self.inputs.T @ grad_output
        self.db = np.sum(grad_output, axis=0, keepdims=True)
        grad_input = grad_output @ self.W.T

        if learning_rate is not None:
            self.W -= learning_rate * self.dW
            self.b -= learning_rate * self.db

        return grad_input

    def get_params(self) -> dict:
        return {"W": self.W, "b": self.b}

    def get_grads(self) -> dict:
        return {"W": self.dW, "b": self.db}
