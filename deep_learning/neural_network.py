"""
`NeuralNetwork`: a Sequential container that chains Layer objects
(Dense, Conv2D, activations, BatchNorm, RNN/LSTM, Attention, ...)
together, orchestrating the forward pass, loss computation, and
backpropagation, and delegating parameter updates to an Optimizer.

Inherits from BaseModel so it can be used interchangeably with the
classical ML models in the framework (fit/predict/evaluate).
"""

import numpy as np
from core.base_model import BaseModel
from core.exceptions import InvalidParameterError
from deep_learning.loss_functions import Loss
from deep_learning.optimizers import Optimizer, SGD


class NeuralNetwork(BaseModel):
    """Sequential neural network composed of an ordered list of Layer objects, trained end-to-end via backpropagation."""

    def __init__(self, layers: list, loss: Loss, optimizer: Optimizer = None) -> None:
        super().__init__()
        if not layers:
            raise InvalidParameterError("`layers` must contain at least one Layer.")
        self.layers = layers
        self.loss_fn = loss
        self.optimizer = optimizer or SGD(learning_rate=0.01)
        self.loss_history: list = []

    def forward(self, X: np.ndarray) -> np.ndarray:
        output = X
        for layer in self.layers:
            output = layer.forward(output)
        return output

    def backward(self, grad: np.ndarray) -> None:
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 100,
            batch_size: int = 32, verbose: bool = False) -> "NeuralNetwork":
        n_samples = X.shape[0]
        self.loss_history = []

        for epoch in range(epochs):
            indices = np.random.permutation(n_samples)
            X_shuffled, y_shuffled = X[indices], y[indices]

            epoch_losses = []
            for start in range(0, n_samples, batch_size):
                end = start + batch_size
                X_batch, y_batch = X_shuffled[start:end], y_shuffled[start:end]

                y_pred = self.forward(X_batch)
                batch_loss = self.loss_fn.forward(y_pred, y_batch)
                epoch_losses.append(batch_loss)

                grad = self.loss_fn.backward(y_pred, y_batch)
                self.backward(grad)
                self.optimizer.step(self.layers)

            avg_loss = float(np.mean(epoch_losses))
            self.loss_history.append(avg_loss)
            if verbose and (epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1):
                print(f"Epoch {epoch + 1}/{epochs} - loss: {avg_loss:.6f}")

        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        self._check_is_fitted()
        for layer in self.layers:
            if hasattr(layer, "training"):
                layer.training = False
        output = self.forward(X)
        for layer in self.layers:
            if hasattr(layer, "training"):
                layer.training = True
        return output

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        y_pred = self.predict(X)
        return {"loss": self.loss_fn.forward(y_pred, y)}

    def get_params(self) -> dict:
        return {
            "n_layers": len(self.layers),
            "loss": self.loss_fn.__class__.__name__,
            "optimizer": self.optimizer.__class__.__name__,
        }
