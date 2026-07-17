"""
models/svm/svc.py
====================
Linear Support Vector Classifier trained via (Pegasos-style) sub-gradient
descent on the primal Hinge Loss objective, supporting soft-margin
classification through the regularization strength C.
"""

import numpy as np
from core.base_model import BaseModel
from core.exceptions import InvalidParameterError
from data.metrics import accuracy_score


class SVC(BaseModel):
    """
    Linear Support Vector Classifier (binary, labels expected in {-1, +1}).

    Math
    ----
    L(w, b) = (1/2)*||w||^2 + C * (1/n) * sum_i max(0, 1 - y_i*(x_i.w + b))
    """

    def __init__(self, C: float = 1.0, learning_rate: float = 0.001,
                 n_iterations: int = 1000) -> None:
        super().__init__()
        if C <= 0:
            raise InvalidParameterError("C must be positive.")
        if learning_rate <= 0:
            raise InvalidParameterError("learning_rate must be positive.")

        self.C = C
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations

        self.weights: np.ndarray = None
        self.bias: float = 0.0
        self.loss_history: list = []

    def _compute_loss(self, X: np.ndarray, y: np.ndarray) -> float:
        """Hinge loss + L2 regularization term (see class docstring)."""
        margins = y * (X @ self.weights + self.bias)
        hinge = np.maximum(0, 1 - margins)
        return float(0.5 * np.sum(self.weights ** 2) + self.C * np.mean(hinge))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SVC":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if set(np.unique(y)).issubset({0, 1}):
            y = np.where(y <= 0, -1.0, 1.0)

        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        self.loss_history = []

        for _ in range(self.n_iterations):
            loss = self._compute_loss(X, y)
            self.loss_history.append(loss)

            margins = y * (X @ self.weights + self.bias)
            violated = margins < 1

            dW = self.weights - self.C * (X[violated].T @ y[violated]) / n_samples
            db = -self.C * np.sum(y[violated]) / n_samples

            self.weights -= self.learning_rate * dW
            self.bias -= self.learning_rate * db

        self.is_fitted = True
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        self._check_is_fitted()
        X = np.asarray(X, dtype=float)
        return X @ self.weights + self.bias

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.sign(self.decision_function(X))

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        y = np.asarray(y, dtype=float)
        if set(np.unique(y)).issubset({0, 1}):
            y = np.where(y <= 0, -1.0, 1.0)
        y_pred = self.predict(X)
        return {"accuracy": accuracy_score(y, y_pred)}

    def get_params(self) -> dict:
        return {"C": self.C, "learning_rate": self.learning_rate, "n_iterations": self.n_iterations}
