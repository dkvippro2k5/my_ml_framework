"""
models/linear/logistic.py
============================
Binary Logistic Regression trained via batch Gradient Descent, using the
Binary Cross-Entropy loss.
"""

import numpy as np
from core.base_model import BaseModel
from core.exceptions import InvalidParameterError
from utils.math_utils import sigmoid
from data.metrics import accuracy_score, precision_score, recall_score, f1_score


class LogisticRegression(BaseModel):
    """
    Binary Logistic Regression: p(y=1|x) = sigmoid(X @ w + b), trained by
    minimizing Binary Cross-Entropy loss with batch Gradient Descent.
    """

    def __init__(self, learning_rate: float = 0.01, n_iterations: int = 1000,
                 fit_intercept: bool = True, threshold: float = 0.5) -> None:
        super().__init__()
        if learning_rate <= 0:
            raise InvalidParameterError("learning_rate must be positive.")
        if n_iterations <= 0:
            raise InvalidParameterError("n_iterations must be a positive integer.")

        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.fit_intercept = fit_intercept
        self.threshold = threshold

        self.weights: np.ndarray = None
        self.bias: float = 0.0
        self.loss_history: list = []

    def _compute_loss(self, y_true: np.ndarray, y_prob: np.ndarray) -> float:
        """BCE = -(1/n) * sum(y*log(p) + (1-y)*log(1-p))"""
        eps = 1e-12  # clip probabilities away from {0, 1} to avoid log(0)
        p = np.clip(y_prob, eps, 1 - eps)
        return float(-np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p)))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegression":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n_samples, n_features = X.shape

        self.weights = np.zeros(n_features)
        self.bias = 0.0
        self.loss_history = []

        for _ in range(self.n_iterations):
            z = X @ self.weights + (self.bias if self.fit_intercept else 0.0)
            p = sigmoid(z)

            loss = self._compute_loss(y, p)
            self.loss_history.append(loss)

            error = p - y

            dW = (1.0 / n_samples) * (X.T @ error)
            db = (1.0 / n_samples) * np.sum(error)

            self.weights -= self.learning_rate * dW
            if self.fit_intercept:
                self.bias -= self.learning_rate * db

        self.is_fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self._check_is_fitted()
        X = np.asarray(X, dtype=float)
        return sigmoid(X @ self.weights + self.bias)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return (probs >= self.threshold).astype(int)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        y_pred = self.predict(X)
        return {
            "accuracy": accuracy_score(y, y_pred),
            "precision": precision_score(y, y_pred, average="binary"),
            "recall": recall_score(y, y_pred, average="binary"),
            "f1": f1_score(y, y_pred, average="binary"),
        }

    def get_params(self) -> dict:
        return {
            "learning_rate": self.learning_rate,
            "n_iterations": self.n_iterations,
            "fit_intercept": self.fit_intercept,
            "threshold": self.threshold,
        }
