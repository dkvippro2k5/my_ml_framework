"""
models/linear/linear_regression.py
=====================================
Ordinary Least Squares Linear Regression trained via (batch) Gradient
Descent, implemented from scratch on top of `BaseModel`.
"""

import numpy as np
from core.base_model import BaseModel
from core.exceptions import InvalidParameterError
from data.metrics import mean_squared_error, r2_score


class LinearRegression(BaseModel):
    """
    Linear Regression: y_hat = X @ w + b, fit by minimizing Mean Squared
    Error using batch Gradient Descent.
    """

    def __init__(self, learning_rate: float = 0.01, n_iterations: int = 1000,
                 fit_intercept: bool = True) -> None:
        super().__init__()
        if learning_rate <= 0:
            raise InvalidParameterError("learning_rate must be positive.")
        if n_iterations <= 0:
            raise InvalidParameterError("n_iterations must be a positive integer.")

        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.fit_intercept = fit_intercept

        self.weights: np.ndarray = None
        self.bias: float = 0.0
        self.loss_history: list = []

    def _compute_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """MSE = (1/n) * sum((y_hat - y)^2)"""
        return float(np.mean((y_pred - y_true) ** 2))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegression":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n_samples, n_features = X.shape

        self.weights = np.zeros(n_features)
        self.bias = 0.0
        self.loss_history = []

        for _ in range(self.n_iterations):
            y_pred = X @ self.weights + (self.bias if self.fit_intercept else 0.0)

            loss = self._compute_loss(y, y_pred)
            self.loss_history.append(loss)

            error = y_pred - y

            dW = (2.0 / n_samples) * (X.T @ error)
            db = (2.0 / n_samples) * np.sum(error)

            self.weights -= self.learning_rate * dW
            if self.fit_intercept:
                self.bias -= self.learning_rate * db

        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        self._check_is_fitted()
        X = np.asarray(X, dtype=float)
        return X @ self.weights + self.bias

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        y_pred = self.predict(X)
        return {
            "mse": mean_squared_error(y, y_pred),
            "r2": r2_score(y, y_pred),
        }

    def get_params(self) -> dict:
        return {
            "learning_rate": self.learning_rate,
            "n_iterations": self.n_iterations,
            "fit_intercept": self.fit_intercept,
        }
