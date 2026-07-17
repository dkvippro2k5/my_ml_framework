"""
models/linear/elastic_net.py
==============================
Elastic Net Regression: combines both L1 (Lasso) and L2 (Ridge) penalties,
controlled by a mixing ratio `l1_ratio`.
"""

import numpy as np
from models.linear.linear_regression import LinearRegression
from core.exceptions import InvalidParameterError


class ElasticNetRegression(LinearRegression):
    """
    Elastic Net Regression: minimizes MSE + a weighted mix of L1 and L2
    penalties. l1_ratio=1 -> pure Lasso, l1_ratio=0 -> pure Ridge.
    L(w, b) = (1/n)*sum((y_hat-y)^2) + alpha*l1_ratio*sum(|w_i|) + alpha*(1-l1_ratio)*sum(w_i^2)
    """

    def __init__(self, learning_rate: float = 0.01, n_iterations: int = 1000,
                 fit_intercept: bool = True, alpha: float = 1.0,
                 l1_ratio: float = 0.5) -> None:
        super().__init__(learning_rate=learning_rate, n_iterations=n_iterations,
                          fit_intercept=fit_intercept)
        if alpha < 0:
            raise InvalidParameterError("alpha must be >= 0.")
        if not (0.0 <= l1_ratio <= 1.0):
            raise InvalidParameterError("l1_ratio must be in [0, 1].")
        self.alpha = alpha
        self.l1_ratio = l1_ratio

    def _compute_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        mse = float(np.mean((y_pred - y_true) ** 2))
        l1 = self.alpha * self.l1_ratio * np.sum(np.abs(self.weights))
        l2 = self.alpha * (1 - self.l1_ratio) * np.sum(self.weights ** 2)
        return mse + l1 + l2

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ElasticNetRegression":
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

            dW = ((2.0 / n_samples) * (X.T @ error)
                  + self.alpha * self.l1_ratio * np.sign(self.weights)
                  + 2.0 * self.alpha * (1 - self.l1_ratio) * self.weights)
            db = (2.0 / n_samples) * np.sum(error)

            self.weights -= self.learning_rate * dW
            if self.fit_intercept:
                self.bias -= self.learning_rate * db

        self.is_fitted = True
        return self

    def get_params(self) -> dict:
        params = super().get_params()
        params["alpha"] = self.alpha
        params["l1_ratio"] = self.l1_ratio
        return params
