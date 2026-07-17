"""
models/linear/lasso.py
========================
Lasso Regression (Linear Regression + L1 penalty). The L1 penalty is
non-differentiable at w=0, so we use the subgradient sign(w) in the
gradient-descent update — a common, simple approximation (as opposed to
coordinate descent with soft-thresholding).
"""

import numpy as np
from models.linear.linear_regression import LinearRegression
from core.exceptions import InvalidParameterError


class LassoRegression(LinearRegression):
    """
    Lasso Regression: minimizes MSE + L1 penalty on the weights, which
    encourages sparsity. L(w, b) = (1/n) * sum((y_hat - y)^2) + lambda * sum(|w_i|)
    """

    def __init__(self, learning_rate: float = 0.01, n_iterations: int = 1000,
                 fit_intercept: bool = True, alpha: float = 1.0) -> None:
        super().__init__(learning_rate=learning_rate, n_iterations=n_iterations,
                          fit_intercept=fit_intercept)
        if alpha < 0:
            raise InvalidParameterError("alpha (regularization strength) must be >= 0.")
        self.alpha = alpha

    def _compute_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """MSE + L1 penalty: L = MSE(y, y_hat) + alpha * sum(|w|)"""
        mse = float(np.mean((y_pred - y_true) ** 2))
        l1_penalty = self.alpha * np.sum(np.abs(self.weights))
        return mse + l1_penalty

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LassoRegression":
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

            dW = (2.0 / n_samples) * (X.T @ error) + self.alpha * np.sign(self.weights)
            db = (2.0 / n_samples) * np.sum(error)

            self.weights -= self.learning_rate * dW
            if self.fit_intercept:
                self.bias -= self.learning_rate * db

        self.is_fitted = True
        return self

    def get_params(self) -> dict:
        params = super().get_params()
        params["alpha"] = self.alpha
        return params
