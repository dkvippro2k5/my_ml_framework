"""
models/naive_bayes/gaussian_nb.py
====================================
Gaussian Naive Bayes classifier for continuous features, assuming each
feature is conditionally independent and normally distributed within
each class.
"""

import numpy as np
from core.base_model import BaseModel
from data.metrics import accuracy_score


class GaussianNB(BaseModel):
    """
    Gaussian Naive Bayes classifier.

    Math
    ----
    Bayes' rule:  P(y|x) proportional-to P(y) * prod_i P(x_i | y)
    log P(y|x) ~ log P(y) + sum_i log P(x_i | y)  (log-space to avoid underflow)
    """

    def __init__(self, var_smoothing: float = 1e-9) -> None:
        super().__init__()
        self.var_smoothing = var_smoothing
        self.classes_: np.ndarray = None
        self.mean_: dict = None
        self.var_: dict = None
        self.priors_: dict = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianNB":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        self.classes_ = np.unique(y)
        self.mean_, self.var_, self.priors_ = {}, {}, {}

        n_samples = X.shape[0]
        max_var = np.var(X, axis=0).max() if X.size else 0.0
        eps = self.var_smoothing * max_var  # avoids division by zero for zero-variance features

        for c in self.classes_:
            X_c = X[y == c]
            self.mean_[c] = np.mean(X_c, axis=0)
            self.var_[c] = np.var(X_c, axis=0) + eps
            self.priors_[c] = X_c.shape[0] / n_samples

        self.is_fitted = True
        return self

    def _log_gaussian_likelihood(self, X: np.ndarray, c) -> np.ndarray:
        """log P(x_i|c) = -0.5*log(2*pi*var_c_i) - (x_i - mean_c_i)^2 / (2*var_c_i)"""
        mean, var = self.mean_[c], self.var_[c]
        log_prob = -0.5 * np.log(2 * np.pi * var) - ((X - mean) ** 2) / (2 * var)
        return np.sum(log_prob, axis=1)

    def predict_log_proba(self, X: np.ndarray) -> np.ndarray:
        self._check_is_fitted()
        X = np.asarray(X, dtype=float)
        log_probs = np.column_stack([
            np.log(self.priors_[c]) + self._log_gaussian_likelihood(X, c)
            for c in self.classes_
        ])
        return log_probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        log_probs = self.predict_log_proba(X)
        return self.classes_[np.argmax(log_probs, axis=1)]

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        y_pred = self.predict(X)
        return {"accuracy": accuracy_score(y, y_pred)}

    def get_params(self) -> dict:
        return {"var_smoothing": self.var_smoothing}
