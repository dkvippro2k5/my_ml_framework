"""
models/naive_bayes/multinomial_nb.py
=======================================
Multinomial Naive Bayes classifier for count/frequency features (e.g. Bag
of Words), commonly used for text classification.
"""

import numpy as np
from core.base_model import BaseModel
from data.metrics import accuracy_score


class MultinomialNB(BaseModel):
    """
    Multinomial Naive Bayes classifier.

    Math
    ----
    P(x_i | y) = (count(x_i, y) + alpha) / (sum_i count(x_i, y) + alpha * n_features)
    log P(y|x) ~ log P(y) + sum_i x_i * log P(x_i | y)
    """

    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.classes_: np.ndarray = None
        self.class_log_prior_: np.ndarray = None
        self.feature_log_prob_: np.ndarray = None  # shape (n_classes, n_features)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MultinomialNB":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        n_features = X.shape[1]

        self.class_log_prior_ = np.zeros(n_classes)
        self.feature_log_prob_ = np.zeros((n_classes, n_features))

        for idx, c in enumerate(self.classes_):
            X_c = X[y == c]
            self.class_log_prior_[idx] = np.log(X_c.shape[0] / X.shape[0])

            feature_counts = np.sum(X_c, axis=0)
            total_count = feature_counts.sum()
            smoothed_prob = (feature_counts + self.alpha) / (total_count + self.alpha * n_features)
            self.feature_log_prob_[idx] = np.log(smoothed_prob)

        self.is_fitted = True
        return self

    def predict_log_proba(self, X: np.ndarray) -> np.ndarray:
        self._check_is_fitted()
        X = np.asarray(X, dtype=float)
        return X @ self.feature_log_prob_.T + self.class_log_prior_

    def predict(self, X: np.ndarray) -> np.ndarray:
        log_probs = self.predict_log_proba(X)
        return self.classes_[np.argmax(log_probs, axis=1)]

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        y_pred = self.predict(X)
        return {"accuracy": accuracy_score(y, y_pred)}

    def get_params(self) -> dict:
        return {"alpha": self.alpha}
