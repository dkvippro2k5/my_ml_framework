"""
models/ensemble/adaboost.py
==============================
AdaBoost (SAMME algorithm) for binary classification: a sequential
boosting ensemble of weak learners (decision stumps), where each new
learner focuses on the samples misclassified by previous learners.
"""

import numpy as np
from core.base_model import BaseModel
from core.exceptions import InvalidParameterError
from data.metrics import accuracy_score


class _DecisionStump:
    """A depth-1 decision tree (single-feature threshold classifier), the
    canonical weak learner used by AdaBoost."""

    def __init__(self) -> None:
        self.feature_index = None
        self.threshold = None
        self.polarity = 1        # 1 or -1: flips which side predicts +1
        self.alpha = None        # this stump's voting weight in the ensemble

    def predict(self, X: np.ndarray) -> np.ndarray:
        n_samples = X.shape[0]
        col = X[:, self.feature_index]
        predictions = np.ones(n_samples)
        if self.polarity == 1:
            predictions[col < self.threshold] = -1
        else:
            predictions[col >= self.threshold] = -1
        return predictions


class AdaBoost(BaseModel):
    """
    AdaBoost binary classifier using decision-stump weak learners.

    Math
    ----
    err_t = sum_i D_t(i) * [h_t(x_i) != y_i]
    alpha_t = 0.5 * ln( (1 - err_t) / err_t )
    D_(t+1)(i) = D_t(i) * exp(-alpha_t * y_i * h_t(x_i)), then re-normalize.
    Final prediction: sign( sum_t alpha_t * h_t(x) )
    """

    def __init__(self, n_estimators: int = 50) -> None:
        super().__init__()
        if n_estimators <= 0:
            raise InvalidParameterError("n_estimators must be positive.")
        self.n_estimators = n_estimators
        self.stumps: list = []

    def _best_stump(self, X: np.ndarray, y: np.ndarray, sample_weights: np.ndarray) -> _DecisionStump:
        n_samples, n_features = X.shape
        best_stump = _DecisionStump()
        min_error = np.inf

        for feat_idx in range(n_features):
            thresholds = np.unique(X[:, feat_idx])
            for thresh in thresholds:
                for polarity in (1, -1):
                    predictions = np.ones(n_samples)
                    if polarity == 1:
                        predictions[X[:, feat_idx] < thresh] = -1
                    else:
                        predictions[X[:, feat_idx] >= thresh] = -1

                    weighted_error = np.sum(sample_weights[predictions != y])

                    if weighted_error < min_error:
                        min_error = weighted_error
                        best_stump.feature_index = feat_idx
                        best_stump.threshold = thresh
                        best_stump.polarity = polarity

        return best_stump, min_error

    def fit(self, X: np.ndarray, y: np.ndarray) -> "AdaBoost":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if set(np.unique(y)).issubset({0, 1}):
            y = np.where(y <= 0, -1.0, 1.0)

        n_samples = X.shape[0]
        sample_weights = np.full(n_samples, 1.0 / n_samples)
        self.stumps = []

        for _ in range(self.n_estimators):
            stump, error = self._best_stump(X, y, sample_weights)
            error = np.clip(error, 1e-10, 1 - 1e-10)  # avoid log(0) / div-by-0

            stump.alpha = 0.5 * np.log((1 - error) / error)

            predictions = stump.predict(X)
            sample_weights *= np.exp(-stump.alpha * y * predictions)
            sample_weights /= np.sum(sample_weights)

            self.stumps.append(stump)

        self.is_fitted = True
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Weighted sum of all stump votes: sum_t alpha_t * h_t(x)."""
        self._check_is_fitted()
        X = np.asarray(X, dtype=float)
        stump_preds = np.array([stump.alpha * stump.predict(X) for stump in self.stumps])
        return np.sum(stump_preds, axis=0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.sign(self.decision_function(X))

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        y = np.asarray(y, dtype=float)
        if set(np.unique(y)).issubset({0, 1}):
            y = np.where(y <= 0, -1.0, 1.0)
        y_pred = self.predict(X)
        return {"accuracy": accuracy_score(y, y_pred)}

    def get_params(self) -> dict:
        return {"n_estimators": self.n_estimators}
