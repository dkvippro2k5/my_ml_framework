"""
models/neighbors/knn.py
==========================
K-Nearest Neighbors: a lazy, instance-based learner for classification and
regression. "Training" simply stores the data; all computation happens
at predict time, fully vectorized using utils.distances.
"""

import numpy as np
from core.base_model import BaseModel
from core.exceptions import InvalidParameterError
from utils.distances import euclidean_distance
from data.metrics import accuracy_score, mean_squared_error


class KNN(BaseModel):
    """K-Nearest Neighbors estimator for classification or regression."""

    def __init__(self, k: int = 5, task: str = "classification") -> None:
        super().__init__()
        if k <= 0:
            raise InvalidParameterError("k must be a positive integer.")
        if task not in ("classification", "regression"):
            raise InvalidParameterError("task must be 'classification' or 'regression'.")

        self.k = k
        self.task = task
        self.X_train: np.ndarray = None
        self.y_train: np.ndarray = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNN":
        self.X_train = np.asarray(X, dtype=float)
        self.y_train = np.asarray(y)
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        self._check_is_fitted()
        X = np.asarray(X, dtype=float)

        dist_matrix = euclidean_distance(X, self.X_train)
        if dist_matrix.ndim == 1:
            dist_matrix = dist_matrix.reshape(1, -1)

        # argpartition avoids a full sort, O(n) vs O(n log n):
        k_idx = np.argpartition(dist_matrix, kth=min(self.k, dist_matrix.shape[1] - 1), axis=1)[:, :self.k]

        predictions = np.empty(X.shape[0], dtype=self.y_train.dtype)
        for i in range(X.shape[0]):
            neighbor_labels = self.y_train[k_idx[i]]
            if self.task == "classification":
                values, counts = np.unique(neighbor_labels, return_counts=True)
                predictions[i] = values[np.argmax(counts)]
            else:
                predictions[i] = np.mean(neighbor_labels)

        return predictions

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        y_pred = self.predict(X)
        if self.task == "classification":
            return {"accuracy": accuracy_score(y, y_pred)}
        return {"mse": mean_squared_error(y, y_pred)}

    def get_params(self) -> dict:
        return {"k": self.k, "task": self.task}
