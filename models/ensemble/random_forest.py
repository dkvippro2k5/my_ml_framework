"""
models/ensemble/random_forest.py
===================================
Random Forest: a bagging ensemble of Decision Trees, each trained on a
bootstrap sample of the data with a random subset of features considered
at each split (feature bagging), reducing variance versus a single tree.
"""

import numpy as np
from core.base_model import BaseModel
from core.exceptions import InvalidParameterError
from models.trees.decision_tree import DecisionTree
from data.metrics import accuracy_score, mean_squared_error


class RandomForest(BaseModel):
    """Random Forest ensemble (bagging + feature subsampling of Decision Trees)."""

    def __init__(self, n_estimators: int = 10, task: str = "classification",
                 max_depth: int = 5, min_samples_split: int = 2,
                 max_features="sqrt", random_state: int = None) -> None:
        super().__init__()
        if n_estimators <= 0:
            raise InvalidParameterError("n_estimators must be positive.")
        if task not in ("classification", "regression"):
            raise InvalidParameterError("task must be 'classification' or 'regression'.")

        self.n_estimators = n_estimators
        self.task = task
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state
        self._rng = np.random.default_rng(random_state)

        self.trees: list = []

    def _resolve_max_features(self, n_features: int) -> int:
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if self.max_features == "log2":
            return max(1, int(np.log2(n_features)))
        if isinstance(self.max_features, int):
            return min(self.max_features, n_features)
        return n_features

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForest":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n_samples, n_features = X.shape
        n_feat_split = self._resolve_max_features(n_features)

        self.trees = []
        for i in range(self.n_estimators):
            bootstrap_idx = self._rng.integers(0, n_samples, size=n_samples)
            X_boot, y_boot = X[bootstrap_idx], y[bootstrap_idx]

            tree = DecisionTree(task=self.task, max_depth=self.max_depth,
                                 min_samples_split=self.min_samples_split,
                                 n_features_split=n_feat_split,
                                 random_state=None if self.random_state is None else self.random_state + i)
            tree.fit(X_boot, y_boot)
            self.trees.append(tree)

        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        self._check_is_fitted()
        X = np.asarray(X, dtype=float)

        all_preds = np.array([tree.predict(X) for tree in self.trees])

        if self.task == "regression":
            return np.mean(all_preds, axis=0)

        predictions = np.empty(X.shape[0], dtype=all_preds.dtype)
        for i in range(X.shape[0]):
            values, counts = np.unique(all_preds[:, i], return_counts=True)
            predictions[i] = values[np.argmax(counts)]
        return predictions

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        y_pred = self.predict(X)
        if self.task == "classification":
            return {"accuracy": accuracy_score(y, y_pred)}
        return {"mse": mean_squared_error(y, y_pred)}

    def get_params(self) -> dict:
        return {
            "n_estimators": self.n_estimators,
            "task": self.task,
            "max_depth": self.max_depth,
            "max_features": self.max_features,
        }
