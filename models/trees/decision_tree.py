"""
models/trees/decision_tree.py
================================
CART-style Decision Tree supporting both classification (Gini impurity)
and regression (variance reduction), built recursively from scratch.
"""

import numpy as np
from core.base_model import BaseModel
from core.exceptions import InvalidParameterError
from data.metrics import accuracy_score, mean_squared_error


class _Node:
    """Internal split node (feature_index, threshold, left, right) or a leaf node (value set)."""

    def __init__(self, feature_index: int = None, threshold: float = None,
                 left: "_Node" = None, right: "_Node" = None, value=None) -> None:
        self.feature_index = feature_index
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value  # only set for leaf nodes

    def is_leaf(self) -> bool:
        return self.value is not None


class DecisionTree(BaseModel):
    """CART Decision Tree for classification (Gini) or regression (variance reduction)."""

    def __init__(self, task: str = "classification", max_depth: int = 5,
                 min_samples_split: int = 2, n_features_split: int = None,
                 random_state: int = None) -> None:
        super().__init__()
        if task not in ("classification", "regression"):
            raise InvalidParameterError("task must be 'classification' or 'regression'.")
        if max_depth <= 0:
            raise InvalidParameterError("max_depth must be positive.")

        self.task = task
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.n_features_split = n_features_split
        self.random_state = random_state
        self._rng = np.random.default_rng(random_state)
        self.root: _Node = None

    def _gini(self, y: np.ndarray) -> float:
        """Gini impurity: G = 1 - sum(p_c^2) over classes c."""
        if y.size == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        probs = counts / counts.sum()
        return float(1.0 - np.sum(probs ** 2))

    def _variance(self, y: np.ndarray) -> float:
        if y.size == 0:
            return 0.0
        return float(np.var(y))

    def _impurity(self, y: np.ndarray) -> float:
        return self._gini(y) if self.task == "classification" else self._variance(y)

    def _leaf_value(self, y: np.ndarray):
        if self.task == "classification":
            values, counts = np.unique(y, return_counts=True)
            return values[np.argmax(counts)]
        return float(np.mean(y))

    def _best_split(self, X: np.ndarray, y: np.ndarray):
        """gain = impurity(parent) - (n_l/n)*impurity(left) - (n_r/n)*impurity(right)"""
        n_samples, n_features = X.shape
        parent_impurity = self._impurity(y)

        best_gain, best_feat, best_thresh = -np.inf, None, None

        feature_indices = np.arange(n_features)
        if self.n_features_split is not None and self.n_features_split < n_features:
            feature_indices = self._rng.choice(n_features, self.n_features_split, replace=False)

        for feat_idx in feature_indices:
            thresholds = np.unique(X[:, feat_idx])
            for thresh in thresholds:
                left_mask = X[:, feat_idx] <= thresh
                right_mask = ~left_mask
                n_l, n_r = left_mask.sum(), right_mask.sum()
                if n_l == 0 or n_r == 0:
                    continue

                impurity_l = self._impurity(y[left_mask])
                impurity_r = self._impurity(y[right_mask])
                weighted_impurity = (n_l / n_samples) * impurity_l + (n_r / n_samples) * impurity_r
                gain = parent_impurity - weighted_impurity

                if gain > best_gain:
                    best_gain, best_feat, best_thresh = gain, feat_idx, thresh

        return best_feat, best_thresh, best_gain

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int) -> _Node:
        n_samples = X.shape[0]
        n_unique_labels = np.unique(y).size

        if (depth >= self.max_depth or n_samples < self.min_samples_split
                or n_unique_labels == 1):
            return _Node(value=self._leaf_value(y))

        feat_idx, thresh, gain = self._best_split(X, y)
        if feat_idx is None or gain <= 0:
            return _Node(value=self._leaf_value(y))

        left_mask = X[:, feat_idx] <= thresh
        right_mask = ~left_mask

        left_child = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right_child = self._build_tree(X[right_mask], y[right_mask], depth + 1)

        return _Node(feature_index=feat_idx, threshold=thresh, left=left_child, right=right_child)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTree":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.root = self._build_tree(X, y, depth=0)
        self.is_fitted = True
        return self

    def _predict_single(self, x: np.ndarray, node: _Node):
        if node.is_leaf():
            return node.value
        if x[node.feature_index] <= node.threshold:
            return self._predict_single(x, node.left)
        return self._predict_single(x, node.right)

    def predict(self, X: np.ndarray) -> np.ndarray:
        self._check_is_fitted()
        X = np.asarray(X, dtype=float)
        return np.array([self._predict_single(x, self.root) for x in X])

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        y_pred = self.predict(X)
        if self.task == "classification":
            return {"accuracy": accuracy_score(y, y_pred)}
        return {"mse": mean_squared_error(y, y_pred)}

    def get_params(self) -> dict:
        return {
            "task": self.task,
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
        }
