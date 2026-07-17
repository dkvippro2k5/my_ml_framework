"""
models/anomaly/isolation_forest.py
=====================================
Isolation Forest: an unsupervised anomaly-detection ensemble. Anomalies
are "few and different", so they get isolated (separated into their own
leaf) via fewer random splits than normal points. Anomaly score is based
on the average path length across a forest of random Isolation Trees.
"""

import numpy as np
from core.base_model import BaseModel
from core.exceptions import InvalidParameterError


class _IsolationNode:
    """A node in an Isolation Tree: internal split node or external (leaf) node."""

    def __init__(self, feature_index=None, split_value=None, left=None, right=None, size=0) -> None:
        self.feature_index = feature_index
        self.split_value = split_value
        self.left = left
        self.right = right
        self.size = size  # used for leaf path-length correction

    def is_leaf(self) -> bool:
        return self.left is None and self.right is None


def _c_factor(n: int) -> float:
    """c(n) = 2 * H(n-1) - (2*(n-1)/n): average unsuccessful-search path length in a BST of n nodes."""
    if n <= 1:
        return 0.0
    harmonic = np.log(n - 1) + 0.5772156649
    return 2.0 * harmonic - (2.0 * (n - 1) / n)


class _IsolationTree:
    """A single randomized binary tree used to isolate samples."""

    def __init__(self, max_depth: int, rng: np.random.Generator) -> None:
        self.max_depth = max_depth
        self.rng = rng
        self.root: _IsolationNode = None

    def fit(self, X: np.ndarray, depth: int = 0) -> _IsolationNode:
        n_samples, n_features = X.shape
        if depth >= self.max_depth or n_samples <= 1:
            node = _IsolationNode(size=n_samples)
            if self.root is None:
                self.root = node
            return node

        feature_index = self.rng.integers(0, n_features)
        col = X[:, feature_index]
        min_val, max_val = col.min(), col.max()
        if min_val == max_val:
            node = _IsolationNode(size=n_samples)
            if self.root is None:
                self.root = node
            return node

        split_value = self.rng.uniform(min_val, max_val)
        left_mask = col < split_value

        left_node = self.fit(X[left_mask], depth + 1) if left_mask.any() else _IsolationNode(size=0)
        right_node = self.fit(X[~left_mask], depth + 1) if (~left_mask).any() else _IsolationNode(size=0)

        node = _IsolationNode(feature_index=feature_index, split_value=split_value,
                               left=left_node, right=right_node, size=n_samples)
        if depth == 0:
            self.root = node
        return node

    def path_length(self, x: np.ndarray, node: _IsolationNode = None, depth: int = 0) -> float:
        node = node or self.root
        if node.is_leaf():
            return depth + _c_factor(node.size)
        if x[node.feature_index] < node.split_value:
            return self.path_length(x, node.left, depth + 1)
        return self.path_length(x, node.right, depth + 1)


class IsolationForest(BaseModel):
    """Isolation Forest anomaly detector."""

    def __init__(self, n_estimators: int = 100, max_samples: int = 256,
                 contamination: float = 0.1, random_state: int = None) -> None:
        super().__init__()
        if n_estimators <= 0:
            raise InvalidParameterError("n_estimators must be positive.")
        if not (0 < contamination < 0.5):
            raise InvalidParameterError("contamination must be in (0, 0.5).")

        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.contamination = contamination
        self.random_state = random_state
        self._rng = np.random.default_rng(random_state)

        self.trees: list = []
        self.threshold_: float = None

    def fit(self, X: np.ndarray, y: np.ndarray = None) -> "IsolationForest":
        X = np.asarray(X, dtype=float)
        n_samples = X.shape[0]
        sub_sample_size = min(self.max_samples, n_samples)
        max_depth = int(np.ceil(np.log2(max(sub_sample_size, 2))))

        self.trees = []
        for _ in range(self.n_estimators):
            idx = self._rng.choice(n_samples, size=sub_sample_size, replace=False)
            tree = _IsolationTree(max_depth=max_depth, rng=self._rng)
            tree.fit(X[idx])
            self.trees.append(tree)

        scores = self.decision_function(X)
        self.threshold_ = np.quantile(scores, self.contamination)
        self.is_fitted = True
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """s(x, n) = 2 ^ ( -E[path_length(x)] / c(n) ); close to 1 -> anomaly, close to 0.5 or below -> normal."""
        X = np.asarray(X, dtype=float)
        avg_sub_sample = min(self.max_samples, X.shape[0])
        c_n = _c_factor(avg_sub_sample)

        path_lengths = np.array([
            [tree.path_length(x) for tree in self.trees]
            for x in X
        ])

        mean_path_length = np.mean(path_lengths, axis=1)
        scores = 2.0 ** (-mean_path_length / (c_n + 1e-12))
        return scores

    def predict(self, X: np.ndarray) -> np.ndarray:
        self._check_is_fitted()
        scores = self.decision_function(X)
        return np.where(scores >= self.threshold_, -1, 1)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        from data.metrics import accuracy_score
        y_pred = self.predict(X)
        return {"accuracy": accuracy_score(y, y_pred)}

    def get_params(self) -> dict:
        return {
            "n_estimators": self.n_estimators,
            "max_samples": self.max_samples,
            "contamination": self.contamination,
        }
