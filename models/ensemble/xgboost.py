"""
models/ensemble/xgboost.py
=============================
GradientBoostedTrees: a simplified, from-scratch Gradient Boosting
implementation in the spirit of XGBoost, using regression trees fit to
the (negative) gradient of the loss at each boosting stage. Supports
regression (Squared Error) and binary classification (Log Loss).

Named `xgboost.py` per the requested project tree, but this is an
educational re-implementation of the core Gradient Boosting algorithm —
it does not use, wrap, or depend on the real `xgboost` package.
"""

import numpy as np
from core.base_model import BaseModel
from core.exceptions import InvalidParameterError
from models.trees.decision_tree import DecisionTree
from utils.math_utils import sigmoid
from data.metrics import accuracy_score, mean_squared_error


class GradientBoostedTrees(BaseModel):
    """
    Gradient Boosted Trees ensemble.

    Math
    ----
    F_0(x) = initial guess, then for m = 1..M:
        r_i = -dL/dF(x_i)   (pseudo-residual)
        h_m = a regression tree fit to (X, r)
        F_m(x) = F_(m-1)(x) + learning_rate * h_m(x)
    """

    def __init__(self, n_estimators: int = 50, learning_rate: float = 0.1,
                 max_depth: int = 3, task: str = "regression") -> None:
        super().__init__()
        if n_estimators <= 0:
            raise InvalidParameterError("n_estimators must be positive.")
        if learning_rate <= 0:
            raise InvalidParameterError("learning_rate must be positive.")
        if task not in ("regression", "classification"):
            raise InvalidParameterError("task must be 'regression' or 'classification'.")

        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.task = task

        self.trees: list = []
        self.init_prediction_: float = 0.0
        self.loss_history: list = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientBoostedTrees":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n_samples = X.shape[0]

        if self.task == "regression":
            self.init_prediction_ = float(np.mean(y))
        else:
            p = np.clip(np.mean(y), 1e-6, 1 - 1e-6)
            self.init_prediction_ = float(np.log(p / (1 - p)))

        F = np.full(n_samples, self.init_prediction_)
        self.trees = []
        self.loss_history = []

        for _ in range(self.n_estimators):
            if self.task == "regression":
                residual = y - F
                loss = float(np.mean(0.5 * (y - F) ** 2))
            else:
                prob = sigmoid(F)
                residual = y - prob
                eps = 1e-12
                loss = float(-np.mean(y * np.log(prob + eps) + (1 - y) * np.log(1 - prob + eps)))

            self.loss_history.append(loss)

            tree = DecisionTree(task="regression", max_depth=self.max_depth, min_samples_split=2)
            tree.fit(X, residual)
            update = tree.predict(X)

            F += self.learning_rate * update
            self.trees.append(tree)

        self.is_fitted = True
        return self

    def _raw_predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        F = np.full(X.shape[0], self.init_prediction_)
        for tree in self.trees:
            F += self.learning_rate * tree.predict(X)
        return F

    def predict(self, X: np.ndarray) -> np.ndarray:
        self._check_is_fitted()
        F = self._raw_predict(X)
        if self.task == "regression":
            return F
        return (sigmoid(F) >= 0.5).astype(int)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        y_pred = self.predict(X)
        if self.task == "regression":
            return {"mse": mean_squared_error(y, y_pred)}
        return {"accuracy": accuracy_score(y, y_pred)}

    def get_params(self) -> dict:
        return {
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "task": self.task,
        }
