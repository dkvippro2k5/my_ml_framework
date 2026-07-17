"""
OOP-style, sklearn-like preprocessing transformers. Every transformer
exposes a fit/transform/fit_transform interface and stores the statistics
learned at fit-time as instance attributes (mirroring the fit/predict
contract used by BaseModel, but for data transforms rather than models).
"""

import numpy as np
from core.exceptions import NotFittedError, DimensionMismatchError


class Scaler:
    """Base class for feature scalers, defining the fit/transform contract."""

    def __init__(self) -> None:
        self.is_fitted = False

    def fit(self, X: np.ndarray) -> "Scaler":
        raise NotImplementedError

    def transform(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _check_is_fitted(self) -> None:
        if not self.is_fitted:
            raise NotFittedError(f"{self.__class__.__name__} must be fitted before transform.")


class StandardScaler(Scaler):
    """
    z = (x - mu) / sigma
    """
    def __init__(self) -> None:
        super().__init__()
        self.mean_: np.ndarray = None
        self.std_: np.ndarray = None

    def fit(self, X: np.ndarray) -> "StandardScaler":
        X = np.asarray(X, dtype=float)
        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.std(X, axis=0)
        self.std_[self.std_ == 0] = 1.0  # avoid division by zero for constant columns
        self.is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        self._check_is_fitted()
        X = np.asarray(X, dtype=float)
        return (X - self.mean_) / self.std_

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        self._check_is_fitted()
        return X * self.std_ + self.mean_


class MinMaxScaler(Scaler):
    """
    x_scaled = (x - min) / (max - min) * (range_max - range_min) + range_min
    """

    def __init__(self, feature_range: tuple = (0.0, 1.0)) -> None:
        super().__init__()
        self.feature_range = feature_range
        self.min_: np.ndarray = None
        self.max_: np.ndarray = None

    def fit(self, X: np.ndarray) -> "MinMaxScaler":
        X = np.asarray(X, dtype=float)
        self.min_ = np.min(X, axis=0)
        self.max_ = np.max(X, axis=0)
        self.is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        self._check_is_fitted()
        X = np.asarray(X, dtype=float)
        data_range = self.max_ - self.min_
        data_range[data_range == 0] = 1.0
        X_std = (X - self.min_) / data_range
        r_min, r_max = self.feature_range
        return X_std * (r_max - r_min) + r_min

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        self._check_is_fitted()
        r_min, r_max = self.feature_range
        X_std = (X - r_min) / (r_max - r_min)
        return X_std * (self.max_ - self.min_) + self.min_


class LabelEncoder:
    """
    Encode categorical (string or arbitrary hashable) labels as integers
    0..n_classes-1, and back.
    """

    def __init__(self) -> None:
        self.classes_: np.ndarray = None
        self._class_to_index: dict = None
        self.is_fitted = False

    def fit(self, y) -> "LabelEncoder":
        self.classes_ = np.array(sorted(set(y)))
        self._class_to_index = {c: i for i, c in enumerate(self.classes_)}
        self.is_fitted = True
        return self

    def transform(self, y) -> np.ndarray:
        if not self.is_fitted:
            raise NotFittedError("LabelEncoder must be fitted before transform.")
        return np.array([self._class_to_index[label] for label in y], dtype=int)

    def fit_transform(self, y) -> np.ndarray:
        return self.fit(y).transform(y)

    def inverse_transform(self, y_encoded: np.ndarray):
        if not self.is_fitted:
            raise NotFittedError("LabelEncoder must be fitted before inverse_transform.")
        return np.array([self.classes_[i] for i in y_encoded])


def handle_missing_values(X: np.ndarray, strategy: str = "mean") -> np.ndarray:
    """
    Impute missing values (represented as np.nan) in a numeric feature
    matrix using a per-column statistic.
    """
    X = np.array(X, dtype=float, copy=True)
    n_features = X.shape[1]

    for j in range(n_features):
        col = X[:, j]
        mask = np.isnan(col)
        if not mask.any():
            continue
        valid = col[~mask]
        if valid.size == 0:
            fill_value = 0.0
        elif strategy == "mean":
            fill_value = np.mean(valid)
        elif strategy == "median":
            fill_value = np.median(valid)
        elif strategy == "most_frequent":
            values, counts = np.unique(valid, return_counts=True)
            fill_value = values[np.argmax(counts)]
        elif strategy == "zero":
            fill_value = 0.0
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
        col[mask] = fill_value
        X[:, j] = col

    return X
