"""
unsupervised/dim_reduction/svd.py
====================================
Truncated Singular Value Decomposition for dimensionality reduction,
useful for both dense data and (conceptually) sparse text/count matrices
(e.g. Latent Semantic Analysis).
"""

import numpy as np
from core.base_model import BaseModel
from core.exceptions import InvalidParameterError


class TruncatedSVD(BaseModel):
    """
    Truncated SVD: X = U @ Sigma @ V.T, truncated to k -> X_reduced = U_k @ Sigma_k = X @ V_k.
    Unlike PCA, does not center the data.
    """

    def __init__(self, n_components: int) -> None:
        super().__init__()
        if n_components <= 0:
            raise InvalidParameterError("n_components must be positive.")
        self.n_components = n_components

        self.components_: np.ndarray = None       # V_k.T, shape (n_components, n_features)
        self.singular_values_: np.ndarray = None
        self.explained_variance_ratio_: np.ndarray = None

    def fit(self, X: np.ndarray, y: np.ndarray = None) -> "TruncatedSVD":
        X = np.asarray(X, dtype=float)
        U, S, Vt = np.linalg.svd(X, full_matrices=False)

        k = self.n_components
        self.components_ = Vt[:k]              # (k, n_features)
        self.singular_values_ = S[:k]

        total_variance = np.sum(S ** 2)
        self.explained_variance_ratio_ = (S[:k] ** 2) / total_variance if total_variance > 0 else \
            np.zeros(k)

        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Alias for transform, to satisfy the BaseModel interface."""
        return self.transform(X)

    def transform(self, X: np.ndarray) -> np.ndarray:
        self._check_is_fitted()
        X = np.asarray(X, dtype=float)
        return X @ self.components_.T

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def evaluate(self, X: np.ndarray, y: np.ndarray = None) -> dict:
        self._check_is_fitted()
        return {"explained_variance_ratio_sum": float(np.sum(self.explained_variance_ratio_))}

    def get_params(self) -> dict:
        return {"n_components": self.n_components}
