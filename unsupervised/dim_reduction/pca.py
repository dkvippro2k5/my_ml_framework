"""
unsupervised/dim_reduction/pca.py
====================================
Principal Component Analysis via eigendecomposition of the covariance
matrix, implemented with numpy linear algebra routines.
"""

import numpy as np
from core.base_model import BaseModel
from core.exceptions import InvalidParameterError


class PCA(BaseModel):
    """
    Principal Component Analysis for linear dimensionality reduction.

    X_c = X - mean(X); C = (1/(n-1)) * X_c.T @ X_c; C @ v_i = lambda_i * v_i
    Top-k eigenvectors (by eigenvalue) -> X_reduced = X_c @ V_k
    """

    def __init__(self, n_components: int) -> None:
        super().__init__()
        if n_components <= 0:
            raise InvalidParameterError("n_components must be positive.")
        self.n_components = n_components

        self.mean_: np.ndarray = None
        self.components_: np.ndarray = None          # shape (n_components, n_features)
        self.explained_variance_: np.ndarray = None
        self.explained_variance_ratio_: np.ndarray = None

    def fit(self, X: np.ndarray, y: np.ndarray = None) -> "PCA":
        X = np.asarray(X, dtype=float)
        self.mean_ = np.mean(X, axis=0)
        X_centered = X - self.mean_

        cov_matrix = (X_centered.T @ X_centered) / (X.shape[0] - 1)

        # eigh (not eig) since the covariance matrix is symmetric, guaranteeing
        # real eigenvalues and orthogonal eigenvectors
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

        # eigh returns ascending order; reverse for descending eigenvalues
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[order]
        eigenvectors = eigenvectors[:, order]

        self.components_ = eigenvectors[:, :self.n_components].T  # (n_components, n_features)
        self.explained_variance_ = eigenvalues[:self.n_components]
        total_variance = np.sum(eigenvalues)
        self.explained_variance_ratio_ = self.explained_variance_ / total_variance if total_variance > 0 else \
            np.zeros(self.n_components)

        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Alias for transform, to satisfy the BaseModel interface."""
        return self.transform(X)

    def transform(self, X: np.ndarray) -> np.ndarray:
        self._check_is_fitted()
        X = np.asarray(X, dtype=float)
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def inverse_transform(self, X_reduced: np.ndarray) -> np.ndarray:
        self._check_is_fitted()
        return X_reduced @ self.components_ + self.mean_

    def evaluate(self, X: np.ndarray, y: np.ndarray = None) -> dict:
        self._check_is_fitted()
        return {"explained_variance_ratio_sum": float(np.sum(self.explained_variance_ratio_))}

    def get_params(self) -> dict:
        return {"n_components": self.n_components}
