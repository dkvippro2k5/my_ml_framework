"""
unsupervised/dim_reduction/t_sne.py
======================================
A from-scratch, simplified implementation of t-SNE (t-Distributed
Stochastic Neighbor Embedding) for 2D/3D visualization of high-dimensional
data, using gradient descent on the KL-divergence between high- and
low-dimensional neighbor probability distributions.
"""

import numpy as np
from core.base_model import BaseModel
from core.exceptions import InvalidParameterError
from utils.distances import euclidean_distance


class TSNE(BaseModel):
    """
    Simplified t-SNE for nonlinear dimensionality reduction (typically to
    2 or 3 dimensions for visualization).

    High-dim similarities (Gaussian, per-point perplexity-tuned sigma):
        p_j|i = exp(-||x_i - x_j||^2 / (2*sigma_i^2)) / sum_{k!=i} exp(...)
        p_ij  = (p_j|i + p_i|j) / (2n)
    Low-dim similarities (Student-t, 1 df):
        q_ij = (1 + ||y_i - y_j||^2)^-1 / sum_{k!=l} (1 + ||y_k - y_l||^2)^-1
    Objective: minimize KL(P || Q) via gradient descent on Y.
    """

    def __init__(self, n_components: int = 2, perplexity: float = 30.0,
                 learning_rate: float = 200.0, n_iterations: int = 500,
                 random_state: int = None) -> None:
        super().__init__()
        if n_components <= 0:
            raise InvalidParameterError("n_components must be positive.")
        self.n_components = n_components
        self.perplexity = perplexity
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.random_state = random_state
        self._rng = np.random.default_rng(random_state)

        self.embedding_: np.ndarray = None

    def _compute_p_joint(self, X: np.ndarray) -> np.ndarray:
        """
        Binary-search each point's Gaussian bandwidth sigma_i so that the
        conditional distribution p_j|i has entropy matching log(perplexity),
        then symmetrize into the joint distribution P.
        """
        n = X.shape[0]
        sq_dist = euclidean_distance(X, X) ** 2
        target_entropy = np.log(self.perplexity)

        P_cond = np.zeros((n, n))
        for i in range(n):
            dist_i = sq_dist[i].copy()
            dist_i[i] = np.inf  # exclude self

            sigma_lo, sigma_hi = 1e-4, 1e4
            for _ in range(50):  # binary search for sigma_i
                sigma = (sigma_lo + sigma_hi) / 2
                probs = np.exp(-dist_i / (2 * sigma ** 2))
                probs[i] = 0
                probs_sum = probs.sum()
                if probs_sum == 0:
                    sigma_lo = sigma
                    continue
                probs /= probs_sum
                entropy = -np.sum(probs[probs > 0] * np.log(probs[probs > 0]))
                if entropy > target_entropy:
                    sigma_hi = sigma
                else:
                    sigma_lo = sigma

            P_cond[i] = probs

        P = (P_cond + P_cond.T) / (2 * n)  # symmetrize
        P = np.maximum(P, 1e-12)
        return P

    def fit(self, X: np.ndarray, y: np.ndarray = None) -> "TSNE":
        X = np.asarray(X, dtype=float)
        n = X.shape[0]

        P = self._compute_p_joint(X)
        Y = self._rng.normal(0, 1e-4, size=(n, self.n_components))

        for _ in range(self.n_iterations):
            sq_dist_y = euclidean_distance(Y, Y) ** 2
            inv_dist = 1.0 / (1.0 + sq_dist_y)
            np.fill_diagonal(inv_dist, 0.0)
            Q = inv_dist / np.sum(inv_dist)
            Q = np.maximum(Q, 1e-12)

            PQ_diff = P - Q  # (n, n)
            # dY_i = 4 * sum_j (p_ij - q_ij) * (y_i - y_j) * (1 + ||y_i-y_j||^2)^-1
            grad = np.zeros_like(Y)
            for i in range(n):
                diff = Y[i] - Y             # (n, n_components)
                coeff = (PQ_diff[i] * inv_dist[i])[:, np.newaxis]  # (n, 1)
                grad[i] = 4.0 * np.sum(coeff * diff, axis=0)

            Y -= self.learning_rate * grad

        self.embedding_ = Y
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """t-SNE has no out-of-sample projection; returns the fit-time embedding."""
        self._check_is_fitted()
        return self.embedding_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).embedding_

    def evaluate(self, X: np.ndarray, y: np.ndarray = None) -> dict:
        self._check_is_fitted()
        return {"n_samples": self.embedding_.shape[0], "n_components": self.embedding_.shape[1]}

    def get_params(self) -> dict:
        return {
            "n_components": self.n_components,
            "perplexity": self.perplexity,
            "learning_rate": self.learning_rate,
            "n_iterations": self.n_iterations,
        }
