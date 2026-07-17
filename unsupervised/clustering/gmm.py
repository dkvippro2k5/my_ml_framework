"""
unsupervised/clustering/gmm.py
=================================
Gaussian Mixture Model clustering fit via the Expectation-Maximization
(EM) algorithm, using diagonal-covariance Gaussians for tractable,
vectorized computation.
"""

import numpy as np
from core.base_model import BaseModel
from core.exceptions import InvalidParameterError


class GaussianMixture(BaseModel):
    """
    Gaussian Mixture Model (diagonal covariance), fit with EM.

    Model: p(x) = sum_k pi_k * N(x | mu_k, diag(sigma_k^2))

    E-step: gamma(z_ik) = pi_k * N(x_i | mu_k, sigma_k^2) / sum_j pi_j * N(x_i | mu_j, sigma_j^2)

    M-step:
        N_k    = sum_i gamma(z_ik)
        pi_k   = N_k / n_samples
        mu_k   = (1/N_k) * sum_i gamma(z_ik) * x_i
        sigma_k^2 = (1/N_k) * sum_i gamma(z_ik) * (x_i - mu_k)^2
    """

    def __init__(self, n_components: int = 3, max_iters: int = 100, tol: float = 1e-4,
                 random_state: int = None) -> None:
        super().__init__()
        if n_components <= 0:
            raise InvalidParameterError("n_components must be positive.")

        self.n_components = n_components
        self.max_iters = max_iters
        self.tol = tol
        self.random_state = random_state
        self._rng = np.random.default_rng(random_state)

        self.means_: np.ndarray = None
        self.vars_: np.ndarray = None
        self.weights_: np.ndarray = None
        self.log_likelihood_history_: list = []

    def _gaussian_pdf(self, X: np.ndarray, mean: np.ndarray, var: np.ndarray) -> np.ndarray:
        """Diagonal-covariance Gaussian density; computed in log-space then exponentiated for numerical stability."""
        eps = 1e-6
        var = var + eps
        log_prob = -0.5 * np.sum(np.log(2 * np.pi * var) + ((X - mean) ** 2) / var, axis=1)
        return np.exp(log_prob)

    def fit(self, X: np.ndarray, y: np.ndarray = None) -> "GaussianMixture":
        X = np.asarray(X, dtype=float)
        n_samples, n_features = X.shape
        K = self.n_components

        init_idx = self._rng.choice(n_samples, size=K, replace=False)
        self.means_ = X[init_idx].copy()
        self.vars_ = np.tile(np.var(X, axis=0), (K, 1))
        self.weights_ = np.full(K, 1.0 / K)

        self.log_likelihood_history_ = []
        prev_log_likelihood = -np.inf

        for _ in range(self.max_iters):
            # E-step: responsibilities
            weighted_pdfs = np.column_stack([
                self.weights_[k] * self._gaussian_pdf(X, self.means_[k], self.vars_[k])
                for k in range(K)
            ])  # (n_samples, K)

            total_prob = np.sum(weighted_pdfs, axis=1, keepdims=True)
            total_prob[total_prob == 0] = 1e-12
            responsibilities = weighted_pdfs / total_prob  # gamma(z_ik)

            log_likelihood = float(np.sum(np.log(total_prob.flatten() + 1e-12)))
            self.log_likelihood_history_.append(log_likelihood)

            # M-step: update pi_k, mu_k, sigma_k^2
            N_k = np.sum(responsibilities, axis=0)  # (K,)
            N_k_safe = np.where(N_k == 0, 1e-12, N_k)

            self.weights_ = N_k / n_samples
            self.means_ = (responsibilities.T @ X) / N_k_safe[:, np.newaxis]

            for k in range(K):
                diff = X - self.means_[k]
                self.vars_[k] = (responsibilities[:, k] @ (diff ** 2)) / N_k_safe[k]

            if abs(log_likelihood - prev_log_likelihood) < self.tol:
                break
            prev_log_likelihood = log_likelihood

        self.is_fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Posterior responsibility gamma(z_ik) for every component."""
        self._check_is_fitted()
        X = np.asarray(X, dtype=float)
        weighted_pdfs = np.column_stack([
            self.weights_[k] * self._gaussian_pdf(X, self.means_[k], self.vars_[k])
            for k in range(self.n_components)
        ])
        total = np.sum(weighted_pdfs, axis=1, keepdims=True)
        total[total == 0] = 1e-12
        return weighted_pdfs / total

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def evaluate(self, X: np.ndarray, y: np.ndarray = None) -> dict:
        self._check_is_fitted()
        return {"log_likelihood": self.log_likelihood_history_[-1] if self.log_likelihood_history_ else None}

    def get_params(self) -> dict:
        return {"n_components": self.n_components, "max_iters": self.max_iters, "tol": self.tol}
