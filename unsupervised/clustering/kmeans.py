"""
unsupervised/clustering/kmeans.py
====================================
K-Means clustering with both random and k-means++ centroid initialization,
implemented on top of BaseModel with utils.distances for vectorized
distance computation.
"""

import numpy as np
from core.base_model import BaseModel
from core.exceptions import InvalidParameterError
from utils.distances import euclidean_distance


class KMeans(BaseModel):
    """
    K-Means clustering.

    J = sum_k sum_{x in cluster k} ||x - centroid_k||^2, minimized
    (approximately) by Lloyd's algorithm.
    """

    def __init__(self, n_clusters: int = 3, max_iters: int = 300, tol: float = 1e-4,
                 init: str = "k-means++", random_state: int = None) -> None:
        super().__init__()
        if n_clusters <= 0:
            raise InvalidParameterError("n_clusters must be positive.")
        if init not in ("random", "k-means++"):
            raise InvalidParameterError("init must be 'random' or 'k-means++'.")

        self.n_clusters = n_clusters
        self.max_iters = max_iters
        self.tol = tol
        self.init = init
        self.random_state = random_state
        self._rng = np.random.default_rng(random_state)

        self.centroids: np.ndarray = None
        self.labels_: np.ndarray = None
        self.inertia_: float = None
        self.n_iter_: int = 0

    def _init_centroids(self, X: np.ndarray) -> np.ndarray:
        n_samples = X.shape[0]

        if self.init == "random":
            idx = self._rng.choice(n_samples, size=self.n_clusters, replace=False)
            return X[idx].copy()

        centroids = np.empty((self.n_clusters, X.shape[1]))
        first_idx = self._rng.integers(0, n_samples)
        centroids[0] = X[first_idx]

        for k in range(1, self.n_clusters):
            dist_to_centroids = euclidean_distance(X, centroids[:k])
            if dist_to_centroids.ndim == 1:
                dist_to_centroids = dist_to_centroids.reshape(-1, 1)
            min_dist = np.min(dist_to_centroids, axis=1)

            # probability of being chosen as next centroid proportional to squared distance
            probs = min_dist ** 2
            probs_sum = probs.sum()
            probs = probs / probs_sum if probs_sum > 0 else np.full(n_samples, 1.0 / n_samples)

            next_idx = self._rng.choice(n_samples, p=probs)
            centroids[k] = X[next_idx]

        return centroids

    def fit(self, X: np.ndarray, y: np.ndarray = None) -> "KMeans":
        X = np.asarray(X, dtype=float)
        self.centroids = self._init_centroids(X)

        for iteration in range(self.max_iters):
            dist_matrix = euclidean_distance(X, self.centroids)
            labels = np.argmin(dist_matrix, axis=1)

            new_centroids = np.empty_like(self.centroids)
            for k in range(self.n_clusters):
                points_in_cluster = X[labels == k]
                if points_in_cluster.shape[0] > 0:
                    new_centroids[k] = points_in_cluster.mean(axis=0)
                else:
                    new_centroids[k] = self.centroids[k]  # keep empty clusters unchanged

            shift = np.linalg.norm(new_centroids - self.centroids)
            self.centroids = new_centroids
            self.n_iter_ = iteration + 1

            if shift < self.tol:
                break

        dist_matrix = euclidean_distance(X, self.centroids)
        self.labels_ = np.argmin(dist_matrix, axis=1)
        self.inertia_ = float(np.sum(np.min(dist_matrix, axis=1) ** 2))
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        self._check_is_fitted()
        X = np.asarray(X, dtype=float)
        dist_matrix = euclidean_distance(X, self.centroids)
        return np.argmin(dist_matrix, axis=1)

    def evaluate(self, X: np.ndarray, y: np.ndarray = None) -> dict:
        self._check_is_fitted()
        X = np.asarray(X, dtype=float)
        dist_matrix = euclidean_distance(X, self.centroids)
        inertia = float(np.sum(np.min(dist_matrix, axis=1) ** 2))
        return {"inertia": inertia}

    def get_params(self) -> dict:
        return {
            "n_clusters": self.n_clusters,
            "max_iters": self.max_iters,
            "tol": self.tol,
            "init": self.init,
        }
