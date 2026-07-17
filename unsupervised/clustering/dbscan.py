"""
unsupervised/clustering/dbscan.py
====================================
DBSCAN (Density-Based Spatial Clustering of Applications with Noise):
groups together points that are closely packed, marking points in
low-density regions as noise (-1). Unlike KMeans, does not require
specifying the number of clusters in advance.
"""

import numpy as np
from core.base_model import BaseModel
from core.exceptions import InvalidParameterError
from utils.distances import euclidean_distance


class DBSCAN(BaseModel):
    """
    DBSCAN clustering. labels_ == -1 indicates noise.
    """

    def __init__(self, eps: float = 0.5, min_samples: int = 5) -> None:
        super().__init__()
        if eps <= 0:
            raise InvalidParameterError("eps must be positive.")
        if min_samples <= 0:
            raise InvalidParameterError("min_samples must be positive.")

        self.eps = eps
        self.min_samples = min_samples
        self.labels_: np.ndarray = None

    def fit(self, X: np.ndarray, y: np.ndarray = None) -> "DBSCAN":
        X = np.asarray(X, dtype=float)
        n_samples = X.shape[0]

        dist_matrix = euclidean_distance(X, X)               # (n, n), single vectorized call
        neighbors_matrix = dist_matrix <= self.eps            # boolean adjacency matrix
        neighbor_counts = neighbors_matrix.sum(axis=1)        # includes the point itself

        labels = np.full(n_samples, -1, dtype=int)  # -1 = unvisited / noise by default
        visited = np.zeros(n_samples, dtype=bool)
        cluster_id = 0

        for i in range(n_samples):
            if visited[i]:
                continue
            visited[i] = True

            if neighbor_counts[i] < self.min_samples:
                continue  # not a core point -> stays noise unless later reached by another cluster

            # Start a new cluster and expand via BFS over neighbor sets
            labels[i] = cluster_id
            seed_set = list(np.where(neighbors_matrix[i])[0])

            j = 0
            while j < len(seed_set):
                point = seed_set[j]
                if not visited[point]:
                    visited[point] = True
                    if neighbor_counts[point] >= self.min_samples:
                        # point is itself a core point -> merge its neighbors into the frontier
                        new_neighbors = np.where(neighbors_matrix[point])[0]
                        seed_set.extend(n for n in new_neighbors if n not in seed_set)

                if labels[point] == -1:
                    labels[point] = cluster_id

                j += 1

            cluster_id += 1

        self.labels_ = labels
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """DBSCAN has no natural out-of-sample prediction; returns labels_ from fit-time."""
        self._check_is_fitted()
        return self.labels_

    def evaluate(self, X: np.ndarray, y: np.ndarray = None) -> dict:
        self._check_is_fitted()
        n_clusters = len(set(self.labels_)) - (1 if -1 in self.labels_ else 0)
        noise_ratio = float(np.mean(self.labels_ == -1))
        return {"n_clusters": n_clusters, "noise_ratio": noise_ratio}

    def get_params(self) -> dict:
        return {"eps": self.eps, "min_samples": self.min_samples}
