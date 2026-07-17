"""
unsupervised/clustering/hierarchical.py
==========================================
Agglomerative (bottom-up) Hierarchical Clustering with configurable
linkage criteria (single, complete, average), cut at a target number of
clusters.
"""

import numpy as np
from core.base_model import BaseModel
from core.exceptions import InvalidParameterError
from utils.distances import euclidean_distance


class HierarchicalClustering(BaseModel):
    """
    Agglomerative Hierarchical Clustering.

    Linkage (distance between cluster A and B):
        single   : min over pairs (a in A, b in B) of d(a, b)
        complete : max over pairs (a in A, b in B) of d(a, b)
        average  : mean over pairs (a in A, b in B) of d(a, b)
    """

    def __init__(self, n_clusters: int = 2, linkage: str = "average") -> None:
        super().__init__()
        if n_clusters <= 0:
            raise InvalidParameterError("n_clusters must be positive.")
        if linkage not in ("single", "complete", "average"):
            raise InvalidParameterError("linkage must be 'single', 'complete', or 'average'.")

        self.n_clusters = n_clusters
        self.linkage = linkage
        self.labels_: np.ndarray = None

    def fit(self, X: np.ndarray, y: np.ndarray = None) -> "HierarchicalClustering":
        X = np.asarray(X, dtype=float)
        n_samples = X.shape[0]

        dist_matrix = euclidean_distance(X, X)
        np.fill_diagonal(dist_matrix, np.inf)  # never merge a cluster with itself

        # clusters[i] = list of original sample indices currently in cluster i
        clusters = {i: [i] for i in range(n_samples)}
        active = list(range(n_samples))

        # cluster_dist[(i, j)] holds the linkage distance between active clusters i, j
        cluster_dist = dist_matrix.copy()

        while len(active) > self.n_clusters:
            sub = cluster_dist[np.ix_(active, active)]
            i_local, j_local = np.unravel_index(np.argmin(sub), sub.shape)
            ci, cj = active[i_local], active[j_local]
            if ci == cj:
                break

            clusters[ci].extend(clusters[cj])
            del clusters[cj]
            active.remove(cj)

            for ck in active:
                if ck == ci:
                    continue
                pairwise = dist_matrix[np.ix_(clusters[ci], clusters[ck])]
                if self.linkage == "single":
                    new_dist = pairwise.min()
                elif self.linkage == "complete":
                    new_dist = pairwise.max()
                else:  # average
                    new_dist = pairwise.mean()
                cluster_dist[ci, ck] = new_dist
                cluster_dist[ck, ci] = new_dist

        labels = np.empty(n_samples, dtype=int)
        for label, cluster_id in enumerate(active):
            for sample_idx in clusters[cluster_id]:
                labels[sample_idx] = label

        self.labels_ = labels
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """No natural out-of-sample prediction; returns labels from fit-time."""
        self._check_is_fitted()
        return self.labels_

    def evaluate(self, X: np.ndarray, y: np.ndarray = None) -> dict:
        self._check_is_fitted()
        return {"n_clusters": len(set(self.labels_))}

    def get_params(self) -> dict:
        return {"n_clusters": self.n_clusters, "linkage": self.linkage}
