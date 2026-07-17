"""
examples/02_kmeans_vs_dbscan.py
==================================
Compares KMeans (centroid-based, requires n_clusters) against DBSCAN
(density-based, discovers cluster count automatically and flags noise)
on the same synthetic blob dataset.

Run: python examples/02_kmeans_vs_dbscan.py
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.datasets import make_blobs
from unsupervised.clustering.kmeans import KMeans
from unsupervised.clustering.dbscan import DBSCAN


def main():
    X, y_true = make_blobs(n_samples=200, n_features=2, centers=4, cluster_std=0.6, random_state=7)

    print("=== KMeans (k-means++) ===")
    kmeans = KMeans(n_clusters=4, init="k-means++", random_state=7)
    kmeans.fit(X)
    print(f"Clusters found : {len(set(kmeans.labels_))}")
    print(f"Inertia        : {kmeans.inertia_:.3f}")
    print(f"Iterations run : {kmeans.n_iter_}\n")

    print("=== DBSCAN ===")
    dbscan = DBSCAN(eps=0.8, min_samples=5)
    dbscan.fit(X)
    metrics = dbscan.evaluate(X)
    print(f"Clusters found : {metrics['n_clusters']}")
    print(f"Noise ratio    : {metrics['noise_ratio']:.3f}")


if __name__ == "__main__":
    main()
