"""Unit tests for clustering algorithms: KMeans, DBSCAN, GaussianMixture, HierarchicalClustering."""

import unittest
import numpy as np
from unsupervised.clustering.kmeans import KMeans
from unsupervised.clustering.dbscan import DBSCAN
from unsupervised.clustering.gmm import GaussianMixture
from unsupervised.clustering.hierarchical import HierarchicalClustering
from data.datasets import make_blobs


class TestClustering(unittest.TestCase):
    def setUp(self) -> None:
        self.X, self.y_true = make_blobs(n_samples=90, n_features=2, centers=3,
                                          cluster_std=0.5, random_state=11)

    def test_kmeans_finds_correct_cluster_count(self) -> None:
        """KMeans should assign exactly n_clusters distinct labels."""
        model = KMeans(n_clusters=3, init="k-means++", random_state=11)
        model.fit(self.X)
        self.assertEqual(len(set(model.labels_)), 3)

    def test_kmeans_inertia_decreases_with_more_clusters(self) -> None:
        """Inertia should generally decrease as n_clusters increases."""
        km_few = KMeans(n_clusters=2, random_state=11).fit(self.X)
        km_many = KMeans(n_clusters=5, random_state=11).fit(self.X)
        self.assertLessEqual(km_many.inertia_, km_few.inertia_)

    def test_dbscan_labels_shape(self) -> None:
        """DBSCAN should return one label per sample."""
        model = DBSCAN(eps=1.0, min_samples=3)
        model.fit(self.X)
        self.assertEqual(model.labels_.shape[0], self.X.shape[0])

    def test_gmm_responsibilities_sum_to_one(self) -> None:
        """GMM predict_proba rows should sum to 1 (valid probability distribution)."""
        model = GaussianMixture(n_components=3, random_state=11)
        model.fit(self.X)
        probs = model.predict_proba(self.X)
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(self.X.shape[0]), atol=1e-6)

    def test_hierarchical_cluster_count(self) -> None:
        """Hierarchical clustering should stop merging at the requested n_clusters."""
        model = HierarchicalClustering(n_clusters=3, linkage="average")
        model.fit(self.X)
        self.assertEqual(len(set(model.labels_)), 3)


if __name__ == "__main__":
    unittest.main()
