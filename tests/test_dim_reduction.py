"""Unit tests for PCA and TruncatedSVD dimensionality reduction."""

import unittest
import numpy as np
from unsupervised.dim_reduction.pca import PCA
from unsupervised.dim_reduction.svd import TruncatedSVD
from data.datasets import make_blobs


class TestDimReduction(unittest.TestCase):
    def setUp(self) -> None:
        self.X, _ = make_blobs(n_samples=80, n_features=5, centers=3, random_state=13)

    def test_pca_output_shape(self) -> None:
        """PCA should reduce X to exactly n_components columns."""
        model = PCA(n_components=2)
        X_reduced = model.fit_transform(self.X)
        self.assertEqual(X_reduced.shape, (self.X.shape[0], 2))

    def test_pca_explained_variance_ordering(self) -> None:
        """Explained variance should be sorted in descending order."""
        model = PCA(n_components=3).fit(self.X)
        variances = model.explained_variance_
        self.assertTrue(np.all(np.diff(variances) <= 1e-8))

    def test_svd_output_shape(self) -> None:
        """TruncatedSVD should reduce X to exactly n_components columns."""
        model = TruncatedSVD(n_components=2)
        X_reduced = model.fit_transform(self.X)
        self.assertEqual(X_reduced.shape, (self.X.shape[0], 2))


if __name__ == "__main__":
    unittest.main()
