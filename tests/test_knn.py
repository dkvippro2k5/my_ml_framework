"""Unit tests for the K-Nearest Neighbors model."""

import unittest
from models.neighbors.knn import KNN
from data.datasets import make_classification, make_regression


class TestKNN(unittest.TestCase):
    def test_knn_classification(self) -> None:
        """KNN classification should perform well on a well-separated dataset."""
        X, y = make_classification(n_samples=100, n_features=2, n_classes=2, class_sep=4.0, random_state=3)
        model = KNN(k=3, task="classification")
        model.fit(X, y)
        acc = model.evaluate(X, y)["accuracy"]
        self.assertGreater(acc, 0.85)

    def test_knn_regression(self) -> None:
        """KNN regression should fit reasonably well on training data (low MSE relative to variance)."""
        import numpy as np
        X, y, _ = make_regression(n_samples=100, n_features=1, noise=0.2, random_state=3)
        model = KNN(k=3, task="regression")
        model.fit(X, y)
        mse = model.evaluate(X, y)["mse"]
        self.assertLess(mse, np.var(y))


if __name__ == "__main__":
    unittest.main()
