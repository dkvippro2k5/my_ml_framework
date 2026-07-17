"""Unit tests for DecisionTree (classification and regression)."""

import unittest
import numpy as np
from models.trees.decision_tree import DecisionTree
from data.datasets import make_classification, make_regression


class TestDecisionTree(unittest.TestCase):
    def test_classification_accuracy(self) -> None:
        """DecisionTree should achieve high accuracy on a well-separated classification problem."""
        X, y = make_classification(n_samples=150, n_features=2, n_classes=2, class_sep=4.0, random_state=1)
        tree = DecisionTree(task="classification", max_depth=5)
        tree.fit(X, y)
        acc = tree.evaluate(X, y)["accuracy"]
        self.assertGreater(acc, 0.85)

    def test_regression_mse_decreases_with_depth(self) -> None:
        """Deeper trees should fit training regression data at least as well as shallow ones."""
        X, y, _ = make_regression(n_samples=150, n_features=2, noise=0.5, random_state=1)
        shallow = DecisionTree(task="regression", max_depth=1).fit(X, y)
        deep = DecisionTree(task="regression", max_depth=6).fit(X, y)

        mse_shallow = shallow.evaluate(X, y)["mse"]
        mse_deep = deep.evaluate(X, y)["mse"]
        self.assertLessEqual(mse_deep, mse_shallow)


if __name__ == "__main__":
    unittest.main()
