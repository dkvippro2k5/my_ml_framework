"""Unit tests for ensemble models: RandomForest and AdaBoost."""

import unittest
from models.ensemble.random_forest import RandomForest
from models.ensemble.adaboost import AdaBoost
from data.datasets import make_classification


class TestEnsembleModels(unittest.TestCase):
    def setUp(self) -> None:
        self.X, self.y = make_classification(n_samples=150, n_features=3, n_classes=2,
                                              class_sep=3.0, random_state=7)

    def test_random_forest_accuracy(self) -> None:
        """RandomForest should outperform a chance baseline (0.5) on a separable problem."""
        model = RandomForest(n_estimators=10, task="classification", max_depth=4, random_state=7)
        model.fit(self.X, self.y)
        acc = model.evaluate(self.X, self.y)["accuracy"]
        self.assertGreater(acc, 0.75)

    def test_adaboost_accuracy(self) -> None:
        """AdaBoost should outperform a chance baseline (0.5) on a separable problem."""
        model = AdaBoost(n_estimators=15)
        model.fit(self.X, self.y)
        acc = model.evaluate(self.X, self.y)["accuracy"]
        self.assertGreater(acc, 0.75)


if __name__ == "__main__":
    unittest.main()
