"""Unit tests for the linear SVC model."""

import unittest
from models.svm.svc import SVC
from data.datasets import make_classification


class TestSVC(unittest.TestCase):
    def test_svc_accuracy(self) -> None:
        """SVC should achieve high accuracy on a linearly separable dataset."""
        X, y = make_classification(n_samples=150, n_features=2, n_classes=2, class_sep=5.0, random_state=5)
        model = SVC(C=1.0, learning_rate=0.001, n_iterations=500)
        model.fit(X, y)
        acc = model.evaluate(X, y)["accuracy"]
        self.assertGreater(acc, 0.85)

    def test_loss_decreases(self) -> None:
        """Hinge loss should generally decrease over training iterations."""
        X, y = make_classification(n_samples=100, n_features=2, n_classes=2, class_sep=5.0, random_state=5)
        model = SVC(C=1.0, learning_rate=0.001, n_iterations=300)
        model.fit(X, y)
        self.assertLess(model.loss_history[-1], model.loss_history[0])


if __name__ == "__main__":
    unittest.main()
