"""Unit tests for GaussianNB and MultinomialNB."""

import unittest
import numpy as np
from models.naive_bayes.gaussian_nb import GaussianNB
from models.naive_bayes.multinomial_nb import MultinomialNB
from data.datasets import make_classification


class TestNaiveBayes(unittest.TestCase):
    def test_gaussian_nb_accuracy(self) -> None:
        """GaussianNB should perform well on well-separated Gaussian-distributed classes."""
        X, y = make_classification(n_samples=150, n_features=3, n_classes=2, class_sep=4.0, random_state=9)
        model = GaussianNB()
        model.fit(X, y)
        acc = model.evaluate(X, y)["accuracy"]
        self.assertGreater(acc, 0.85)

    def test_multinomial_nb_on_counts(self) -> None:
        """MultinomialNB should separate two classes with clearly distinct token-count patterns."""
        rng = np.random.default_rng(0)
        X_class0 = rng.poisson(lam=[5, 1, 1], size=(30, 3))
        X_class1 = rng.poisson(lam=[1, 1, 5], size=(30, 3))
        X = np.vstack([X_class0, X_class1]).astype(float)
        y = np.array([0] * 30 + [1] * 30)

        model = MultinomialNB(alpha=1.0)
        model.fit(X, y)
        acc = model.evaluate(X, y)["accuracy"]
        self.assertGreater(acc, 0.85)


if __name__ == "__main__":
    unittest.main()
