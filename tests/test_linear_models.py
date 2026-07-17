"""
tests/test_linear_models.py
==============================
Unit tests for the linear model family (LinearRegression, Ridge)
using unittest and synthetic linearly-related dummy data.
"""

import unittest
import numpy as np

from models.linear.linear_regression import LinearRegression
from models.linear.ridge import RidgeRegression
from data.datasets import make_regression


class TestLinearModels(unittest.TestCase):
    """Tests covering convergence and correctness of LinearRegression and Ridge."""

    def setUp(self) -> None:
        """Generate a small, low-noise synthetic linear regression dataset."""
        self.X, self.y, self.true_coef = make_regression(
            n_samples=200, n_features=1, noise=0.5, random_state=42
        )

    def test_linear_regression_fit(self) -> None:
        """LinearRegression should converge to weights close to the true coefficients."""
        model = LinearRegression(learning_rate=0.05, n_iterations=2000)
        model.fit(self.X, self.y)

        # Loss should have decreased monotonically-ish (final < initial):
        self.assertLess(model.loss_history[-1], model.loss_history[0])

        # Learned weight should be reasonably close to the true generating weight:
        np.testing.assert_allclose(model.weights, self.true_coef, atol=0.5)

        # R^2 on training data should indicate a good fit:
        metrics = model.evaluate(self.X, self.y)
        self.assertGreater(metrics["r2"], 0.9)

    def test_ridge_regularization(self) -> None:
        """
        Larger L2 regularization strength (alpha) should shrink the
        learned weight norm compared to a smaller/no-regularization fit.
        """
        ridge_weak = RidgeRegression(learning_rate=0.05, n_iterations=2000, alpha=0.0)
        ridge_weak.fit(self.X, self.y)

        ridge_strong = RidgeRegression(learning_rate=0.05, n_iterations=2000, alpha=5.0)
        ridge_strong.fit(self.X, self.y)

        weak_norm = np.linalg.norm(ridge_weak.weights)
        strong_norm = np.linalg.norm(ridge_strong.weights)

        self.assertLess(strong_norm, weak_norm)

    def test_predict_shape(self) -> None:
        """predict() should return an array with shape (n_samples,)."""
        model = LinearRegression(n_iterations=100)
        model.fit(self.X, self.y)
        preds = model.predict(self.X)
        self.assertEqual(preds.shape, (self.X.shape[0],))


if __name__ == "__main__":
    unittest.main()
