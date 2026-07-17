"""Unit tests for data.metrics evaluation functions."""

import unittest
import numpy as np
from data.metrics import (
    mean_squared_error, r2_score, accuracy_score,
    precision_score, recall_score, f1_score, confusion_matrix
)


class TestMetrics(unittest.TestCase):
    def test_mse_zero_for_perfect_predictions(self) -> None:
        """MSE should be exactly 0 when predictions perfectly match targets."""
        y = np.array([1.0, 2.0, 3.0])
        self.assertEqual(mean_squared_error(y, y), 0.0)

    def test_r2_score_perfect_fit(self) -> None:
        """R^2 should be 1.0 for a perfect fit."""
        y = np.array([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(r2_score(y, y), 1.0)

    def test_accuracy_score(self) -> None:
        """Accuracy should equal the fraction of exactly matching labels."""
        y_true = np.array([1, 0, 1, 1])
        y_pred = np.array([1, 0, 0, 1])
        self.assertAlmostEqual(accuracy_score(y_true, y_pred), 0.75)

    def test_precision_recall_f1_binary(self) -> None:
        """Precision, recall, and F1 should be computed correctly for a known binary case."""
        y_true = np.array([1, 1, 0, 0])
        y_pred = np.array([1, 0, 0, 0])
        # TP=1, FP=0, FN=1 -> precision=1.0, recall=0.5, f1=2/3
        self.assertAlmostEqual(precision_score(y_true, y_pred), 1.0)
        self.assertAlmostEqual(recall_score(y_true, y_pred), 0.5)
        self.assertAlmostEqual(f1_score(y_true, y_pred), 2 / 3, places=4)

    def test_confusion_matrix_shape_and_values(self) -> None:
        """Confusion matrix diagonal should count correct predictions per class."""
        y_true = np.array([0, 1, 1, 0])
        y_pred = np.array([0, 1, 0, 0])
        cm = confusion_matrix(y_true, y_pred, n_classes=2)
        self.assertEqual(cm.shape, (2, 2))
        self.assertEqual(cm[0, 0], 2)  # both true-0 predicted correctly
        self.assertEqual(cm[1, 1], 1)  # one true-1 predicted correctly


if __name__ == "__main__":
    unittest.main()
