"""Unit tests for data.preprocessing transformers."""

import unittest
import numpy as np
from data.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder, handle_missing_values


class TestPreprocessing(unittest.TestCase):
    def test_standard_scaler_zero_mean_unit_var(self) -> None:
        """After StandardScaler, each feature should have ~zero mean and ~unit variance."""
        X = np.random.default_rng(0).normal(5, 3, size=(200, 4))
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        np.testing.assert_allclose(np.mean(X_scaled, axis=0), np.zeros(4), atol=1e-8)
        np.testing.assert_allclose(np.std(X_scaled, axis=0), np.ones(4), atol=1e-8)

    def test_minmax_scaler_range(self) -> None:
        """After MinMaxScaler, all values should lie within [0, 1]."""
        X = np.random.default_rng(1).uniform(-10, 50, size=(100, 3))
        scaler = MinMaxScaler(feature_range=(0.0, 1.0))
        X_scaled = scaler.fit_transform(X)
        self.assertTrue(np.all(X_scaled >= -1e-9) and np.all(X_scaled <= 1 + 1e-9))

    def test_label_encoder_roundtrip(self) -> None:
        """LabelEncoder should correctly recover original labels via inverse_transform."""
        labels = ["cat", "dog", "cat", "bird", "dog"]
        encoder = LabelEncoder()
        encoded = encoder.fit_transform(labels)
        decoded = encoder.inverse_transform(encoded)
        self.assertListEqual(list(decoded), labels)

    def test_handle_missing_values_mean(self) -> None:
        """Missing values (NaN) should be replaced by the column mean."""
        X = np.array([[1.0, np.nan], [3.0, 2.0], [5.0, 4.0]])
        X_filled = handle_missing_values(X, strategy="mean")
        self.assertFalse(np.isnan(X_filled).any())
        self.assertAlmostEqual(X_filled[0, 1], 3.0)  # mean of [2.0, 4.0]


if __name__ == "__main__":
    unittest.main()
