"""Unit tests for utils.distances and utils.math_utils."""

import unittest
import numpy as np
from utils.distances import euclidean_distance, manhattan_distance, cosine_similarity
from utils.math_utils import sigmoid, softmax, one_hot_encode


class TestDistances(unittest.TestCase):
    def test_euclidean_point_to_matrix(self) -> None:
        """Euclidean distance from a single point to a matrix of points should match manual computation."""
        point = np.array([0.0, 0.0])
        matrix = np.array([[3.0, 4.0], [0.0, 0.0]])
        dist = euclidean_distance(point, matrix)
        np.testing.assert_allclose(dist, [5.0, 0.0])

    def test_manhattan_distance(self) -> None:
        """Manhattan distance should sum absolute coordinate differences."""
        x = np.array([1.0, 1.0])
        y = np.array([[4.0, 5.0]])
        dist = manhattan_distance(x, y)
        np.testing.assert_allclose(dist, [3.0 + 4.0])

    def test_cosine_similarity_identical_vectors(self) -> None:
        """Cosine similarity of a vector with itself should be 1.0."""
        x = np.array([1.0, 2.0, 3.0])
        sim = cosine_similarity(x, x)
        self.assertAlmostEqual(float(np.asarray(sim).reshape(-1)[0]), 1.0, places=6)


class TestMathUtils(unittest.TestCase):
    def test_sigmoid_bounds(self) -> None:
        """Sigmoid output should always lie within [0, 1], with sigmoid(0) == 0.5."""
        # Note: at very large |z| (e.g. |z|=100), float64 underflow makes the
        # true mathematical value indistinguishable from 0.0/1.0, so we assert
        # the (looser, still-correct) closed interval [0, 1] instead of (0, 1).
        z = np.array([-100.0, 0.0, 100.0])
        out = sigmoid(z)
        self.assertTrue(np.all(out >= 0) and np.all(out <= 1))
        self.assertAlmostEqual(out[1], 0.5, places=6)

    def test_softmax_sums_to_one(self) -> None:
        """Softmax output rows should always sum to 1."""
        z = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
        out = softmax(z, axis=-1)
        np.testing.assert_allclose(np.sum(out, axis=-1), [1.0, 1.0])

    def test_one_hot_encode(self) -> None:
        """One-hot encoding should place a single 1 in the correct column per row."""
        y = np.array([0, 2, 1])
        one_hot = one_hot_encode(y, n_classes=3)
        expected = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]])
        np.testing.assert_array_equal(one_hot, expected)


if __name__ == "__main__":
    unittest.main()
