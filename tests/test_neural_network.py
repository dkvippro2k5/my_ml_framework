"""Unit tests for the Deep Learning engine: Dense layer, activations, and NeuralNetwork."""

import unittest
import numpy as np
from deep_learning.layers import Dense
from deep_learning.activation_functions import ReLU, Sigmoid
from deep_learning.loss_functions import MSELoss, BinaryCrossEntropyLoss
from deep_learning.optimizers import SGD, Adam
from deep_learning.neural_network import NeuralNetwork
from data.datasets import make_classification, make_regression


class TestDenseLayer(unittest.TestCase):
    def test_forward_shape(self) -> None:
        """Dense.forward should produce output of shape (batch_size, output_dim)."""
        layer = Dense(input_dim=4, output_dim=3, random_state=0)
        X = np.random.default_rng(0).normal(size=(10, 4))
        out = layer.forward(X)
        self.assertEqual(out.shape, (10, 3))

    def test_backward_grad_shapes(self) -> None:
        """Dense.backward should produce dW/db matching parameter shapes and dX matching input shape."""
        layer = Dense(input_dim=4, output_dim=3, random_state=0)
        X = np.random.default_rng(0).normal(size=(10, 4))
        layer.forward(X)
        grad_output = np.random.default_rng(1).normal(size=(10, 3))
        grad_input = layer.backward(grad_output)

        self.assertEqual(layer.dW.shape, layer.W.shape)
        self.assertEqual(layer.db.shape, layer.b.shape)
        self.assertEqual(grad_input.shape, X.shape)


class TestNeuralNetworkTraining(unittest.TestCase):
    def test_regression_loss_decreases(self) -> None:
        """A small MLP trained with SGD on a regression task should reduce its loss over epochs."""
        X, y, _ = make_regression(n_samples=100, n_features=3, noise=0.3, random_state=2)
        y = y.reshape(-1, 1)

        net = NeuralNetwork(
            layers=[Dense(3, 8, random_state=0), ReLU(), Dense(8, 1, random_state=1)],
            loss=MSELoss(),
            optimizer=SGD(learning_rate=0.01),
        )
        net.fit(X, y, epochs=50, batch_size=20, verbose=False)
        self.assertLess(net.loss_history[-1], net.loss_history[0])

    def test_classification_with_adam(self) -> None:
        """A small MLP trained with Adam on a binary classification task should reach high accuracy."""
        X, y = make_classification(n_samples=150, n_features=3, n_classes=2, class_sep=4.0, random_state=2)
        y = y.reshape(-1, 1).astype(float)

        net = NeuralNetwork(
            layers=[Dense(3, 8, random_state=0), ReLU(), Dense(8, 1, random_state=1), Sigmoid()],
            loss=BinaryCrossEntropyLoss(),
            optimizer=Adam(learning_rate=0.05),
        )
        net.fit(X, y, epochs=80, batch_size=30, verbose=False)

        preds = (net.predict(X) >= 0.5).astype(int)
        acc = np.mean(preds == y)
        self.assertGreater(acc, 0.8)


if __name__ == "__main__":
    unittest.main()
