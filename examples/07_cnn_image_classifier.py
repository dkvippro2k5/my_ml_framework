"""
examples/07_cnn_image_classifier.py
======================================
Demonstrates the Conv2D + MaxPool2D layers from the Deep Learning engine
by building a small CNN and training it on synthetic "image-like" data
(random 8x8x1 patterns with a learnable class-dependent structure), since
the framework has no external dataset dependency.

Run: python examples/07_cnn_image_classifier.py
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from deep_learning.conv import Conv2D, MaxPool2D
from deep_learning.activation_functions import ReLU, Sigmoid
from deep_learning.layers import Dense
from deep_learning.loss_functions import BinaryCrossEntropyLoss
from deep_learning.optimizers import Adam
from deep_learning.neural_network import NeuralNetwork


class Flatten:
    """Lightweight reshape 'layer' (not registered as trainable) used to
    bridge the 4D Conv/Pool output into the 2D input Dense layers expect."""

    def __init__(self):
        self.trainable = False
        self._input_shape = None

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        self._input_shape = inputs.shape
        return inputs.reshape(inputs.shape[0], -1)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        return grad_output.reshape(self._input_shape)


def make_synthetic_images(n_samples: int = 200, size: int = 8, random_state: int = 0):
    """
    Generate two visually distinguishable synthetic image classes:
    class 0 has a bright vertical stripe, class 1 has a bright horizontal
    stripe, both embedded in Gaussian noise.
    """
    rng = np.random.default_rng(random_state)
    X = rng.normal(0, 0.2, size=(n_samples, size, size, 1))
    y = rng.integers(0, 2, size=n_samples)

    mid = size // 2
    for i in range(n_samples):
        if y[i] == 0:
            X[i, :, mid, 0] += 2.0   # vertical stripe
        else:
            X[i, mid, :, 0] += 2.0   # horizontal stripe

    return X, y.reshape(-1, 1).astype(float)


def main():
    X, y = make_synthetic_images(n_samples=200, size=8, random_state=3)
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    net = NeuralNetwork(
        layers=[
            Conv2D(in_channels=1, out_channels=4, kernel_size=3, random_state=0),
            ReLU(),
            MaxPool2D(pool_size=2),
            Flatten(),
            Dense(input_dim=4 * 3 * 3, output_dim=16, init="he", random_state=1),
            ReLU(),
            Dense(input_dim=16, output_dim=1, init="xavier", random_state=2),
            Sigmoid(),
        ],
        loss=BinaryCrossEntropyLoss(),
        optimizer=Adam(learning_rate=0.01),
    )

    net.fit(X_train, y_train, epochs=20, batch_size=16, verbose=True)

    preds = (net.predict(X_test) >= 0.5).astype(int)
    acc = np.mean(preds == y_test)
    print(f"\nTest accuracy: {acc:.4f}")


if __name__ == "__main__":
    main()
