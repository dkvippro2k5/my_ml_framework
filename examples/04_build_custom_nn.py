"""
examples/04_build_custom_nn.py
=================================
Builds a custom multi-layer perceptron (Dense + ReLU + BatchNorm layers)
from the Deep Learning engine primitives and trains it with the Adam
optimizer on a synthetic binary classification task.

Run: python examples/04_build_custom_nn.py
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from data.datasets import make_classification
from data.split import train_test_split
from deep_learning.layers import Dense
from deep_learning.activation_functions import ReLU, Sigmoid
from deep_learning.normalization import BatchNorm
from deep_learning.loss_functions import BinaryCrossEntropyLoss
from deep_learning.optimizers import Adam
from deep_learning.neural_network import NeuralNetwork


def main():
    X, y = make_classification(n_samples=500, n_features=6, n_classes=2, class_sep=1.8, random_state=5)
    y = y.reshape(-1, 1).astype(float)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=5)

    net = NeuralNetwork(
        layers=[
            Dense(input_dim=6, output_dim=16, init="he", random_state=0),
            BatchNorm(n_features=16),
            ReLU(),
            Dense(input_dim=16, output_dim=8, init="he", random_state=1),
            ReLU(),
            Dense(input_dim=8, output_dim=1, init="xavier", random_state=2),
            Sigmoid(),
        ],
        loss=BinaryCrossEntropyLoss(),
        optimizer=Adam(learning_rate=0.01),
    )

    net.fit(X_train, y_train, epochs=100, batch_size=32, verbose=True)

    preds = (net.predict(X_test) >= 0.5).astype(int)
    acc = np.mean(preds == y_test)
    print(f"\nTest accuracy: {acc:.4f}")


if __name__ == "__main__":
    main()
