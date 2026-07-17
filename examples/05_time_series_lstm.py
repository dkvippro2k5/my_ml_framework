"""
examples/05_time_series_lstm.py
==================================
Demonstrates the LSTM recurrent layer on a synthetic univariate time
series forecasting task: predict the next value given a sliding window
of past values.

Run: python examples/05_time_series_lstm.py
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from data.datasets import make_time_series
from deep_learning.recurrent import LSTM
from deep_learning.layers import Dense
from deep_learning.loss_functions import MSELoss
from deep_learning.optimizers import Adam
from deep_learning.neural_network import NeuralNetwork


def make_windows(series: np.ndarray, window_size: int = 10):
    """Slice a 1D series into (X, y) sliding-window supervised pairs."""
    X, y = [], []
    for i in range(len(series) - window_size):
        X.append(series[i:i + window_size])
        y.append(series[i + window_size])
    X = np.array(X)[:, :, np.newaxis]  # shape (n_samples, window_size, 1) for the LSTM
    y = np.array(y).reshape(-1, 1)
    return X, y


def main():
    series = make_time_series(n_samples=300, noise=0.3, random_state=1)
    # Normalize the series to help optimization:
    series = (series - series.mean()) / series.std()

    window_size = 10
    X, y = make_windows(series, window_size=window_size)

    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    net = NeuralNetwork(
        layers=[
            LSTM(input_dim=1, hidden_dim=16, return_sequences=False, random_state=0),
            Dense(input_dim=16, output_dim=1, init="xavier", random_state=1),
        ],
        loss=MSELoss(),
        optimizer=Adam(learning_rate=0.01),
    )

    net.fit(X_train, y_train, epochs=30, batch_size=16, verbose=True)

    preds = net.predict(X_test)
    test_mse = float(np.mean((preds - y_test) ** 2))
    print(f"\nTest MSE: {test_mse:.4f}")


if __name__ == "__main__":
    main()
