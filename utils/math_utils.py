"""
General-purpose numerical helper functions (activation-adjacent math,
numerically-stable ops, matrix helpers) shared across models and the
deep_learning engine.
"""

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """
    sigmoid(z) = 1 / (1 + e^-z), computed branch-wise (z >= 0 vs z < 0)
    to avoid overflow from e^-z for very negative z.
    """
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    neg = ~pos
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    exp_z = np.exp(z[neg])
    out[neg] = exp_z / (1.0 + exp_z)
    return out


def softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    """
    softmax(z)_i = e^(z_i - max(z)) / sum_j e^(z_j - max(z))
    Subtracting the max before exponentiating prevents overflow.
    """
    z = np.asarray(z, dtype=float)
    z_shifted = z - np.max(z, axis=axis, keepdims=True)
    exp_z = np.exp(z_shifted)
    return exp_z / np.sum(exp_z, axis=axis, keepdims=True)


def add_bias_term(X: np.ndarray) -> np.ndarray:
    """Prepend a column of ones to X so Xb @ w computes X @ w[1:] + w[0]."""
    n_samples = X.shape[0]
    ones = np.ones((n_samples, 1))
    return np.hstack([ones, X])


def one_hot_encode(y: np.ndarray, n_classes: int = None) -> np.ndarray:
    y = np.asarray(y, dtype=int)
    if n_classes is None:
        n_classes = int(y.max()) + 1
    one_hot = np.zeros((y.shape[0], n_classes))
    one_hot[np.arange(y.shape[0]), y] = 1.0
    return one_hot


def clip_gradients(grad: np.ndarray, max_norm: float = 5.0) -> np.ndarray:
    """if ||g|| > max_norm: g <- g * (max_norm / ||g||)"""
    norm = np.linalg.norm(grad)
    if norm > max_norm:
        grad = grad * (max_norm / (norm + 1e-12))
    return grad


def polynomial_features(X: np.ndarray, degree: int = 2) -> np.ndarray:
    """
    Generate polynomial features up to `degree` for each column of X
    independently (no cross-interaction terms).
    """
    X = np.asarray(X, dtype=float)
    return np.hstack([X ** d for d in range(1, degree + 1)])
