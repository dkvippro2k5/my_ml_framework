"""
Vectorized distance / similarity functions implemented with pure numpy
matrix operations (no Python-level loops over samples).

All functions support two calling modes:
  1. point vs. matrix  -> x: (n_features,), Y: (m_samples, n_features)  -> (m_samples,)
  2. matrix vs. matrix -> X: (n_samples, n_features), Y: (m_samples, n_features)
                          -> (n_samples, m_samples) pairwise distance matrix
"""

import numpy as np


def _ensure_2d(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    return a


def euclidean_distance(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """
    d(x, y) = sqrt( sum_i (x_i - y_i)^2 ), vectorized via
    ||x - y||^2 = ||x||^2 + ||y||^2 - 2 * x . y
    """
    X = _ensure_2d(X)
    Y = _ensure_2d(Y)

    X_sq = np.sum(X ** 2, axis=1, keepdims=True)
    Y_sq = np.sum(Y ** 2, axis=1, keepdims=True).T
    cross = X @ Y.T

    sq_dist = X_sq + Y_sq - 2 * cross
    sq_dist = np.maximum(sq_dist, 0.0)  # guard against tiny negative values from fp error
    dist = np.sqrt(sq_dist)

    return dist[0] if dist.shape[0] == 1 else dist


def manhattan_distance(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """d(x, y) = sum_i |x_i - y_i|"""
    X = _ensure_2d(X)
    Y = _ensure_2d(Y)

    diff = X[:, np.newaxis, :] - Y[np.newaxis, :, :]
    dist = np.sum(np.abs(diff), axis=-1)

    return dist[0] if dist.shape[0] == 1 else dist


def cosine_similarity(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """cos_sim(x, y) = (x . y) / (||x|| * ||y||)"""
    X = _ensure_2d(X)
    Y = _ensure_2d(Y)

    eps = 1e-12  # avoid division by zero for zero-vectors
    X_norm = X / (np.linalg.norm(X, axis=1, keepdims=True) + eps)
    Y_norm = Y / (np.linalg.norm(Y, axis=1, keepdims=True) + eps)

    sim = X_norm @ Y_norm.T
    return sim[0] if sim.shape[0] == 1 else sim


def cosine_distance(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Cosine distance = 1 - cosine_similarity."""
    return 1.0 - cosine_similarity(X, Y)
