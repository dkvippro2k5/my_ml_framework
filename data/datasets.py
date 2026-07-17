"""
Synthetic dataset generators (regression, classification, clustering,
time-series) implemented with numpy's random number generator, used for
examples, unit tests, and quick experimentation without needing external
datasets.
"""

import numpy as np


def make_regression(n_samples: int = 100, n_features: int = 1, noise: float = 1.0,
                     random_state: int = None):
    """
    Generate a random linear regression problem: y = X @ w_true + bias + noise.
    """
    rng = np.random.default_rng(random_state)
    X = rng.uniform(-5, 5, size=(n_samples, n_features))
    coef = rng.uniform(-3, 3, size=n_features)
    bias = rng.uniform(-2, 2)
    y = X @ coef + bias + rng.normal(0, noise, size=n_samples)
    return X, y, coef


def make_classification(n_samples: int = 100, n_features: int = 2, n_classes: int = 2,
                         class_sep: float = 2.0, random_state: int = None):
    """
    Generate a random classification problem where each class is drawn
    from an isotropic Gaussian blob centered at a distinct random point.
    """
    rng = np.random.default_rng(random_state)
    centers = rng.uniform(-class_sep * n_classes, class_sep * n_classes,
                           size=(n_classes, n_features))

    samples_per_class = n_samples // n_classes
    X_parts, y_parts = [], []
    for c in range(n_classes):
        n = samples_per_class if c < n_classes - 1 else n_samples - samples_per_class * (n_classes - 1)
        X_parts.append(centers[c] + rng.normal(0, 1.0, size=(n, n_features)))
        y_parts.append(np.full(n, c))

    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)

    perm = rng.permutation(n_samples)
    return X[perm], y[perm]


def make_blobs(n_samples: int = 100, n_features: int = 2, centers: int = 3,
                cluster_std: float = 1.0, random_state: int = None):
    """
    Generate isotropic Gaussian blobs, primarily intended for testing
    clustering algorithms (KMeans, DBSCAN, GMM, Hierarchical).
    """
    return make_classification(n_samples=n_samples, n_features=n_features,
                                n_classes=centers, class_sep=3.0 * cluster_std,
                                random_state=random_state)


def make_time_series(n_samples: int = 200, noise: float = 0.5, random_state: int = None) -> np.ndarray:
    """
    Generate a synthetic univariate time series composed of a sine wave
    trend plus Gaussian noise, useful for testing RNN/LSTM examples.
    """
    rng = np.random.default_rng(random_state)
    t = np.arange(n_samples)
    series = np.sin(0.1 * t) + 0.05 * t + rng.normal(0, noise, size=n_samples)
    return series
