"""
Utilities for splitting datasets into train/test partitions and generating
K-Fold cross-validation indices, implemented with numpy random permutations
(no external ML library dependency).
"""

import numpy as np


def train_test_split(X: np.ndarray, y: np.ndarray = None, test_size: float = 0.2,
                      shuffle: bool = True, random_state: int = None):
    n_samples = X.shape[0]
    indices = np.arange(n_samples)

    if shuffle:
        rng = np.random.default_rng(random_state)
        rng.shuffle(indices)

    n_test = int(np.ceil(n_samples * test_size))
    test_idx, train_idx = indices[:n_test], indices[n_test:]

    X_train, X_test = X[train_idx], X[test_idx]

    if y is None:
        return X_train, X_test

    y_train, y_test = y[train_idx], y[test_idx]
    return X_train, X_test, y_train, y_test


class KFold:
    """
    K-Fold cross-validator: splits data into `n_splits` consecutive folds,
    each used once as a validation set while the remaining k-1 folds form
    the training set.
    """

    def __init__(self, n_splits: int = 5, shuffle: bool = True, random_state: int = None) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2.")
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def split(self, X: np.ndarray):
        n_samples = X.shape[0]
        indices = np.arange(n_samples)

        if self.shuffle:
            rng = np.random.default_rng(self.random_state)
            rng.shuffle(indices)

        fold_sizes = np.full(self.n_splits, n_samples // self.n_splits, dtype=int)
        fold_sizes[: n_samples % self.n_splits] += 1  # distribute remainder across first folds

        current = 0
        for fold_size in fold_sizes:
            start, stop = current, current + fold_size
            val_idx = indices[start:stop]
            train_idx = np.concatenate([indices[:start], indices[stop:]])
            yield train_idx, val_idx
            current = stop
