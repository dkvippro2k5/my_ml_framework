"""
Evaluation metrics for regression and classification tasks, all
implemented with vectorized numpy operations.
"""

import numpy as np
# Regression metrics

def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    MSE = (1/n) * sum((y_true - y_pred)^2)
    """
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return float(np.mean((y_true - y_pred) ** 2))


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """RMSE = sqrt(MSE)"""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """MAE = (1/n) * sum(|y_true - y_pred|)"""
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    R^2 = 1 - SS_res / SS_tot
    SS_res = sum((y_true - y_pred)^2)
    SS_tot = sum((y_true - mean(y_true))^2)
    """
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        return 0.0
    return float(1.0 - ss_res / ss_tot)

# Classification metrics

def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """accuracy = (# correct predictions) / (# total predictions)"""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(y_true == y_pred))


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = None) -> np.ndarray:
    """
    Build the confusion matrix C where C[i, j] = number of samples with
    true label i predicted as label j.
    """
    y_true, y_pred = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    if n_classes is None:
        n_classes = int(max(y_true.max(), y_pred.max())) + 1

    matrix = np.zeros((n_classes, n_classes), dtype=int)
    # Vectorized bincount trick instead of a per-sample python loop:
    indices = y_true * n_classes + y_pred
    counts = np.bincount(indices, minlength=n_classes * n_classes)
    matrix = counts.reshape(n_classes, n_classes)
    return matrix


def precision_score(y_true: np.ndarray, y_pred: np.ndarray, average: str = "binary", positive_label: int = 1) -> float:
    """
    Precision = TP / (TP + FP)
    """
    y_true, y_pred = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)

    if average == "binary":
        tp = np.sum((y_pred == positive_label) & (y_true == positive_label))
        fp = np.sum((y_pred == positive_label) & (y_true != positive_label))
        return float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0

    classes = np.unique(np.concatenate([y_true, y_pred]))
    scores = []
    for c in classes:
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        scores.append(tp / (tp + fp) if (tp + fp) > 0 else 0.0)
    return float(np.mean(scores))


def recall_score(y_true: np.ndarray, y_pred: np.ndarray, average: str = "binary", positive_label: int = 1) -> float:
    """
    Recall = TP / (TP + FN)
    """
    y_true, y_pred = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)

    if average == "binary":
        tp = np.sum((y_pred == positive_label) & (y_true == positive_label))
        fn = np.sum((y_pred != positive_label) & (y_true == positive_label))
        return float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0

    classes = np.unique(np.concatenate([y_true, y_pred]))
    scores = []
    for c in classes:
        tp = np.sum((y_pred == c) & (y_true == c))
        fn = np.sum((y_pred != c) & (y_true == c))
        scores.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
    return float(np.mean(scores))


def f1_score(y_true: np.ndarray, y_pred: np.ndarray, average: str = "binary", positive_label: int = 1) -> float:
    """
    F1 = 2 * (precision * recall) / (precision + recall)
    """
    p = precision_score(y_true, y_pred, average=average, positive_label=positive_label)
    r = recall_score(y_true, y_pred, average=average, positive_label=positive_label)
    return float(2 * p * r / (p + r)) if (p + r) > 0 else 0.0
