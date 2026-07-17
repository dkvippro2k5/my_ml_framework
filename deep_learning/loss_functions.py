"""
Loss functions for the Deep Learning engine, each exposing a `forward`
(compute scalar loss) and `backward` (compute dL/d(y_pred)) method so
they plug directly into the layer-based backpropagation chain.
"""

import numpy as np
from utils.math_utils import softmax


class Loss:
    """Base class for loss functions used to train Sequential networks."""

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        raise NotImplementedError

    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class MSELoss(Loss):
    """L = (1/n) * sum((y_pred - y_true)^2); dL/dy_pred = (2/n) * (y_pred - y_true)"""

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        return float(np.mean((y_pred - y_true) ** 2))

    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        n = y_true.shape[0]
        return (2.0 / n) * (y_pred - y_true)


class BinaryCrossEntropyLoss(Loss):
    """
    Binary Cross-Entropy loss (y_pred assumed to already be sigmoid
    probabilities in (0, 1)).
    L = -(1/n) * sum(y*log(p) + (1-y)*log(1-p))
    dL/dp = (1/n) * ((p - y) / (p * (1 - p)))
    """

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        eps = 1e-12  # clip for numerical stability
        p = np.clip(y_pred, eps, 1 - eps)
        return float(-np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p)))

    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        eps = 1e-12
        p = np.clip(y_pred, eps, 1 - eps)
        n = y_true.shape[0]
        return (1.0 / n) * ((p - y_true) / (p * (1 - p)))


class CrossEntropyLoss(Loss):
    """
    Multi-class Cross-Entropy applied on RAW LOGITS (softmax is computed
    internally). y_true is expected as integer class labels, shape (n_samples,).
    p = softmax(logits); L = -(1/n) * sum(log(p_i, y_i))
    dL/dlogits = (1/n) * (p - one_hot(y_true))  (simplified softmax+CE gradient)
    """

    def forward(self, y_pred_logits: np.ndarray, y_true: np.ndarray) -> float:
        probs = softmax(y_pred_logits, axis=-1)
        n = y_true.shape[0]
        eps = 1e-12
        correct_class_probs = probs[np.arange(n), y_true.astype(int)]
        return float(-np.mean(np.log(correct_class_probs + eps)))

    def backward(self, y_pred_logits: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        probs = softmax(y_pred_logits, axis=-1)
        n = y_true.shape[0]
        one_hot = np.zeros_like(probs)
        one_hot[np.arange(n), y_true.astype(int)] = 1.0
        return (probs - one_hot) / n
