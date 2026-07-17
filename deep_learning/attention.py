"""
Scaled Dot-Product Self-Attention layer (the core mechanism behind
Transformers), implemented with batched matrix multiplications.
"""

import numpy as np
from deep_learning.layers import Layer
from deep_learning.initializers import xavier_init
from utils.math_utils import softmax


class SelfAttention(Layer):
    """
    Single-head Scaled Dot-Product Self-Attention. Operates on inputs of
    shape (batch, seq_len, embed_dim).

    Q = X @ Wq, K = X @ Wk, V = X @ Wv
    scores = (Q @ K.T) / sqrt(d_k)
    A = softmax(scores, axis=-1)
    output = A @ V
    """

    def __init__(self, embed_dim: int, d_k: int = None, random_state: int = None) -> None:
        super().__init__()
        self.trainable = True
        self.embed_dim = embed_dim
        self.d_k = d_k or embed_dim

        rng = np.random.default_rng(random_state)
        self.Wq = xavier_init(embed_dim, self.d_k, rng)
        self.Wk = xavier_init(embed_dim, self.d_k, rng)
        self.Wv = xavier_init(embed_dim, self.d_k, rng)

        self.dWq: np.ndarray = None
        self.dWk: np.ndarray = None
        self.dWv: np.ndarray = None

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        self.inputs = inputs  # (batch, seq_len, embed_dim)

        self.Q = inputs @ self.Wq   # (batch, seq_len, d_k)
        self.K = inputs @ self.Wk
        self.V = inputs @ self.Wv

        scores = self.Q @ np.transpose(self.K, (0, 2, 1)) / np.sqrt(self.d_k)  # (batch, seq_len, seq_len)
        self.attn_weights = softmax(scores, axis=-1)

        output = self.attn_weights @ self.V  # (batch, seq_len, d_k)
        return output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """
        dV = A.T @ grad_output
        dA = grad_output @ V.T
        dscores = softmax_backward(dA, A)   (Jacobian-vector product of softmax)
        dQ = dscores @ K / sqrt(d_k)
        dK = dscores.T @ Q / sqrt(d_k)
        dX = dQ @ Wq.T + dK @ Wk.T + dV @ Wv.T
        """
        batch = self.inputs.shape[0]

        dV = np.transpose(self.attn_weights, (0, 2, 1)) @ grad_output          # (batch, seq_len, d_k)
        dA = grad_output @ np.transpose(self.V, (0, 2, 1))                     # (batch, seq_len, seq_len)

        # softmax Jacobian-vector product per row
        dot = np.sum(dA * self.attn_weights, axis=-1, keepdims=True)
        dscores = self.attn_weights * (dA - dot)

        dQ = (dscores @ self.K) / np.sqrt(self.d_k)
        dK = (np.transpose(dscores, (0, 2, 1)) @ self.Q) / np.sqrt(self.d_k)

        self.dWq = np.tensordot(self.inputs, dQ, axes=([0, 1], [0, 1]))
        self.dWk = np.tensordot(self.inputs, dK, axes=([0, 1], [0, 1]))
        self.dWv = np.tensordot(self.inputs, dV, axes=([0, 1], [0, 1]))

        dX = dQ @ self.Wq.T + dK @ self.Wk.T + dV @ self.Wv.T
        return dX

    def get_params(self) -> dict:
        return {"Wq": self.Wq, "Wk": self.Wk, "Wv": self.Wv}

    def get_grads(self) -> dict:
        return {"Wq": self.dWq, "Wk": self.dWk, "Wv": self.dWv}
