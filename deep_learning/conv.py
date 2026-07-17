"""
2D Convolutional and Max-Pooling layers for building CNNs, implemented
via numpy `as_strided` sliding-window views to avoid explicit Python
loops over spatial positions (only loops over the small kernel window
and channels remain).
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from deep_learning.layers import Layer
from deep_learning.initializers import he_init


class Conv2D(Layer):
    """
    2D Convolutional layer (valid padding, single stride) operating on
    inputs of shape (batch, height, width, in_channels).

    Z[:, i, j, k] = sum_{di, dj, c} X[:, i+di, j+dj, c] * W[di, dj, c, k] + b[k]
    i.e. a valid-mode cross-correlation, computed here via a vectorized
    sliding-window "im2col"-style tensordot rather than four nested loops.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 random_state: int = None) -> None:
        super().__init__()
        self.trainable = True
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

        rng = np.random.default_rng(random_state)
        fan_in = in_channels * kernel_size * kernel_size
        # He init, reshaped to the 4D kernel tensor (kh, kw, in_c, out_c)
        self.W = he_init(fan_in, out_channels, rng).reshape(kernel_size, kernel_size, in_channels, out_channels)
        self.b = np.zeros((out_channels,))

        self.dW: np.ndarray = None
        self.db: np.ndarray = None
        self._windows = None

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        self.inputs = inputs
        batch, H, W_dim, C = inputs.shape
        k = self.kernel_size
        out_h, out_w = H - k + 1, W_dim - k + 1

        # sliding_window_view over axes (1, 2) appends the two window dims at
        # the end, giving shape (batch, out_h, out_w, C, k, k); reorder to
        # (batch, out_h, out_w, k, k, C) to align with the kernel's axis order.
        windows = sliding_window_view(inputs, (k, k), axis=(1, 2))
        windows = np.transpose(windows, (0, 1, 2, 4, 5, 3))
        self._windows = windows

        # tensordot over (k, k, C) axes of windows against (kh, kw, in_c) axes of W
        out = np.tensordot(windows, self.W, axes=([3, 4, 5], [0, 1, 2]))
        out += self.b
        return out

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """
        dW[di,dj,c,k] = sum over batch,out_h,out_w of windows[...,di,dj,c] * grad_output[...,k]
        db[k]         = sum over batch,out_h,out_w of grad_output[...,k]
        dX            = full correlation of grad_output with the (spatially flipped) kernel
                        (implemented here by zero-padding grad_output and re-using the
                        sliding-window + tensordot trick with a flipped kernel)
        """
        k = self.kernel_size
        self.dW = np.tensordot(self._windows, grad_output, axes=([0, 1, 2], [0, 1, 2]))
        self.db = np.sum(grad_output, axis=(0, 1, 2))

        # full convolution for dX: pad grad_output, flip kernel spatially, correlate
        pad = k - 1
        grad_padded = np.pad(grad_output, ((0, 0), (pad, pad), (pad, pad), (0, 0)))
        W_flipped = self.W[::-1, ::-1, :, :]
        W_flipped_t = np.transpose(W_flipped, (0, 1, 3, 2))  # (k, k, out_c, in_c)

        windows_grad = sliding_window_view(grad_padded, (k, k), axis=(1, 2))
        windows_grad = np.transpose(windows_grad, (0, 1, 2, 4, 5, 3))

        dX = np.tensordot(windows_grad, W_flipped_t, axes=([3, 4, 5], [0, 1, 2]))
        return dX

    def get_params(self) -> dict:
        return {"W": self.W, "b": self.b}

    def get_grads(self) -> dict:
        return {"W": self.dW, "b": self.db}


class MaxPool2D(Layer):
    """
    2D Max-Pooling layer (non-overlapping windows, valid padding).
    backward routes gradient only to the position that achieved the max
    (the "max-unpooling" scatter operation), zero elsewhere.
    """

    def __init__(self, pool_size: int = 2) -> None:
        super().__init__()
        self.pool_size = pool_size
        self._input_shape = None
        self._max_mask = None

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        self._input_shape = inputs.shape
        batch, H, W, C = inputs.shape
        p = self.pool_size
        out_h, out_w = H // p, W // p

        # reshape into non-overlapping blocks: (batch, out_h, p, out_w, p, C)
        cropped = inputs[:, :out_h * p, :out_w * p, :]
        reshaped = cropped.reshape(batch, out_h, p, out_w, p, C)

        out = reshaped.max(axis=(2, 4))

        # mark the max position within each window, for backward()
        out_broadcast = out[:, :, np.newaxis, :, np.newaxis, :]
        self._max_mask = (reshaped == out_broadcast)

        return out

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        batch, out_h, out_w, C = grad_output.shape
        p = self.pool_size

        grad_broadcast = grad_output[:, :, np.newaxis, :, np.newaxis, :]
        grad_windows = self._max_mask * grad_broadcast  # route gradient only through the max position

        dX_cropped = grad_windows.reshape(batch, out_h * p, out_w * p, C)

        dX = np.zeros(self._input_shape)
        dX[:, :out_h * p, :out_w * p, :] = dX_cropped
        return dX
