"""
Recurrent layers: a vanilla RNN cell and an LSTM cell, both unrolled over
the time dimension via Backpropagation Through Time (BPTT), implemented
with numpy matrix operations at each timestep.
"""

import numpy as np
from deep_learning.layers import Layer
from deep_learning.initializers import xavier_init
from utils.math_utils import sigmoid


class SimpleRNN(Layer):
    """
    Vanilla RNN, processing sequences of shape (batch, timesteps, input_dim)
    and returning the final hidden state (or the full sequence if
    `return_sequences=True`).

    h_t = tanh(X_t @ Wx + h_(t-1) @ Wh + b)

    Backward (BPTT): gradients accumulate across timesteps since Wx, Wh, b
    are shared (tied) parameters reused at every timestep.
    """

    def __init__(self, input_dim: int, hidden_dim: int, return_sequences: bool = False,
                 random_state: int = None) -> None:
        super().__init__()
        self.trainable = True
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.return_sequences = return_sequences

        rng = np.random.default_rng(random_state)
        self.Wx = xavier_init(input_dim, hidden_dim, rng)
        self.Wh = xavier_init(hidden_dim, hidden_dim, rng)
        self.b = np.zeros((1, hidden_dim))

        self.dWx: np.ndarray = None
        self.dWh: np.ndarray = None
        self.db: np.ndarray = None

        self._cache: list = None

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        batch, T, _ = inputs.shape
        h = np.zeros((batch, self.hidden_dim))
        self._cache = []
        hidden_states = np.zeros((batch, T, self.hidden_dim))

        for t in range(T):
            x_t = inputs[:, t, :]
            h_prev = h
            h = np.tanh(x_t @ self.Wx + h_prev @ self.Wh + self.b)
            self._cache.append((x_t, h_prev, h))
            hidden_states[:, t, :] = h

        self._last_hidden = h
        return hidden_states if self.return_sequences else h

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        T = len(self._cache)
        batch = self._cache[0][0].shape[0]

        self.dWx = np.zeros_like(self.Wx)
        self.dWh = np.zeros_like(self.Wh)
        self.db = np.zeros_like(self.b)
        dX = np.zeros((batch, T, self.input_dim))

        if self.return_sequences:
            dh_next = np.zeros((batch, self.hidden_dim))
        else:
            dh_next = grad_output  # gradient only enters at the final timestep

        for t in reversed(range(T)):
            x_t, h_prev, h_t = self._cache[t]
            dh = dh_next if not self.return_sequences or t == T - 1 else dh_next + grad_output[:, t, :]
            if self.return_sequences and t != T - 1:
                dh = dh_next + grad_output[:, t, :]
            elif self.return_sequences and t == T - 1:
                dh = dh_next + grad_output[:, t, :]

            dz = dh * (1 - h_t ** 2)  # tanh derivative

            self.dWx += x_t.T @ dz
            self.dWh += h_prev.T @ dz
            self.db += np.sum(dz, axis=0, keepdims=True)

            dX[:, t, :] = dz @ self.Wx.T
            dh_next = dz @ self.Wh.T  # gradient flowing to h_(t-1)

        return dX

    def get_params(self) -> dict:
        return {"Wx": self.Wx, "Wh": self.Wh, "b": self.b}

    def get_grads(self) -> dict:
        return {"Wx": self.dWx, "Wh": self.dWh, "b": self.db}


class LSTM(Layer):
    """
    LSTM layer, mitigating vanishing gradients in long sequences via
    gated additive cell-state updates. Per timestep t, with concatenated
    input z_t = [h_(t-1), x_t]:

    f_t = sigmoid(z_t @ Wf + bf)          (forget gate)
    i_t = sigmoid(z_t @ Wi + bi)          (input gate)
    o_t = sigmoid(z_t @ Wo + bo)          (output gate)
    g_t = tanh(z_t @ Wg + bg)             (candidate cell state)
    c_t = f_t * c_(t-1) + i_t * g_t       (new cell state)
    h_t = o_t * tanh(c_t)                 (new hidden state)
    """

    def __init__(self, input_dim: int, hidden_dim: int, return_sequences: bool = False,
                 random_state: int = None) -> None:
        super().__init__()
        self.trainable = True
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.return_sequences = return_sequences
        self.concat_dim = input_dim + hidden_dim

        rng = np.random.default_rng(random_state)
        self.Wf = xavier_init(self.concat_dim, hidden_dim, rng)
        self.Wi = xavier_init(self.concat_dim, hidden_dim, rng)
        self.Wo = xavier_init(self.concat_dim, hidden_dim, rng)
        self.Wg = xavier_init(self.concat_dim, hidden_dim, rng)
        self.bf = np.zeros((1, hidden_dim))
        self.bi = np.zeros((1, hidden_dim))
        self.bo = np.zeros((1, hidden_dim))
        self.bg = np.zeros((1, hidden_dim))

        self.dWf = self.dWi = self.dWo = self.dWg = None
        self.dbf = self.dbi = self.dbo = self.dbg = None
        self._cache: list = None

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        batch, T, _ = inputs.shape
        h = np.zeros((batch, self.hidden_dim))
        c = np.zeros((batch, self.hidden_dim))
        self._cache = []
        hidden_states = np.zeros((batch, T, self.hidden_dim))

        for t in range(T):
            x_t = inputs[:, t, :]
            z = np.hstack([h, x_t])  # concatenated [h_prev, x_t]

            f = sigmoid(z @ self.Wf + self.bf)
            i = sigmoid(z @ self.Wi + self.bi)
            o = sigmoid(z @ self.Wo + self.bo)
            g = np.tanh(z @ self.Wg + self.bg)

            c_prev = c
            c = f * c_prev + i * g
            h = o * np.tanh(c)

            self._cache.append((z, f, i, o, g, c_prev, c, h))
            hidden_states[:, t, :] = h

        self._last_hidden = h
        return hidden_states if self.return_sequences else h

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        T = len(self._cache)
        batch = self._cache[0][0].shape[0]

        self.dWf = np.zeros_like(self.Wf)
        self.dWi = np.zeros_like(self.Wi)
        self.dWo = np.zeros_like(self.Wo)
        self.dWg = np.zeros_like(self.Wg)
        self.dbf = np.zeros_like(self.bf)
        self.dbi = np.zeros_like(self.bi)
        self.dbo = np.zeros_like(self.bo)
        self.dbg = np.zeros_like(self.bg)

        dX = np.zeros((batch, T, self.input_dim))
        dh_next = np.zeros((batch, self.hidden_dim))
        dc_next = np.zeros((batch, self.hidden_dim))

        for t in reversed(range(T)):
            z, f, i, o, g, c_prev, c, h = self._cache[t]

            if self.return_sequences:
                dh = dh_next + grad_output[:, t, :]
            else:
                dh = dh_next + (grad_output if t == T - 1 else 0)

            tanh_c = np.tanh(c)
            do = dh * tanh_c
            dc = dh * o * (1 - tanh_c ** 2) + dc_next

            df = dc * c_prev
            di = dc * g
            dg = dc * i
            dc_prev = dc * f

            # local gate derivatives (sigmoid'(x)=s(1-s), tanh'(x)=1-t^2)
            dz_f = df * f * (1 - f)
            dz_i = di * i * (1 - i)
            dz_o = do * o * (1 - o)
            dz_g = dg * (1 - g ** 2)

            self.dWf += z.T @ dz_f
            self.dWi += z.T @ dz_i
            self.dWo += z.T @ dz_o
            self.dWg += z.T @ dz_g
            self.dbf += np.sum(dz_f, axis=0, keepdims=True)
            self.dbi += np.sum(dz_i, axis=0, keepdims=True)
            self.dbo += np.sum(dz_o, axis=0, keepdims=True)
            self.dbg += np.sum(dz_g, axis=0, keepdims=True)

            dz = dz_f @ self.Wf.T + dz_i @ self.Wi.T + dz_o @ self.Wo.T + dz_g @ self.Wg.T
            dh_prev = dz[:, :self.hidden_dim]
            dx_t = dz[:, self.hidden_dim:]

            dX[:, t, :] = dx_t
            dh_next = dh_prev
            dc_next = dc_prev

        return dX

    def get_params(self) -> dict:
        return {"Wf": self.Wf, "Wi": self.Wi, "Wo": self.Wo, "Wg": self.Wg,
                "bf": self.bf, "bi": self.bi, "bo": self.bo, "bg": self.bg}

    def get_grads(self) -> dict:
        return {"Wf": self.dWf, "Wi": self.dWi, "Wo": self.dWo, "Wg": self.dWg,
                "bf": self.dbf, "bi": self.dbi, "bo": self.dbo, "bg": self.dbg}
