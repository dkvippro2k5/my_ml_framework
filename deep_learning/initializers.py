"""
Weight initialization strategies for neural network layers. Proper
initialization scale prevents activations/gradients from vanishing or
exploding as they propagate through deep networks.
"""

import numpy as np


def xavier_init(fan_in: int, fan_out: int, rng: np.random.Generator = None) -> np.ndarray:
    """W ~ Uniform( -sqrt(6/(fan_in+fan_out)), +sqrt(6/(fan_in+fan_out)) )"""
    rng = rng or np.random.default_rng()
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, size=(fan_in, fan_out))


def he_init(fan_in: int, fan_out: int, rng: np.random.Generator = None) -> np.ndarray:
    """W ~ Normal(0, sqrt(2 / fan_in)), suited for ReLU-family activations."""
    rng = rng or np.random.default_rng()
    std = np.sqrt(2.0 / fan_in)
    return rng.normal(0, std, size=(fan_in, fan_out))


def zeros_init(shape: tuple) -> np.ndarray:
    return np.zeros(shape)
