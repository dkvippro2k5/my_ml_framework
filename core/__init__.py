"""Core package: base abstractions and custom exceptions for my_ml_framework."""

from .base_model import BaseModel
from .exceptions import (
    NotFittedError,
    ConvergenceWarning,
    DimensionMismatchError,
    InvalidParameterError,
)

__all__ = [
    "BaseModel",
    "NotFittedError",
    "ConvergenceWarning",
    "DimensionMismatchError",
    "InvalidParameterError",
]
