"""
Defines `BaseModel`, the Abstract Base Class (ABC) that every estimator in
my_ml_framework (linear models, trees, ensembles, clustering, deep learning
wrappers, ...) must inherit from.
"""

from abc import ABC, abstractmethod
import numpy as np


class BaseModel(ABC):
    """
    Abstract Base Class for all machine learning estimators in my_ml_framework.
    Concrete models must implement `fit`, `predict` and `evaluate`.
    """

    def __init__(self) -> None:
        self.is_fitted: bool = False

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray = None) -> "BaseModel":
        raise NotImplementedError

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        raise NotImplementedError

    def _check_is_fitted(self) -> None:
        from core.exceptions import NotFittedError
        if not self.is_fitted:
            raise NotFittedError(
                f"{self.__class__.__name__} is not fitted yet. Call 'fit' first."
            )

    def __repr__(self) -> str:
        params = getattr(self, "get_params", None)
        if callable(params):
            param_str = ", ".join(f"{k}={v!r}" for k, v in self.get_params().items())
        else:
            param_str = ""
        return f"{self.__class__.__name__}({param_str})"
