"""
Custom exception hierarchy used across my_ml_framework.
"""


class MLFrameworkError(Exception):
    """Base class for all custom exceptions raised by my_ml_framework."""
    pass


class NotFittedError(MLFrameworkError):
    def __init__(self, message: str = "This estimator is not fitted yet. "
                                        "Call 'fit' before using this method."):
        super().__init__(message)


class ConvergenceWarning(MLFrameworkError):
    def __init__(self, message: str = "The algorithm did not converge within "
                                        "the maximum number of iterations."):
        super().__init__(message)


class DimensionMismatchError(MLFrameworkError):
    def __init__(self, message: str = "Input dimensions are incompatible."):
        super().__init__(message)


class InvalidParameterError(MLFrameworkError):
    def __init__(self, message: str = "Invalid parameter value supplied."):
        super().__init__(message)
