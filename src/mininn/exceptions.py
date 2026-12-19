"""Custom exceptions hierarchy"""

class MiniNNError(Exception):
    """Base exception for all errors raised."""


class InvalidParameterError(MiniNNError):
    """Raised when a layer or function receives an invalid parameter value."""


class ShapeMismatchError(MiniNNError):
    """Raised when tensor or array shapes are incompatible."""


class ModelNotCompiledError(MiniNNError):
    """Raised when training or evaluating a model before compiling it."""


class InvalidConfigError(MiniNNError):
    """Raised when model or training configuration is invalid."""
    