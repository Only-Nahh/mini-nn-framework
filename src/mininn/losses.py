"""Loss functions for neural networks."""

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray

type Float64Array = NDArray[np.float64]


class Loss(ABC):
    """Base class for loss functions."""

    @abstractmethod
    def forward(self, y_pred: Float64Array, y_true: Float64Array) -> float:
        """Calculate the loss from predictions and targets."""
        ...

    @abstractmethod
    def backward(self, y_pred: Float64Array, y_true: Float64Array) -> Float64Array:
        """Calculate the gradient of the loss."""
        ...


class MSELoss(Loss):
    """Mean squared error loss."""

    def forward(self, y_pred: Float64Array, y_true: Float64Array) -> float:
        """Return the mean squared prediction error."""
        error = y_pred - y_true
        error = error ** 2
        return float(np.mean(error))

    def backward(self, y_pred: Float64Array, y_true: Float64Array) -> Float64Array:
        """Return the MSE gradient with respect to predictions."""
        error = y_pred - y_true
        error = error * 2 / y_pred.size
        return error
