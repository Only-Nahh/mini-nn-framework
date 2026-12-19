from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray

type Float64Array = NDArray[np.float64]


class Loss(ABC):
    @abstractmethod
    def forward(self, y_pred: Float64Array, y_true: Float64Array) -> float: ...
    @abstractmethod
    def backward(self, y_pred: Float64Array, y_true: Float64Array) -> Float64Array: ...


class MSELoss(Loss):
    def forward(self, y_pred: Float64Array, y_true: Float64Array) -> float:
        error = y_pred - y_true
        error = error ** 2
        return float(np.mean(error))

    def backward(self, y_pred: Float64Array, y_true: Float64Array) -> Float64Array:
        error = y_pred - y_true
        error = error * 2 / y_pred.size
        return error
