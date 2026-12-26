import numpy as np

from mininn.exceptions import ShapeMismatchError
from mininn.layers.base import ActivationLayer, Float64Array


class ReLU(ActivationLayer):
    """ReLU Activation Layer"""

    def forward(self, x: Float64Array) -> Float64Array:
        self._cache = x.copy()
        return np.maximum(0, x)

    def backward(self, grad: Float64Array) -> Float64Array:
        x = self._get_cache()

        if x.shape != grad.shape:
            raise ShapeMismatchError(
                f"ReLU expected shape: {x.shape}, got {grad.shape}"
            )
        res: Float64Array = grad * (x > 0)
        return res

class Sigmoid(ActivationLayer):
    """Sigmoid Activation Layer"""

    def forward(self, x: Float64Array) -> Float64Array:
        y: Float64Array = 1 / (1 + np.exp(-np.clip(x, -500, 500)))
        self._cache = y.copy()
        return y

    def backward(self, grad: Float64Array) -> Float64Array:
        y = self._get_cache()

        if y.shape != grad.shape:
            raise ShapeMismatchError(
                f"Sigmoid expected shape: {y.shape}, got {grad.shape}"
            )
        res: Float64Array = grad * y * (1 - y)
        return res
