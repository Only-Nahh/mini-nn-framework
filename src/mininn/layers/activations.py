import numpy as np

from mininn.exceptions import ShapeMismatchError
from mininn.layers.base import ActivationLayer, FloatArray


class ReLU(ActivationLayer):
    """ReLU Activation Layer"""

    def forward(self, x: FloatArray) -> FloatArray:
        self._cache = x.copy()
        return np.maximum(0, x)

    def backward(self, grad: FloatArray) -> FloatArray:
        x = self._get_cache()

        if x.shape != grad.shape:
            raise ShapeMismatchError(
                f"ReLU expected shape: {x.shape}, got {grad.shape}"
            )
        res: FloatArray = grad * (x > 0)
        return res

class Sigmoid(ActivationLayer):
    """Sigmoid Activation Layer"""

    def forward(self, x: FloatArray) -> FloatArray:
        y = 1 / (1 + np.exp(-np.clip(x, -500, 500)))
        self._cache = y.copy()
        return y

    def backward(self, grad: FloatArray) -> FloatArray:
        y = self._get_cache()

        if y.shape != grad.shape:
            raise ShapeMismatchError(
                f"Sigmoid expected shape: {y.shape}, got {grad.shape}"
            )
        res: FloatArray = grad * y * (1 - y)
        return res
