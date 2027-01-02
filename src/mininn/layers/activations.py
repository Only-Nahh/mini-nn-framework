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

class Softmax(ActivationLayer):
    """Softmax Activation Layer"""

    def __init__(self, axis: int = 0, name: str | None = None) -> None:
        super().__init__(name)
        self._axis = axis

    def forward(self, x: Float64Array) -> Float64Array:
        if x.ndim not in (1,2):
            raise ShapeMismatchError(
                f"Softmax expected 1D or 2D, got shape {x.shape}"
            )

        shifted: Float64Array = x - np.max(x, axis=self._axis, keepdims=True)
        exp_x: Float64Array = np.exp(shifted)
        y: Float64Array = exp_x / np.sum(exp_x, axis=self._axis, keepdims=True)
        self._cache = y.copy()
        return y

    def backward(self, grad: Float64Array) -> Float64Array:
        y = self._get_cache()

        if y.shape != grad.shape:
            raise ShapeMismatchError(
                f"Sigmoid expected shape: {y.shape}, got {grad.shape}"
            )

        dot: Float64Array = np.sum(grad * y, axis=self._axis, keepdims=True)
        res: Float64Array = y * (grad - dot)
        return res
    