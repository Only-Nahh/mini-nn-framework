import numpy as np
from numpy.typing import NDArray

from mininn.layers.base import Layer

type Float64Array = NDArray[np.float64]

class Sequential:
    layers: list[Layer]
    def __init__(self, layers: list[Layer]) -> None:
        self.layers = list(layers)

    def forward(self, x: Float64Array) -> Float64Array:
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, grad_output: Float64Array) -> Float64Array:
        grad = grad_output
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def parameters(self) -> list[tuple[Float64Array, Float64Array]]:
        params = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params