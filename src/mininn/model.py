"""Neural network models."""

import numpy as np
from numpy.typing import NDArray

from mininn.layers.base import Layer

type Float64Array = NDArray[np.float64]

class Sequential:
    """A model that runs layers in sequence."""

    layers: list[Layer]
    def __init__(self, layers: list[Layer]) -> None:
        """Initialize the model with a list of layers."""
        self.layers = list(layers)

    def forward(self, x: Float64Array) -> Float64Array:
        """Pass the input through all layers in order."""
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, grad_output: Float64Array) -> Float64Array:
        """Pass gradients through the layers in reverse order."""
        grad = grad_output
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def parameters(self) -> list[tuple[Float64Array, Float64Array]]:
        """Collect parameters and their gradients from all layers."""
        params = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params
