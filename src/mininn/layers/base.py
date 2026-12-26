"""Base classes for neural network layers."""

from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from mininn.exceptions import MiniNNError

type Float64Array = NDArray[np.float64]

class Layer(ABC):
    """Base abstract Layer Class for all NN layers"""
    _layer_count: ClassVar[int] = 0

    def __init__(self, name: str | None = None) -> None:
        """Initialize the layer name and update the layer count."""
        Layer._layer_count += 1
        self._name = name

    @classmethod
    def get_layer_count(cls) -> int:
        """Return the number of layers created."""
        return Layer._layer_count

    @property
    def name(self) -> str | None:
        """Return the layer name."""
        return self._name

    def parameters(self) -> list[tuple[Float64Array, Float64Array]]:
        """Return an empty list for layers without trainable parameters."""
        return []

    @abstractmethod
    def forward(self, x: Float64Array) -> Float64Array:
        """Compute forward"""

    @abstractmethod
    def backward(self, grad: Float64Array) -> Float64Array:
        """Compute backward"""


class TrainableLayer(Layer):
    """Base abstract class for Dense"""

    def __init__(self, name: str | None = None) -> None:
        """Initialize the trainable layer."""
        super().__init__(name)

    @abstractmethod
    def parameters(self) -> list[tuple[Float64Array, Float64Array]]:
        """"Return list of (weight, grad) pairs for trainable parameters."""


class ActivationLayer(Layer):
    """Base abstract class for activation layer"""

    def __init__(self, name: str | None = None) -> None:
        """Initialize the layer with an empty cache."""
        super().__init__(name)
        self._cache: Float64Array | None = None

    def _get_cache(self) -> Float64Array:
        """Return cached forward data or raise an error if missing."""
        if self._cache is None:
            raise MiniNNError(
                f"{self.__class__.__name__}: must call forward() before backward()."
            )
        return self._cache
