"""Optimizers for updating model parameters."""

import math
from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray

type Float64Array = NDArray[np.float64]

class Optimizer(ABC):
    """Base class for parameter optimizers."""

    _lr: float

    def __init__(self, lr: float):
        """Initialize and validate the learning rate."""
        if not math.isfinite(lr) or lr <= 0:
            raise ValueError("Learning rate must be finite and positive")
        self._lr = lr

    @property
    def lr(self) -> float:
        """Return the current learning rate."""
        return self._lr

    @lr.setter
    def lr(self, value: float) -> None:
        """Set a valid positive learning rate."""
        if value <= 0 or not math.isfinite(value):
            raise ValueError("Learning rate must be finite and positive")
        self._lr = value

    @abstractmethod
    def step(self, params: list[tuple[Float64Array, Float64Array]]) -> None:
        """Update parameters using their gradients."""
        ...

class SGD(Optimizer):
    """Stochastic gradient descent optimizer."""

    def step(self, params: list[tuple[Float64Array, Float64Array]]) -> None:
        """Apply a gradient descent update to each parameter."""
        for param, grad in params:
            param -= self.lr * grad
