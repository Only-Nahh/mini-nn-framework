import math
from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray

type Float64Array = NDArray[np.float64]

class Optimizer(ABC):
    _lr: float

    def __init__(self, lr: float):
        if not math.isfinite(lr) or lr <= 0:
            raise ValueError("Learning rate must be finite and positive")
        self._lr = lr

    @property
    def lr(self) -> float:
        return self._lr

    @lr.setter
    def lr(self, value: float) -> None:
        if value <= 0 or not math.isfinite(value):
            raise ValueError("Learning rate must be finite and positive")
        self._lr = value

    @abstractmethod
    def step(self, params: list[tuple[Float64Array, Float64Array]]) -> None: ...

class SGD(Optimizer):
    def step(self, params: list[tuple[Float64Array, Float64Array]]) -> None:
        for param, grad in params:
            param -= self.lr * grad
        