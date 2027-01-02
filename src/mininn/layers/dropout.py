import numpy as np

from mininn.exceptions import InvalidParameterError, MiniNNError, ShapeMismatchError
from mininn.layers.base import Float64Array, Layer

class Dropout(Layer):
    def __init__(self,
                rate: float = 0,
                *,
                seed: int | None = None,
                name: str | None = None,
                ) -> None:
        if not 0 <= rate < 1:
            raise InvalidParameterError(
                f"Dropout rate must be in [0.0, 1.0), got {rate}."
            )
        super().__init__(name)
        self._rate: float = rate
        self._tranning: bool = True
        self._rng: np.random.Generator = np.random.default_rng(seed)
        self._cache: Float64Array | None = None

    @property
    def rate(self) -> int:
        return self._rate

    @property
    def training(self) -> bool:
        return self._tranning

    @training.setter
    def training(self, mode: bool) -> None:
        self._tranning = mode

    def forward(self, x: Float64Array) -> Float64Array:
        if not self.training or self.rate == 0:
            self._cache = None
            return x.copy()

        keep_prob = 1 - self.rate
        mask: Float64Array = (
            self._rng.random(x.shape) >= self.rate
            ).astype(np.float64) / keep_prob
        self._cache = mask
        res: Float64Array = x * mask
        return res

    def backward(self, grad: Float64Array) -> Float64Array:
        if not self.training or self.rate == 0:
            return grad.copy()

        if self._cache is None:
            raise MiniNNError(
                f"Dropout.backward() was called before forward(); cache is empty"
            )

        if self._cache.shape != grad.shape:
            raise ShapeMismatchError(
                f"Dropout expected grad shape {self._cache.shape}, got {grad.shape}."
            )

        res: Float64Array = grad * self._cache
        return res