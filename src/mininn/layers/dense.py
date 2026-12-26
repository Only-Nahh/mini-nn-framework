"""Fully connected layers and weight initializers."""

from collections.abc import Callable

import numpy as np

from mininn.exceptions import InvalidParameterError, MiniNNError, ShapeMismatchError
from mininn.layers.base import Float64Array, TrainableLayer

#Kiểu của hàm khởi tạo trọng số: nhận [in_features, out_features, rng] -> W
type WeightInitializer = Callable[[int, int, np.random.Generator], Float64Array]


def he_init(in_features: int, out_features: int, rng: np.random.Generator) -> Float64Array:
    """He initialization"""

    scale = float(np.sqrt(2 / in_features))
    return rng.normal(0, scale, size=(out_features, in_features)).astype(np.float64)

def xavier_init(in_features: int, out_features: int, rng: np.random.Generator) -> Float64Array:
    """Xavier initialization"""

    scale = float(np.sqrt(2 / (in_features + out_features)))
    return rng.normal(0, scale, size=(out_features, in_features)).astype(np.float64)

def normal_init(in_features: int, out_features: int, rng: np.random.Generator) -> Float64Array:
    """Normal initialization (scale = 0.01)"""

    return rng.normal(0, 0.01, size=(out_features, in_features)).astype(np.float64)

class Dense(TrainableLayer):
    """A fully connected neural network layer."""

    def __init__(self, in_features: int, out_features: int, name: str | None,
                initializer: WeightInitializer = he_init, seed: int | None = None) -> None:
        """Initialize the layer weights, biases and gradients."""
        if in_features <= 0 or out_features <= 0:
            raise InvalidParameterError("In and out features must be positive")
        
        super().__init__(name)
        self._in_features = in_features
        self._out_features = out_features
        self._cache: Float64Array | None = None

        rng = np.random.default_rng(seed)
        self._W = initializer(in_features, out_features, rng)        
        self._b = np.zeros((out_features, 1), dtype=np.float64)

        self._dW = np.zeros_like(self._W)
        self._db = np.zeros_like(self._b)

    @property
    def in_features(self) -> int:
        """Return the number of input features."""
        return self._in_features

    @property
    def out_features(self) -> int:
        """Return the number of output features."""
        return self._out_features

    def get_weight(self) -> Float64Array:
        """Return a copy of the weights."""
        return self._W.copy()

    def get_bias(self) -> Float64Array:
        """Return a copy of the biases."""
        return self._b.copy()

    def forward(self, x: Float64Array) -> Float64Array:
        """Compute the weighted input plus bias."""
        if x.ndim != 2 or x.shape[0] != self._in_features:
            raise ShapeMismatchError(f"Input expected shape: ({self._in_features}, batch_size), got {x.shape}")

        self._cache = x.copy()
        res: Float64Array = self._W @ x + self._b
        return res

    def backward(self, grad: Float64Array) -> Float64Array:
        """Compute weight, bias and input gradients."""
        x = self._cache
        if x is None:
            raise MiniNNError("Dense.backward() was called before forward(); cache is empty")
        
        if grad.shape != (self._out_features, x.shape[1]):
            raise ShapeMismatchError(f"Grad expected shape: ({self._out_features}, {x.shape[1]}), got {grad.shape}")
        
        self._dW[...] = grad @ x.T
        self._db[...] = np.sum(grad, axis=1, keepdims=True)
        dx: Float64Array = self._W.T @ grad
        return dx

    def parameters(self) -> list[tuple[Float64Array, Float64Array]]:
        """Return list of (weight, grad) pairs for Dense parameters."""
        return [(self._W, self._dW), (self._b, self._db)]

    @classmethod
    def from_dict(cls, cfg: dict[str, object]) -> 'Dense': #Do later
        """Placeholder for creating a dense layer from a dictionary."""
        raise NotImplementedError()
