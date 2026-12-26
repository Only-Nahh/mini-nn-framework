import numpy as np

from mininn.exceptions import InvalidParameterError, MiniNNError, ShapeMismatchError
from mininn.layers.base import Float64Array, TrainableLayer


class Dense(TrainableLayer):
    def __init__(self, name: str | None, in_features: int, out_features: int,
                initializer: str = "he", seed: int | None = None) -> None:
        super().__init__(name)
        if in_features <= 0 or out_features <= 0:
            raise InvalidParameterError("In and out features must be positive")
        self._in_features = in_features
        self._out_features = out_features
        self._cache: Float64Array | None = None

        #Chưa khởi tạo hàm trọng số, dùng tạm str
        if initializer == "he":
            scale = np.sqrt(2 / in_features)
        elif initializer == "xavier":
            scale = np.sqrt(2 / (in_features + out_features))
        else:
            scale = 0.01

        rng = np.random.default_rng(seed)
        self._W = rng.normal(0, scale, size=(out_features, in_features)).astype(np.float64)
        self._b = np.zeros((out_features, 1), dtype=np.float64)

        self._dW = np.zeros_like(self._W)
        self._db = np.zeros_like(self._b)

    @property
    def in_features(self) -> int:
        return self._in_features

    @property
    def out_features(self) -> int:
        return self._out_features

    def get_weight(self) -> Float64Array:
        return self._W.copy()

    def get_bias(self) -> Float64Array:
        return self._b.copy()

    def forward(self, x: Float64Array) -> Float64Array:
        if x.ndim != 2 or x.shape[0] != self._in_features:
            raise ShapeMismatchError(f"Input expected shape: ({self._in_features}, batch_size), got {x.shape}")

        self._cache = x
        res: Float64Array = self._W @ x + self._b
        return res

    def backward(self, grad: Float64Array) -> Float64Array:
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
        raise NotImplementedError()