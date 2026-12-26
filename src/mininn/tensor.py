"""Core Tensor class and autograd computation graph skeleton."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mininn.exceptions import InvalidParameterError, ShapeMismatchError

type Float64Array = NDArray[np.float64]

class Tensor:
    """A NumPy array with automatic gradient tracking."""

    def __init__(self, data: ArrayLike, * ,
                requires_grad: bool = False,
                children: tuple[Tensor,...] = (),
                op: str = ""):
        """Store tensor data and initialize gradient tracking."""
        self._data: Float64Array = np.array(data, dtype=np.float64, copy=True)
        self._requires_grad: bool = requires_grad
        if self._requires_grad:
            self._grad: Float64Array | None = np.zeros_like(self._data, dtype=np.float64)
        else:
            self._grad = None
        self._prev: tuple[Tensor,...] = children
        self._op: str = op
        self._backward: Callable[[], None] = lambda: None

    @property
    def requires_grad(self) -> bool:
        """Return whether the tensor tracks gradients."""
        return self._requires_grad
    
    @property
    def data(self) -> Float64Array:
        """Return a copy of the tensor data."""
        return self._data.copy()
    
    @property
    def grad(self) -> Float64Array | None:
        """Return a copy of the gradient if available."""
        if self._grad is None:
            return None
        return self._grad.copy()

    @property
    def shape(self) -> tuple[int,...]:
        """Return the dimensions of the tensor."""
        return self._data.shape

    @property
    def ndim(self) -> int:
        """Return the number of tensor dimensions."""
        return self._data.ndim

    @staticmethod
    def _ensure_tensor(other: Tensor | float) -> Tensor:
        """Convert a scalar into a tensor when needed."""
        if isinstance(other, Tensor):
            return other
        return Tensor(other, requires_grad=False)
    
    def zero_grad(self) -> None:
        """Reset the stored gradient to zero."""
        if self._grad is not None:
            self._grad.fill(0.0)

    def backward(self) -> None:
        """Run reverse-mode autodiff starting from this scalar tensor."""
        if not self._requires_grad:
            raise InvalidParameterError(
                "Cannot call backward() on a Tensor with requires_grad=False."
            )
        if self._data.size != 1:
            raise ShapeMismatchError(
                f"backward() requires a scalar tensor (size 1), got shape {self.shape}."
            )

        topo: list[Tensor] = []
        visited: set[int] = set()

        def build_topo(node: Tensor) -> None:
            """Visit graph nodes in dependency order."""
            node_id = id(node)
            if node_id not in visited:
                visited.add(node_id)
                for child in node._prev:
                    build_topo(child)
                topo.append(node)

        build_topo(self)

        self._grad = np.ones_like(self._data, dtype=np.float64)
        for node in reversed(topo):
            node._backward()

    @staticmethod
    def _unbroadcast(grad: Float64Array, target_shape: tuple[int,...]) -> Float64Array:
        """Sum broadcast gradients back to the original shape."""
        res: Float64Array = grad

        while res.ndim > len(target_shape):
            res = np.asarray(res.sum(axis=0), dtype=np.float64)
        for axis, size in enumerate(target_shape):
            if size == 1 and res.shape[axis] != 1:
                res = np.asarray(res.sum(axis=axis, keepdims=True), dtype=np.float64)
        return res

    def __add__(self, other: Tensor | float) -> Tensor:
        """Add a tensor or scalar element-wise."""
        new_tensor = self._ensure_tensor(other)
        try:
            new_data = self._data + new_tensor._data
        except ValueError as exc:
            raise ShapeMismatchError(
                f"Cannot add tensors with shapes {self.shape} and {new_tensor.shape}"
            ) from exc

        requires_grad = self.requires_grad or new_tensor.requires_grad

        out_tensor = Tensor(
            new_data,
            requires_grad=requires_grad,
            children=(self, new_tensor) if requires_grad else (),
            op="+"
        )

        def _backward() -> None:
            """Accumulate gradients for addition."""
            if out_tensor._grad is None:
                return

            if self._requires_grad and self._grad is not None:
                self._grad += self._unbroadcast(out_tensor._grad, self.shape)
            if new_tensor._requires_grad and new_tensor._grad is not None:
                new_tensor._grad += self._unbroadcast(out_tensor._grad, new_tensor.shape)

        if requires_grad:
            out_tensor._backward = _backward
        return out_tensor

    def __mul__(self, other: Tensor | float) -> Tensor:
        """Multiply a tensor or scalar element-wise."""
        new_tensor = self._ensure_tensor(other)
        try:
            new_data = self._data * new_tensor._data
        except ValueError as exc:
            raise ShapeMismatchError(
                f"Cannot add tensors with shapes {self.shape} and {new_tensor.shape}"
            ) from exc

        requires_grad = self.requires_grad or new_tensor.requires_grad

        out_tensor = Tensor(
            new_data,
            requires_grad=requires_grad,
            children=(self, new_tensor) if requires_grad else (),
            op="*"
        )

        def _backward() -> None:
            """Accumulate gradients using the product rule."""
            if out_tensor._grad is None:
                return

            if self._requires_grad and self._grad is not None:
                self._grad += self._unbroadcast(out_tensor._grad * new_tensor._data, self.shape)
            if new_tensor._requires_grad and new_tensor._grad is not None:
                new_tensor._grad += self._unbroadcast(out_tensor._grad * self._data, new_tensor.shape)

        if requires_grad:
            out_tensor._backward = _backward
        return out_tensor

    def __matmul__(self, other: Tensor) -> Tensor:    
        """Compute matrix multiplication with another tensor."""
        try:
            new_data = self._data @ other._data
        except ValueError as exc:
            raise ShapeMismatchError(
                f"Cannot add tensors with shapes {self.shape} and {other.shape}"
            ) from exc

        requires_grad = self.requires_grad or other.requires_grad

        out_tensor = Tensor(
            new_data,
            requires_grad=requires_grad,
            children=(self, other) if requires_grad else (),
            op="@"
        )

        def _backward() -> None:
            """Accumulate gradients for matrix multiplication."""
            if out_tensor._grad is None:
                return

            if self._requires_grad and self._grad is not None:
                self._grad += out_tensor._grad @ other._data.T
            if other._requires_grad and other._grad is not None:
                other._grad += self._data.T @ out_tensor._grad

        if requires_grad:
            out_tensor._backward = _backward
        return out_tensor

    def __repr__(self) -> str:
        """Return a readable tensor summary."""
        op_part = f", op={self._op!r}" if self._op else ""
        return (
            f"Tensor(shape={self.shape}, requires_grad={self._requires_grad}{op_part})"
        )
