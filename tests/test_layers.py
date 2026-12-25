"""Unit tests and numerical gradient checks for neural network layers."""

import numpy as np
import pytest

from mininn.exceptions import InvalidParameterError, MiniNNError, ShapeMismatchError
from mininn.layers.activations import ReLU, Sigmoid
from mininn.layers.base import ActivationLayer, Float64Array, Layer
from mininn.layers.dense import (
    Dense,
    WeightInitializer,
    he_init,
    normal_init,
    xavier_init,
)


@pytest.fixture
def sample_dense() -> Dense:
    return Dense(3, 2, name="fc1", initializer=xavier_init, seed=42)


@pytest.fixture
def sample_x() -> Float64Array:
    return np.array(
        [[1.0, -2.0], [0.5, 1.5], [-1.0, 0.25]],
        dtype=np.float64,
    )


def test_dense_properties_and_defensive_copy(sample_dense: Dense) -> None:
    assert sample_dense.in_features == 3
    assert sample_dense.out_features == 2
    assert sample_dense.name == "fc1"
    assert len(sample_dense.parameters()) == 2
    assert Layer.get_layer_count() >= 1

    # Sửa mảng trả về từ get_weight/get_bias không được làm đổi trọng số gốc
    w_copy = sample_dense.get_weight()
    b_copy = sample_dense.get_bias()
    w_copy.fill(999.0)
    b_copy.fill(999.0)

    assert not np.allclose(sample_dense.get_weight(), w_copy)
    assert not np.allclose(sample_dense.get_bias(), b_copy)


@pytest.mark.parametrize(
    ("in_f", "out_f"),
    [(0, 2), (-1, 3), (2, 0), (2, -4)],
)
def test_dense_invalid_features(in_f: int, out_f: int) -> None:
    with pytest.raises(InvalidParameterError):
        Dense(in_f, out_f, name=None)


@pytest.mark.parametrize("init_fn", [he_init, xavier_init, normal_init])
def test_dense_initializers_reproducible(init_fn: WeightInitializer) -> None:
    layer1 = Dense(3, 4, name=None, initializer=init_fn, seed=123)
    layer2 = Dense(3, 4, name=None, initializer=init_fn, seed=123)

    assert layer1.get_weight().shape == (4, 3)
    np.testing.assert_array_equal(layer1.get_weight(), layer2.get_weight())


def test_dense_forward_backward_shapes(
    sample_dense: Dense,
    sample_x: Float64Array,
) -> None:
    out = sample_dense.forward(sample_x)
    assert out.shape == (2, 2)

    grad_out = np.ones_like(out)
    dx = sample_dense.backward(grad_out)
    assert dx.shape == sample_x.shape

    (w, dw), (b, db) = sample_dense.parameters()
    assert dw.shape == w.shape
    assert db.shape == b.shape


def test_dense_exceptions(sample_dense: Dense, sample_x: Float64Array) -> None:
    # Gọi backward trước forward
    with pytest.raises(MiniNNError):
        sample_dense.backward(np.ones((2, 2), dtype=np.float64))

    # Sai số chiều hoặc sai in_features lúc forward
    with pytest.raises(ShapeMismatchError):
        sample_dense.forward(np.ones((3,), dtype=np.float64))
    with pytest.raises(ShapeMismatchError):
        sample_dense.forward(np.ones((4, 2), dtype=np.float64))

    # Sai shape grad lúc backward
    sample_dense.forward(sample_x)
    with pytest.raises(ShapeMismatchError):
        sample_dense.backward(np.ones((2, 5), dtype=np.float64))


def test_relu_forward_backward() -> None:
    relu = ReLU(name="relu1")
    assert relu.parameters() == []

    with pytest.raises(MiniNNError):
        relu.backward(np.ones((2, 2), dtype=np.float64))

    x = np.array([[-2.0, 0.0], [3.0, -0.5]], dtype=np.float64)
    out = relu.forward(x)
    np.testing.assert_allclose(out, [[0.0, 0.0], [3.0, 0.0]])

    grad = np.array([[5.0, 4.0], [2.0, 7.0]], dtype=np.float64)
    dx = relu.backward(grad)
    np.testing.assert_allclose(dx, [[0.0, 0.0], [2.0, 0.0]])

    with pytest.raises(ShapeMismatchError):
        relu.backward(np.ones((1, 4), dtype=np.float64))


def test_sigmoid_forward_backward() -> None:
    sigmoid = Sigmoid(name="sig1")
    assert sigmoid.parameters() == []

    # Kiểm tra giá trị và đạo hàm tại x = 0 (sig(0)=0.5, sig'(0)=0.25)
    x = np.array([[0.0]], dtype=np.float64)
    out = sigmoid.forward(x)
    np.testing.assert_allclose(out, [[0.5]])

    dx = sigmoid.backward(np.array([[1.0]], dtype=np.float64))
    np.testing.assert_allclose(dx, [[0.25]])

    # Kiểm tra ổn định số học với đầu vào rất lớn / rất nhỏ
    extreme = np.array([[-1000.0, 1000.0]], dtype=np.float64)
    extreme_out = sigmoid.forward(extreme)
    assert np.all(np.isfinite(extreme_out))


def test_dense_numerical_gradient_check(
    sample_dense: Dense,
    sample_x: Float64Array,
) -> None:
    eps = 1e-6
    rng = np.random.default_rng(7)
    upstream: Float64Array = rng.normal(size=(2, 2)).astype(np.float64)

    sample_dense.forward(sample_x)
    dx_analytic = sample_dense.backward(upstream)
    (w, dw_analytic), (b, db_analytic) = sample_dense.parameters()

    # 1. Kiểm tra đạo hàm theo đầu vào x
    dx_numeric = np.zeros_like(sample_x)
    for idx in np.ndindex(sample_x.shape):
        x_plus = sample_x.copy()
        x_minus = sample_x.copy()
        x_plus[idx] += eps
        x_minus[idx] -= eps
        loss_plus = float(np.sum(sample_dense.forward(x_plus) * upstream))
        loss_minus = float(np.sum(sample_dense.forward(x_minus) * upstream))
        dx_numeric[idx] = (loss_plus - loss_minus) / (2.0 * eps)

    np.testing.assert_allclose(dx_analytic, dx_numeric, rtol=1e-5, atol=1e-6)

    # 2. Kiểm tra đạo hàm theo W và b
    for param, grad_analytic in [(w, dw_analytic), (b, db_analytic)]:
        grad_numeric = np.zeros_like(param)
        for idx in np.ndindex(param.shape):
            old_val = float(param[idx])
            param[idx] = old_val + eps
            loss_plus = float(np.sum(sample_dense.forward(sample_x) * upstream))
            param[idx] = old_val - eps
            loss_minus = float(np.sum(sample_dense.forward(sample_x) * upstream))
            param[idx] = old_val
            grad_numeric[idx] = (loss_plus - loss_minus) / (2.0 * eps)

        np.testing.assert_allclose(grad_analytic, grad_numeric, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("layer", [ReLU(), Sigmoid()])
def test_activation_numerical_gradient_check(layer: ActivationLayer) -> None:
    eps = 1e-6
    # Tránh x = 0 vì ReLU không khả vi tại 0
    x = np.array([[-1.2, 0.7], [0.4, -0.5]], dtype=np.float64)
    upstream = np.array([[0.3, -0.8], [1.1, 0.2]], dtype=np.float64)

    layer.forward(x)
    dx_analytic = layer.backward(upstream)

    dx_numeric = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        x_plus = x.copy()
        x_minus = x.copy()
        x_plus[idx] += eps
        x_minus[idx] -= eps
        loss_plus = float(np.sum(layer.forward(x_plus) * upstream))
        loss_minus = float(np.sum(layer.forward(x_minus) * upstream))
        dx_numeric[idx] = (loss_plus - loss_minus) / (2.0 * eps)

    np.testing.assert_allclose(dx_analytic, dx_numeric, rtol=1e-5, atol=1e-6)