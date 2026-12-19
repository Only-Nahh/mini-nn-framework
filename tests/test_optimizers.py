import numpy as np
import pytest

from mininn.optimizers import SGD


def test_sgd_step() -> None:
    param = np.array([1.0, -2.0])
    grad = np.array([0.5, -1.0])

    optimizer = SGD(lr = 0.1)
    optimizer.step([(param, grad)])

    np.testing.assert_allclose(param, [0.95, -1.9])


def test_sgd_zero_gradient() -> None:
    param = np.array([1.0, -2.0])
    grad = np.zeros_like(param)

    optimizer = SGD(lr = 0.1)
    optimizer.step([(param, grad)])

    np.testing.assert_allclose(param, [1.0, -2.0])


def test_invalid_learning_rate() -> None:
    with pytest.raises(ValueError):
        SGD(lr = -0.1)