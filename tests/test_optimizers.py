import numpy as np
import pytest

from mininn.optimizers import SGD


@pytest.fixture
def optimizer() -> SGD:
    return SGD(lr = 0.1)

def test_sgd_step(optimizer: SGD) -> None:
    param = np.array([1.0, -2.0])
    grad = np.array([0.5, -1.0])

    optimizer.step([(param, grad)])

    np.testing.assert_allclose(param, [0.95, -1.9])


def test_sgd_zero_gradient(optimizer: SGD) -> None:
    param = np.array([1.0, -2.0])
    grad = np.zeros_like(param)

    optimizer.step([(param, grad)])

    np.testing.assert_allclose(param, [1.0, -2.0])

@pytest.mark.parametrize("lr", [-0.1, 0.0, float("inf"), float("-inf"), float("nan")])

def test_invalid_learning_rate(lr: float) -> None:
    with pytest.raises(ValueError):
        SGD(lr)