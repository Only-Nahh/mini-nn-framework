import numpy as np

from mininn.losses import MSELoss


def test_mse_forward_backward() -> None:
    y_pred = np.array([[2.0, 1.0], [4.0, 6.0]])
    y_true = np.array([[1.0, 3.0], [4.0, 3.0]])
    expected_loss = 3.5
    expected_grad = np.array([[0.5, -1.0], [0.0, 1.5]])

    loss = MSELoss().forward(y_pred, y_true)
    grad = MSELoss().backward(y_pred, y_true)

    assert loss == expected_loss
    assert grad.shape == y_pred.shape
    np.testing.assert_allclose(grad, expected_grad)
