import numpy as np

from mininn.layers.activations import Sigmoid
from mininn.layers.dense import Dense
from mininn.losses import MSELoss
from mininn.model import Sequential
from mininn.optimizers import SGD


def test_one_training_step() -> None:
    x = np.array([[2.0]])
    y = np.array([[3.0]])

    dense = Dense(name = None, in_features = 1, out_features = 1, seed = 42)
    model = Sequential([dense])
    loss_function = MSELoss()
    optimizer = SGD(lr = 0.1)

    # predict and calculate loss
    pred_before = model.forward(x)
    loss_before = loss_function.forward(pred_before, y)

    grad_yhat = loss_function.backward(pred_before, y)
    model.backward(grad_yhat)
    optimizer.step(model.parameters())

    pred_after = model.forward(x)
    loss_after = loss_function.forward(pred_after, y)

    np.testing.assert_allclose(pred_after, [[3.0]])
    assert loss_after < loss_before


def test_multilayer_training_step() -> None:
    x = np.array([[1.0, 2.0], [3.0, 4.0]])
    y = np.array([[0.0, 1.0]])
    model = Sequential([Dense(name = None, in_features = 2, out_features = 3, seed = 42), Sigmoid(), Dense(name = None, in_features = 3, out_features = 1, seed = 43)])
    loss_function = MSELoss()
    optimizer = SGD(lr = 0.01)

    # predict and calculate loss
    pred_before = model.forward(x)
    loss_before = loss_function.forward(pred_before, y)

    grad_yhat = loss_function.backward(pred_before, y)
    grad = model.backward(grad_yhat)
    params = model.parameters()
    optimizer.step(params)

    pred_after = model.forward(x)
    loss_after = loss_function.forward(pred_after, y)

    assert len(params) == 4
    assert all(param.shape == grad.shape for param, grad in params)
    np.testing.assert_allclose(pred_after.shape, (1, 2))
    np.testing.assert_allclose(grad.shape, (2, 2))
    assert loss_after < loss_before
    




