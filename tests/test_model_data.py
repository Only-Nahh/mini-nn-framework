import numpy as np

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


