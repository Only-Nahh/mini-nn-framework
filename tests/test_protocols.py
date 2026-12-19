from mininn.protocols import Callback


class StopAtLowLoss:
    def on_epoch_end(self, epoch: int, loss: float, accuracy: float) -> bool:
        return loss <= 0.1


def test_stop_at_low_loss() -> None:
    callback: Callback = StopAtLowLoss()

    assert callback.on_epoch_end(epoch=1, loss=0.20, accuracy=0.80) is False
    assert callback.on_epoch_end(epoch=1, loss=0.10, accuracy=0.80) is True
