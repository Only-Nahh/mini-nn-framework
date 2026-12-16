from typing import Protocol


class Callback(Protocol):
    def on_epoch_end(self, epoch: int, loss: float, accuracy: float) -> bool:
        """True is stop, False is continue"""
        ...
