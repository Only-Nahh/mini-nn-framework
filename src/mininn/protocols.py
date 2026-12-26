"""Protocols for training callbacks."""

from typing import Protocol


class Callback(Protocol):
    """Interface for callbacks called after each epoch."""

    def on_epoch_end(self, epoch: int, loss: float, accuracy: float) -> bool:
        """True is stop, False is continue"""
        ...
