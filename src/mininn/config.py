"""Training configuration."""

from dataclasses import dataclass


@dataclass(frozen = True)
class TrainingConfig:
    """Store immutable training settings."""

    epochs: int = 100
    batch_size: int = 32
    seed: int = 42

    def __post_init__(self) -> None:
        """Validate the training settings."""
        if self.epochs <= 0 or self.batch_size <= 0 or self.seed < 0:
            raise ValueError("Invalid training configuration")
