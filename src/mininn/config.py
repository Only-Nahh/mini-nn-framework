from dataclasses import dataclass


@dataclass(frozen = True)
class TrainingConfig:
    epochs: int = 100
    batch_size: int = 32
    seed: int = 42

    def __post_init__(self) -> None:
        if self.epochs <= 0 or self.batch_size <= 0 or self.seed < 0:
            raise ValueError("Invalid training configuration")