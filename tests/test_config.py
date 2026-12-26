from dataclasses import FrozenInstanceError

import pytest

from mininn.config import TrainingConfig


def test_default_config() -> None:
    config = TrainingConfig()

    assert config.epochs == 100
    assert config.batch_size == 32
    assert config.seed == 42


def test_custom_config() -> None:
    config = TrainingConfig(epochs = 50)

    assert config.epochs == 50


def test_invalid_epochs() -> None:
    with pytest.raises(ValueError):
        TrainingConfig(epochs = 0)


def test_invalid_batch_size() -> None:
    with pytest.raises(ValueError):
        TrainingConfig(batch_size = -1)


def test_invalid_seed() -> None:
    with pytest.raises(ValueError):
        TrainingConfig(seed = -1)


def test_frozen_config() -> None:
    config = TrainingConfig()

    with pytest.raises(FrozenInstanceError):
        config.epochs = 200 # type: ignore[misc]