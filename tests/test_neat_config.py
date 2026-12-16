"""Tests for NEAT configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai.training_config import (
    NeatConfigValidationError,
    TrainingConfig,
    load_and_validate_neat_config,
)


def test_default_neat_config_loads_and_validates() -> None:
    cfg_path = Path(__file__).resolve().parent.parent / "config" / "neat_config.txt"
    neat_cfg = load_and_validate_neat_config(cfg_path)

    assert neat_cfg.pop_size == 100
    assert neat_cfg.genome_config.num_inputs == 5
    assert neat_cfg.genome_config.num_outputs == 1
    assert neat_cfg.genome_config.feed_forward is True


def test_missing_neat_config_raises_clear_error(tmp_path: Path) -> None:
    with pytest.raises(NeatConfigValidationError, match="not found"):
        load_and_validate_neat_config(tmp_path / "missing.txt")


def test_invalid_input_count_rejected(tmp_path: Path) -> None:
    src = Path(__file__).resolve().parent.parent / "config" / "neat_config.txt"
    bad_text = src.read_text(encoding="utf-8").replace("num_inputs              = 5", "num_inputs              = 3")
    bad_file = tmp_path / "bad_inputs.txt"
    bad_file.write_text(bad_text, encoding="utf-8")

    with pytest.raises(NeatConfigValidationError, match="num_inputs=3"):
        load_and_validate_neat_config(bad_file)


def test_training_config_hyperparameter_validation() -> None:
    cfg = TrainingConfig(jump_threshold=1.5)
    with pytest.raises(NeatConfigValidationError, match="jump_threshold"):
        cfg.validate()
