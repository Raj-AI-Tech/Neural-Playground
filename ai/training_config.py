"""Training configuration, NEAT config loading, and schema validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import neat

from observation.observation_schema import OBSERVATION_DIM


class NeatConfigValidationError(ValueError):
    """Raised when neat_config.txt is missing, malformed, or incompatible."""


@dataclass
class TrainingConfig:
    """Configurable parameters controlling neuroevolution training and fitness."""

    neat_config_path: Path = Path(__file__).resolve().parent.parent / "config" / "neat_config.txt"
    jump_threshold: float = 0.5
    survival_reward_per_step: float = 0.015
    pipe_passage_reward: float = 10.0
    max_fitness: float = 10000.0
    max_steps_per_episode: int = 3600
    base_seed: int = 42
    checkpoint_interval: int = 5
    training_speed: float = 0.0  # 0.0 = unthrottled MAX speed; >0 = real-time multiplier
    checkpoint_dir: Path = Path(__file__).resolve().parent.parent / "data" / "checkpoints"
    champion_dir: Path = Path(__file__).resolve().parent.parent / "data" / "champions"
    history_path: Path = Path(__file__).resolve().parent.parent / "data" / "training_history.json"

    def validate(self) -> None:
        """Validate training hyperparameters."""
        if not (0.0 <= self.jump_threshold <= 1.0):
            raise NeatConfigValidationError(
                f"jump_threshold must be within [0.0, 1.0], got {self.jump_threshold}."
            )
        if self.survival_reward_per_step < 0.0:
            raise NeatConfigValidationError("survival_reward_per_step cannot be negative.")
        if self.pipe_passage_reward <= 0.0:
            raise NeatConfigValidationError("pipe_passage_reward must be positive.")
        if self.max_steps_per_episode < 60:
            raise NeatConfigValidationError("max_steps_per_episode must be at least 60.")
        if self.checkpoint_interval < 1:
            raise NeatConfigValidationError("checkpoint_interval must be >= 1.")


def load_and_validate_neat_config(config_path: str | Path) -> neat.Config:
    """Load a NEAT-Python config file and validate compatibility with FlappyEnvironment.

    Raises NeatConfigValidationError with actionable diagnostics on any invalid setting.
    """
    path = Path(config_path)
    if not path.exists():
        raise NeatConfigValidationError(
            f"NEAT configuration file not found at '{path}'. "
            "Restore config/neat_config.txt or provide a valid config path."
        )

    try:
        config = neat.Config(
            neat.DefaultGenome,
            neat.DefaultReproduction,
            neat.DefaultSpeciesSet,
            neat.DefaultStagnation,
            str(path),
        )
    except Exception as exc:
        raise NeatConfigValidationError(
            f"Failed to parse NEAT configuration '{path}': {exc}"
        ) from exc

    gcfg = config.genome_config
    if gcfg.num_inputs != OBSERVATION_DIM:
        raise NeatConfigValidationError(
            f"Invalid num_inputs={gcfg.num_inputs} in '{path}'. "
            f"FlappyEnvironment provides exactly {OBSERVATION_DIM} observations; "
            f"set num_inputs = {OBSERVATION_DIM}."
        )
    if gcfg.num_outputs != 1:
        raise NeatConfigValidationError(
            f"Invalid num_outputs={gcfg.num_outputs} in '{path}'. "
            "Phase 2 requires num_outputs = 1 (jump decision neuron)."
        )
    if not gcfg.feed_forward:
        raise NeatConfigValidationError(
            f"Invalid feed_forward={gcfg.feed_forward} in '{path}'. "
            "Set feed_forward = True for FeedForwardNetwork evaluation."
        )
    if config.pop_size < 2:
        raise NeatConfigValidationError(
            f"Invalid pop_size={config.pop_size} in '{path}'. "
            "Population size must be at least 2."
        )

    return config
