"""Tests for GenomeController AI agent action interface and lifecycle."""

from __future__ import annotations

from pathlib import Path

import neat

from ai.genome_controller import GenomeController
from ai.training_config import load_and_validate_neat_config
from controllers.base_controller import Action
from game.environment import FlappyEnvironment


def test_genome_controller_drives_independent_environment() -> None:
    cfg_path = Path(__file__).resolve().parent.parent / "config" / "neat_config.txt"
    neat_cfg = load_and_validate_neat_config(cfg_path)
    neat_cfg.genome_config.innovation_tracker = neat.InnovationTracker()
    genome = neat.DefaultGenome(7)
    genome.configure_new(neat_cfg.genome_config)

    env = FlappyEnvironment(seed=42)
    agent = GenomeController(
        genome_id=7,
        genome=genome,
        neat_config=neat_cfg,
        env=env,
        generation=0,
        jump_threshold=0.5,
        max_steps=600,
    )

    assert agent.alive is True
    obs = env.get_observation()
    action = agent.get_action(obs)
    assert action in (Action.IDLE, Action.JUMP)

    # Step agent until death or step cap
    while agent.step_once():
        assert agent.steps_taken <= 600

    assert agent.alive is False
    assert agent.fitness >= 0.0
    frozen_fitness = agent.fitness
    # Further step_once calls on dead agent must not mutate fitness or steps
    assert agent.step_once() is False
    assert agent.fitness == frozen_fitness
