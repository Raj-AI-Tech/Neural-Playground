"""Population creation and independent multi-agent environment allocation."""

from __future__ import annotations

from typing import Sequence

import neat

from ai.genome_controller import GenomeController
from ai.training_config import TrainingConfig
from game.environment import FlappyEnvironment
from storage.settings_manager import SimulationConfig


class PopulationManager:
    """Manages a NEAT-Python Population and creates isolated per-genome simulation agents."""

    def __init__(self, neat_config: neat.Config, seed: int | None = None) -> None:
        self.neat_config = neat_config
        self.seed = seed
        self.population = neat.Population(neat_config, seed=seed)

    @classmethod
    def from_existing_population(
        cls,
        population: neat.Population,
        seed: int | None = None,
    ) -> PopulationManager:
        """Wrap an already-initialized or checkpoint-restored NEAT Population."""
        instance = cls.__new__(cls)
        instance.neat_config = population.config
        instance.seed = seed
        instance.population = population
        return instance

    @staticmethod
    def spawn_generation_agents(
        genomes: Sequence[tuple[int, neat.DefaultGenome]],
        neat_config: neat.Config,
        sim_config: SimulationConfig,
        training_config: TrainingConfig,
        generation: int,
    ) -> list[GenomeController]:
        """Instantiate an independent FlappyEnvironment and GenomeController per genome.

        All agents within the same generation share the deterministic generation seed
        (base_seed + generation) while maintaining completely isolated mutable state.
        """
        generation_seed = int(training_config.base_seed) + int(generation)
        agents: list[GenomeController] = []
        for genome_id, genome in genomes:
            env = FlappyEnvironment(config=sim_config, seed=generation_seed)
            controller = GenomeController(
                genome_id=genome_id,
                genome=genome,
                neat_config=neat_config,
                env=env,
                generation=generation,
                jump_threshold=training_config.jump_threshold,
                survival_reward_per_step=training_config.survival_reward_per_step,
                pipe_passage_reward=training_config.pipe_passage_reward,
                max_fitness=training_config.max_fitness,
                max_steps=training_config.max_steps_per_episode,
            )
            agents.append(controller)
        return agents
