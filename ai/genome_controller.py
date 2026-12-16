"""AI agent controller connecting a NEAT genome network to an independent environment."""

from __future__ import annotations

from typing import Sequence

import neat

from ai.fitness import FitnessTracker
from ai.network_adapter import NetworkAdapter, NetworkSnapshot
from controllers.base_controller import Action, BaseController
from game.environment import FlappyEnvironment


class GenomeController(BaseController):
    """Controls a single independent FlappyEnvironment using a NEAT genome phenotype."""

    def __init__(
        self,
        genome_id: int,
        genome: neat.DefaultGenome,
        neat_config: neat.Config,
        env: FlappyEnvironment,
        generation: int = 0,
        jump_threshold: float = 0.5,
        survival_reward_per_step: float = 0.015,
        pipe_passage_reward: float = 10.0,
        max_fitness: float = 10000.0,
        max_steps: int = 18000,
    ) -> None:
        self.genome_id = int(genome_id)
        self.genome = genome
        self.generation = int(generation)
        self.env = env
        self.jump_threshold = float(jump_threshold)
        self.max_steps = max(1, int(max_steps))

        self.network = NetworkAdapter(genome_id=genome_id, genome=genome, neat_config=neat_config)
        self.fitness_tracker = FitnessTracker(
            survival_reward_per_step=survival_reward_per_step,
            pipe_passage_reward=pipe_passage_reward,
            max_fitness=max_fitness,
        )

        self.alive: bool = True
        self.steps_taken: int = 0
        self.last_action: int = int(Action.IDLE)
        self.last_output: float = 0.0

    @property
    def fitness(self) -> float:
        return self.fitness_tracker.fitness

    @property
    def pipes_passed(self) -> int:
        return self.env.scoring.pipes_passed

    @property
    def survival_time(self) -> float:
        return self.env.scoring.survival_time

    def reset(self) -> None:
        """Reset episode fitness and controller state."""
        self.fitness_tracker.reset()
        self.alive = self.env.is_alive()
        self.steps_taken = 0
        self.last_action = int(Action.IDLE)
        self.last_output = 0.0

    def get_action(self, observation: Sequence[float] | None = None) -> int:
        """Evaluate the neural network on observation and emit discrete Action (0 or 1)."""
        if observation is None:
            observation = self.env.get_observation()
        outputs = self.network.activate(observation)
        out_val = float(outputs[0])
        self.last_output = out_val
        action = int(Action.JUMP) if out_val >= self.jump_threshold else int(Action.IDLE)
        self.last_action = action
        return action

    def step_once(self) -> bool:
        """Advance this AI agent by one fixed simulation step. Returns True if still alive."""
        if not self.alive or not self.env.is_alive():
            self.alive = False
            self.fitness_tracker.finalize()
            return False

        if self.steps_taken >= self.max_steps:
            self.alive = False
            self.fitness_tracker.finalize()
            return False

        obs = self.env.get_observation()
        action = self.get_action(obs)
        result = self.env.step(action)
        self.steps_taken += 1

        if result.done:
            self.alive = False
            self.fitness_tracker.finalize()
        else:
            self.fitness_tracker.update(
                alive=True,
                pipes_passed=self.env.scoring.pipes_passed,
            )
            if self.steps_taken >= self.max_steps:
                self.alive = False
                self.fitness_tracker.finalize()

        return self.alive

    def get_network_snapshot(self) -> NetworkSnapshot:
        """Expose read-only network topology and activations for inspection/visualization."""
        return self.network.get_snapshot()
