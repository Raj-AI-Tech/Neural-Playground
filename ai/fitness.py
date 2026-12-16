"""Deterministic fitness evaluation combining survival and pipe navigation progress."""

from __future__ import annotations

import math


class FitnessTracker:
    """Calculates bounded, non-exploitable fitness for a single AI agent episode.

    Design rationale:
    - survival_reward_per_step rewards staying airborne and stable, keeping early
      generations differentiable before agents reach the first pipe.
    - pipe_passage_reward dominates long-term fitness so navigating obstacles is always
      vastly more valuable than passive hovering.
    - Deduplication via _last_pipes_passed guarantees each pipe grants reward once.
    - Freezing upon death or finalize() prevents dead agents from accruing fitness.
    - Clamping to max_fitness prevents unbounded accumulation.
    """

    def __init__(
        self,
        survival_reward_per_step: float = 0.015,
        pipe_passage_reward: float = 10.0,
        max_fitness: float = 10000.0,
    ) -> None:
        self.survival_reward_per_step = max(0.0, float(survival_reward_per_step))
        self.pipe_passage_reward = max(0.0, float(pipe_passage_reward))
        self.max_fitness = max(1.0, float(max_fitness))

        self.fitness: float = 0.0
        self._last_pipes_passed: int = 0
        self._finalized: bool = False

    def reset(self) -> None:
        """Reset fitness state for a new evaluation."""
        self.fitness = 0.0
        self._last_pipes_passed = 0
        self._finalized = False

    def update(self, alive: bool, pipes_passed: int) -> float:
        """Update fitness for one simulation step while the agent remains alive."""
        if self._finalized:
            return self.fitness

        if not alive:
            self._finalized = True
            return self.fitness

        delta = self.survival_reward_per_step
        clean_pipes = max(self._last_pipes_passed, int(pipes_passed))
        new_pipes = clean_pipes - self._last_pipes_passed
        if new_pipes > 0:
            delta += new_pipes * self.pipe_passage_reward
            self._last_pipes_passed = clean_pipes

        next_fitness = self.fitness + delta
        if not math.isfinite(next_fitness):
            raise ValueError(f"Non-finite fitness value computed: {next_fitness!r}")

        self.fitness = min(self.max_fitness, next_fitness)
        return self.fitness

    def finalize(self) -> float:
        """Lock final fitness when an episode finishes or terminates."""
        self._finalized = True
        if not math.isfinite(self.fitness):
            self.fitness = 0.0
        return self.fitness
