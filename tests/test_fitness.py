"""Tests for deterministic fitness calculation, pipe rewards, and death freeze."""

from __future__ import annotations

import math

from ai.fitness import FitnessTracker


def test_survival_and_pipe_rewards_and_no_duplicates() -> None:
    tracker = FitnessTracker(
        survival_reward_per_step=0.02,
        pipe_passage_reward=10.0,
        max_fitness=500.0,
    )

    # 10 living steps with 0 pipes -> 0.20
    for _ in range(10):
        tracker.update(alive=True, pipes_passed=0)
    assert math.isclose(tracker.fitness, 0.20, rel_tol=1e-6)

    # Passing pipe 1 awards +10.0 once
    tracker.update(alive=True, pipes_passed=1)
    assert math.isclose(tracker.fitness, 10.22, rel_tol=1e-6)

    # Staying at pipes_passed=1 must NOT re-award pipe reward
    tracker.update(alive=True, pipes_passed=1)
    assert math.isclose(tracker.fitness, 10.24, rel_tol=1e-6)


def test_dead_agent_stops_accumulating_fitness() -> None:
    tracker = FitnessTracker(survival_reward_per_step=0.05, pipe_passage_reward=10.0)
    tracker.update(alive=True, pipes_passed=1)
    before_death = tracker.fitness

    # Death freezes fitness immediately
    tracker.update(alive=False, pipes_passed=1)
    assert tracker.fitness == before_death

    # Even passing bogus higher pipes after death must do nothing
    tracker.update(alive=True, pipes_passed=5)
    assert tracker.fitness == before_death


def test_max_fitness_cap_prevents_unbounded_growth() -> None:
    tracker = FitnessTracker(
        survival_reward_per_step=1.0,
        pipe_passage_reward=10.0,
        max_fitness=25.0,
    )
    for step in range(100):
        tracker.update(alive=True, pipes_passed=step)
    assert tracker.fitness == 25.0
