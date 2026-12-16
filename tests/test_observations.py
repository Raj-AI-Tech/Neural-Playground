"""Unit tests for normalized 5-input observation extraction."""

from __future__ import annotations

import math

from game.bird import Bird
from game.pipe import PipePair
from observation.observation_manager import ObservationManager
from observation.observation_schema import OBSERVATION_DIM, OBSERVATION_SCHEMA


def test_observation_dimensions_and_normalization_bounds() -> None:
    obs_mgr = ObservationManager(world_width=1280.0, ground_y=624.0, max_velocity=650.0)
    bird = Bird(x=320.0, y=312.0, radius=16.0, start_y=312.0, vy=-325.0)
    pipe = PipePair(pipe_id=1, x=640.0, width=76.0, gap_center=300.0, gap_size=160.0)

    obs = obs_mgr.extract(bird, pipe)
    assert len(obs) == OBSERVATION_DIM == 5 == len(OBSERVATION_SCHEMA)
    assert all(isinstance(v, float) and math.isfinite(v) for v in obs)

    assert math.isclose(obs[0], 0.5, abs_tol=1e-6)
    assert math.isclose(obs[1], -0.5, abs_tol=1e-6)
    assert 0.0 <= obs[0] <= 1.0
    for idx in range(1, 5):
        assert -1.0 <= obs[idx] <= 1.0


def test_observation_handles_missing_pipe_and_extreme_values() -> None:
    obs_mgr = ObservationManager(world_width=1280.0, ground_y=624.0, max_velocity=650.0)
    bird = Bird(x=320.0, y=2000.0, radius=16.0, start_y=312.0, vy=5000.0)

    obs = obs_mgr.extract(bird, None)
    assert len(obs) == 5
    assert all(math.isfinite(v) for v in obs)
    assert obs[0] == 1.0  # clamped
    assert obs[1] == 1.0  # clamped
    assert obs[2] == 1.0  # fallback dx when no next pipe


def test_observation_determinism_for_identical_states() -> None:
    obs_mgr = ObservationManager()
    bird_a = Bird(x=320.0, y=280.0, radius=16.0, start_y=310.0, vy=120.0)
    bird_b = Bird(x=320.0, y=280.0, radius=16.0, start_y=310.0, vy=120.0)
    pipe_a = PipePair(pipe_id=1, x=700.0, width=76.0, gap_center=340.0, gap_size=165.0)
    pipe_b = PipePair(pipe_id=1, x=700.0, width=76.0, gap_center=340.0, gap_size=165.0)

    assert obs_mgr.extract(bird_a, pipe_a) == obs_mgr.extract(bird_b, pipe_b)
