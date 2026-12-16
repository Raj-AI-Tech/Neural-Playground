"""Integration tests for headless FlappyEnvironment, controllers, settings, and stress runs."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from controllers.base_controller import Action
from controllers.human_controller import HumanController
from game.environment import FlappyEnvironment
from storage.settings_manager import SettingsManager, SimulationConfig


def test_environment_runs_headlessly_without_keyboard_or_renderer() -> None:
    env = FlappyEnvironment(seed=42)
    initial_obs = env.reset(seed=42)
    assert len(initial_obs) == 5
    assert env.is_alive() is True
    assert env.get_score() == 0

    # Step without jumping until bird hits ground
    steps = 0
    done = False
    while not done and steps < 500:
        res = env.step(Action.IDLE)
        done = res.done
        steps += 1

    assert done is True
    assert env.is_alive() is False
    assert res.info["collision"] == "GROUND"
    fitness = env.get_fitness_data()
    assert fitness["alive"] is False
    assert fitness["steps"] == steps


def test_environment_invalid_action_raises() -> None:
    env = FlappyEnvironment(seed=1)
    with pytest.raises(ValueError):
        env.step(2)


def test_environment_determinism_and_state_snapshot() -> None:
    env_a = FlappyEnvironment(seed=77)
    env_b = FlappyEnvironment(seed=77)

    actions = [1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0]
    for act in actions:
        ra = env_a.step(act)
        rb = env_b.step(act)
        assert ra.observation == rb.observation
        assert ra.done == rb.done

    state = env_a.get_state()
    assert state["steps"] == len(actions)
    assert len(state["pipes"]) >= 1
    assert state["bird"]["x"] == env_a.config.bird_x


def test_human_controller_edge_trigger() -> None:
    ctrl = HumanController()
    assert ctrl.get_action([0.5, 0.0, 0.5, 0.0, 0.0]) == Action.IDLE

    ctrl.trigger_jump()
    assert ctrl.get_action() == Action.JUMP
    # Next step returns IDLE without another trigger
    assert ctrl.get_action() == Action.IDLE


def test_settings_manager_persistence_and_corrupt_recovery(tmp_path: Path) -> None:
    cfg_path = tmp_path / "settings.json"
    mgr = SettingsManager(settings_path=cfg_path)
    mgr.set("gameplay", "difficulty", "hard")
    mgr.set("gameplay", "game_speed", 1.5)
    mgr.set("audio", "master_volume", 0.45)
    assert mgr.save() is True

    reloaded = SettingsManager(settings_path=cfg_path)
    assert reloaded.get("gameplay", "difficulty") == "hard"
    assert reloaded.get("gameplay", "game_speed") == 1.5
    assert reloaded.get("audio", "master_volume") == 0.45
    sim_cfg = reloaded.build_simulation_config()
    assert sim_cfg.pipe_gap == 140.0

    # Corrupt file falls back cleanly
    cfg_path.write_text("not valid json", encoding="utf-8")
    recovered = SettingsManager(settings_path=cfg_path)
    assert recovered.get("gameplay", "difficulty") == "normal"


def test_long_headless_simulation_stress_no_leaks_or_nans() -> None:
    """Run 10,000 fixed simulation steps with a simple heuristic policy."""
    cfg = SimulationConfig(ceiling_collision=True)
    env = FlappyEnvironment(config=cfg, seed=2026)

    episodes = 0
    best_score = 0
    max_pipe_count = 0

    for _ in range(10_000):
        obs = env.get_observation()
        assert len(obs) == 5
        assert all(math.isfinite(v) for v in obs)

        # Simple heuristic: jump if below gap midpoint and not already rising fast
        gap_mid_dy = 0.5 * (obs[3] + obs[4])
        action = Action.JUMP if (gap_mid_dy < -0.02 and obs[1] > -0.15) else Action.IDLE
        res = env.step(action)

        max_pipe_count = max(max_pipe_count, len(env.pipe_manager.pipes))
        best_score = max(best_score, env.get_score())
        if res.done:
            episodes += 1
            env.reset(seed=2026 + episodes)

    # Confirm pipes are continuously recycled (never leaks unbounded pipe objects)
    assert max_pipe_count <= 10
    assert math.isfinite(env.bird.y)
    assert best_score >= 20

    # Also verify repeated episode resets (e.g., 50 forced crash/reset cycles)
    reset_episodes = 0
    for _ in range(5_000):
        res = env.step(Action.IDLE)
        if res.done:
            reset_episodes += 1
            env.reset(seed=5000 + reset_episodes)
    assert reset_episodes >= 50
