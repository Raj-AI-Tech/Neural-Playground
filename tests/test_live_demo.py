"""Tests for isolated LIVE AI DEMO session, real NEAT control, and lifecycle transitions."""

from __future__ import annotations

from pathlib import Path

import neat
import pygame
import pytest

from ai.live_demo import LiveAIDemoSession
from ai.training_config import TrainingConfig
from ai.training_manager import TrainingManager
from core.application import NeuralPlaygroundApp
from game.game_state import GameState
from storage.genome_manager import GenomeManager
from storage.settings_manager import SettingsManager


def _make_small_neat_cfg(tmp_path: Path) -> Path:
    src = Path(__file__).resolve().parent.parent / "config" / "neat_config.txt"
    text = src.read_text(encoding="utf-8").replace(
        "pop_size               = 100",
        "pop_size               = 12",
    )
    out = tmp_path / "neat.txt"
    out.write_text(text, encoding="utf-8")
    return out


def test_live_demo_labels_untrained_honestly_when_no_champion_exists(tmp_path: Path) -> None:
    cfg_path = _make_small_neat_cfg(tmp_path)
    t_cfg = TrainingConfig(
        neat_config_path=cfg_path,
        checkpoint_dir=tmp_path / "ckpts",
        champion_dir=tmp_path / "champs",
        history_path=tmp_path / "history.json",
    )
    demo = LiveAIDemoSession(training_config=t_cfg)
    cand = demo.start_session()

    assert cand.is_trained is False
    assert "UNTRAINED" in cand.source_label
    telemetry = demo.get_telemetry()
    assert telemetry.ai_status == "ACTIVE"
    assert len(telemetry.last_inputs) == 5
    assert telemetry.last_decision in ("JUMP", "DO NOTHING")


def test_live_demo_loads_saved_champion_and_steps_real_network(tmp_path: Path) -> None:
    cfg_path = _make_small_neat_cfg(tmp_path)
    t_cfg = TrainingConfig(
        neat_config_path=cfg_path,
        checkpoint_dir=tmp_path / "ckpts",
        champion_dir=tmp_path / "champs",
        history_path=tmp_path / "history.json",
    )
    # Save a trained champion genome cleanly
    from ai.training_config import load_and_validate_neat_config

    neat_cfg = load_and_validate_neat_config(cfg_path)
    pop = neat.Population(neat_cfg, seed=42)
    gid, genome = next(iter(pop.population.items()))
    gm = GenomeManager(t_cfg.champion_dir)
    gm.save_genome(genome, generation=4, fitness=42.5, pipes_passed=4)

    demo = LiveAIDemoSession(training_config=t_cfg)
    cand = demo.start_session()
    assert cand.is_trained is True
    assert cand.source_label == "TRAINED CHAMPION"
    assert cand.genome_id == gid
    assert cand.generation == 4

    # Step simulation and verify bird moves under real physics + pipe progression
    y0 = demo.env.bird.y
    pipe_x0 = demo.env.pipe_manager.pipes[0].x
    for _ in range(15):
        res = demo.step_once()
        if res.done:
            break

    assert demo.env.steps >= 1
    assert demo.env.bird.y != y0
    assert demo.env.pipe_manager.pipes[0].x < pipe_x0

    # Verify replay resets environment cleanly
    demo.replay()
    assert demo.env.steps == 0
    assert demo.env.is_alive() is True
    assert demo.env.scoring.score == 0


def test_live_demo_runs_concurrently_and_independently_of_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")

    cfg_path = _make_small_neat_cfg(tmp_path)
    t_cfg = TrainingConfig(
        neat_config_path=cfg_path,
        max_steps_per_episode=600,
        training_speed=0.0,
        checkpoint_dir=tmp_path / "ckpts",
        champion_dir=tmp_path / "champs",
        history_path=tmp_path / "history.json",
    )
    settings = SettingsManager(tmp_path / "settings.json")
    app = NeuralPlaygroundApp(settings_manager=settings, training_config=t_cfg)
    app.scores.path = tmp_path / "scores.json"

    try:
        # Start background training AND enter LIVE_AI_DEMO concurrently
        app.training_manager.start(max_generations=2)
        app._start_live_ai_demo()
        assert app.state_manager.state == GameState.LIVE_AI_DEMO
        assert app.live_demo.env is not app.env

        # Verify demo steps continuously without accidental pause
        steps_before = app.live_demo.env.steps
        for _ in range(10):
            app._update(1.0 / 60.0)
            app._render()
        assert app.live_demo.env.steps > steps_before

        # Test Pause & Resume repeatedly
        for _ in range(2):
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE, repeat=False))
            app._process_frame_events()
            assert app.state_manager.state == GameState.PAUSED
            paused_steps = app.live_demo.env.steps
            app._update(1.0 / 60.0)
            assert app.live_demo.env.steps == paused_steps

            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE, repeat=False))
            app._process_frame_events()
            assert app.state_manager.state == GameState.LIVE_AI_DEMO
            app._update(1.0 / 60.0)
            assert app.live_demo.env.steps > paused_steps

        # Test 5x speed steps ~5x faster per frame than 1x
        app._replay_live_demo()
        app._set_demo_speed(5.0)
        app.demo_clock.reset_accumulator()
        app._update(1.0 / 60.0)
        assert app.live_demo.env.steps >= 4

        # Test genome switching
        app._switch_demo_genome()
        assert app.state_manager.state == GameState.LIVE_AI_DEMO
        assert app.live_demo.env.steps == 0
    finally:
        app.shutdown()
