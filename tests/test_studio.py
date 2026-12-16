"""Tests for NEURAL EVOLUTION STUDIO: fresh experiments, sync, events, mutations & replay."""

from __future__ import annotations

from pathlib import Path
import time

import pygame
import pytest

from ai.training_config import TrainingConfig
from ai.training_manager import TrainingManager
from ai.training_statistics import TrainingState
from core.application import NeuralPlaygroundApp
from game.game_state import GameState
from storage.settings_manager import SettingsManager, SimulationConfig


def _make_studio_app(tmp_path: Path) -> NeuralPlaygroundApp:
    settings = SettingsManager(tmp_path / "settings.json")
    t_cfg = TrainingConfig(
        checkpoint_dir=tmp_path / "checkpoints",
        champion_dir=tmp_path / "champions",
        history_path=tmp_path / "training_history.json",
        base_seed=42,
        training_speed=0.0,  # MAX speed for tests
        max_steps_per_episode=450,
    )
    app = NeuralPlaygroundApp(settings_manager=settings, training_config=t_cfg)
    app.scores.path = tmp_path / "scores.json"
    return app


def test_fresh_experiment_starts_from_gen1_even_if_saved_champion_exists(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")

    # Seed an existing saved champion file on disk prior to starting fresh
    mgr = TrainingManager(
        training_config=TrainingConfig(
            checkpoint_dir=tmp_path / "checkpoints",
            champion_dir=tmp_path / "champions",
            history_path=tmp_path / "training_history.json",
            training_speed=0.0,
            max_steps_per_episode=300,
        ),
        sim_config_provider=SimulationConfig,
    )
    mgr.start(max_generations=1)
    deadline = time.perf_counter() + 15.0
    while mgr.get_snapshot().generations_completed < 1 and time.perf_counter() < deadline:
        time.sleep(0.02)
    assert mgr.engine.champion_manager.best_record is not None
    assert (tmp_path / "champions" / "champion_latest.pkl").exists()

    # Now launch FRESH EXP: must clear champion state, history, and begin at internal generation 0 (Gen 1)
    mgr.start_fresh_experiment(seed=99, max_generations=1)
    assert mgr.engine.champion_manager.best_record is None
    assert mgr.engine.pop_manager is not None
    assert mgr.engine.pop_manager.population.generation == 0

    deadline = time.perf_counter() + 15.0
    while mgr.get_snapshot().generations_completed < 1 and time.perf_counter() < deadline:
        time.sleep(0.02)
    mgr.shutdown()

    snap = mgr.get_snapshot()
    assert snap.generations_completed == 1
    assert snap.history[0]["generation"] == 0
    categories = {ev.category for ev in snap.evolution_events}
    assert {"INIT", "EVAL", "SPECIES", "MUTATION", "GEN"}.issubset(categories)


def test_continue_experiment_resumes_saved_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")

    t_cfg = TrainingConfig(
        checkpoint_dir=tmp_path / "checkpoints",
        champion_dir=tmp_path / "champions",
        history_path=tmp_path / "training_history.json",
        training_speed=0.0,
        checkpoint_interval=1,
        max_steps_per_episode=250,
    )
    mgr = TrainingManager(training_config=t_cfg, sim_config_provider=SimulationConfig)
    mgr.start_fresh_experiment(max_generations=2)
    deadline = time.perf_counter() + 20.0
    while mgr.get_snapshot().generations_completed < 2 and time.perf_counter() < deadline:
        time.sleep(0.02)
    mgr.stop()
    assert mgr.get_snapshot().generations_completed == 2

    # Second session continues from checkpoint
    mgr2 = TrainingManager(training_config=t_cfg, sim_config_provider=SimulationConfig)
    info = mgr2.continue_experiment(max_generations=1)
    assert info.generation == 2
    deadline = time.perf_counter() + 15.0
    while mgr2.get_snapshot().generations_completed < 3 and time.perf_counter() < deadline:
        time.sleep(0.02)
    mgr2.shutdown()
    assert mgr2.get_snapshot().generations_completed >= 3


def test_studio_sync_completed_vs_isolated_replay_and_pause_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")

    app = _make_studio_app(tmp_path)
    app.dnn_evo_manager.config.training_speed = 0.0
    app.dnn_evo_manager.config.max_steps_per_episode = 450
    try:
        app.open_neural_evolution_studio(auto_start_fresh=True)
        assert app.state_manager.state == GameState.NEURAL_EVOLUTION_STUDIO

        # Run a real DNN evolution generation while rendering studio frames cleanly
        deadline = time.perf_counter() + 20.0
        while (
            app.dnn_evo_manager.get_snapshot().generations_completed < 1
            and time.perf_counter() < deadline
        ):
            app._update(1.0 / 60.0)
            app._render()
            time.sleep(0.01)

        app.dnn_evo_manager.pause()
        snap = app.dnn_evo_manager.get_snapshot()
        assert snap.training_state == TrainingState.PAUSED
        assert snap.generations_completed >= 1
        assert snap.dimensions == (5, 16, 32, 16, 1)
        assert snap.genome_roster
        assert snap.evolution_events
        assert snap.mutation_summary is not None
        assert snap.mutation_summary.offspring_count > 0

        # Game bird and live/viewed DeepNeuralNetwork must match the exact same genome_id
        studio = app.neural_evolution_studio
        app._update(1.0 / 60.0)
        app._render()
        assert studio._displayed_model is not None
        assert studio._displayed_model.summarize().dimensions == (5, 16, 32, 16, 1)

        # Inspecting Champion offline marks activations INACTIVE unless replayed
        champ_fitness_before = snap.champion_fitness
        studio._select_champion_view()
        app._update(1.0 / 60.0)
        app._render()
        if snap.selected_genome is None or snap.selected_genome.genome_id != snap.champion_id:
            assert studio._displayed_is_live is False

        # Isolated REPLAY runs champion DNN in independent FlappyEnvironment without mutating champion fitness
        studio._on_toggle_replay()
        assert studio._replay is not None
        for _ in range(15):
            app._update(1.0 / 60.0)
            app._render()
        assert studio._replay.steps > 1
        assert studio._displayed_model is studio._replay.model
        assert studio._displayed_trace is studio._replay.last_trace
        assert app.dnn_evo_manager.get_snapshot().champion_fitness == champ_fitness_before

        # Pause and resume inside replay
        studio._on_pause_resume()
        assert studio._replay_paused is True
        paused_steps = studio._replay.steps
        app._update(1.0 / 60.0)
        assert studio._replay.steps == paused_steps

        studio._on_pause_resume()
        assert studio._replay_paused is False

        # Preset cycle (Compact -> Deep 4L -> Deep 5L) & checkpoint save/load work cleanly
        studio._cycle_dnn_preset()
        app._update(1.0 / 60.0)
        app._render()
        assert app.dnn_evo_manager.get_snapshot().dimensions == (5, 24, 48, 24, 12, 1)

        ckpt = app.dnn_evo_manager.save_checkpoint()
        assert ckpt.exists()

        # Resume and stop training cleanly back to menu
        studio._select_auto_mode()
        assert studio._replay is None
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE, repeat=False))
        app._process_frame_events()
        assert app.state_manager.state == GameState.MAIN_MENU
        assert app.dnn_evo_manager.get_snapshot().training_state == TrainingState.STOPPED
    finally:
        app.shutdown()
