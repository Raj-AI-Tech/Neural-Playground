"""Automated smoke tests for AudioManager fallback, viewport mapping, and app state loop."""

from __future__ import annotations

from pathlib import Path

import pygame
import pytest

from ai.training_config import TrainingConfig
from audio.audio_manager import AudioManager
from core.application import NeuralPlaygroundApp
from core.event_manager import ViewportTransform
from game.game_state import GameState
from storage.settings_manager import SettingsManager


def test_audio_manager_graceful_fallback_on_missing_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    audio = AudioManager(assets_dir=tmp_path / "nonexistent_audio")
    # Must never crash even with missing assets
    audio.play_sfx("jump")
    audio.play_sfx("score")
    audio.start_music()
    audio.configure(master_volume=0.5, sfx_volume=0.5, music_enabled=False)
    audio.shutdown()


def test_viewport_transform_preserves_aspect_and_maps_coords() -> None:
    vp = ViewportTransform(logical_width=1280, logical_height=720)
    # Ultrawide window -> pillarboxed horizontally
    vp.update(2560, 1080)
    assert vp.dest_height == 1080
    assert vp.dest_width == 1920
    assert vp.offset_x == 320
    assert vp.offset_y == 0

    # Center of window maps to center of logical canvas
    assert vp.window_to_logical((1280, 540)) == (640, 360)


def test_app_all_states_and_gameplay_cycle_headless(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")

    settings = SettingsManager(tmp_path / "settings.json")
    t_cfg = TrainingConfig(
        checkpoint_dir=tmp_path / "checkpoints",
        champion_dir=tmp_path / "champions",
        history_path=tmp_path / "training_history.json",
    )
    app = NeuralPlaygroundApp(settings_manager=settings, training_config=t_cfg)
    app.scores.path = tmp_path / "scores.json"

    try:
        # Walk every state and render
        for state in (
            GameState.MAIN_MENU,
            GameState.NEURAL_EVOLUTION_STUDIO,
            GameState.DEEP_NN_LAB,
            GameState.LIVE_AI_DEMO,
            GameState.NEURAL_NETWORK_LAB,
            GameState.TRAINING,
            GameState.SETTINGS,
            GameState.READY,
            GameState.PLAYING,
            GameState.PAUSED,
            GameState.GAME_OVER,
        ):
            app.state_manager.set_state(state)
            app._update(1.0 / 60.0)
            app._render()
            if state in (GameState.TRAINING, GameState.NEURAL_EVOLUTION_STUDIO, GameState.DEEP_NN_LAB):
                # Confirm dark scientific panels (not empty sky)
                px = app.logical_surface.get_at((700, 150))
                assert px[0] < 60 and px[1] < 60, f"{state.value} rendered unexpected background {px}"

        # Verify actual READY -> PLAYING -> PAUSED -> PLAYING -> GAME_OVER cycle
        app._enter_ready_state()
        assert app.state_manager.state == GameState.READY

        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE, repeat=False))
        app._process_frame_events()
        assert app.state_manager.state == GameState.PLAYING

        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE, repeat=False))
        app._process_frame_events()
        assert app.state_manager.state == GameState.PAUSED

        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE, repeat=False))
        app._process_frame_events()
        assert app.state_manager.state == GameState.PLAYING

        # Run frames until bird hits ground -> GAME_OVER
        for _ in range(300):
            app._update(1.0 / 60.0)
            if app.state_manager.state == GameState.GAME_OVER:
                break
        assert app.state_manager.state == GameState.GAME_OVER
    finally:
        app.shutdown()
