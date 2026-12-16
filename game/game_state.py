"""Simulation game state enumeration."""

from __future__ import annotations

from enum import Enum


class GameState(str, Enum):
    """High-level application and simulation states."""

    MAIN_MENU = "MAIN_MENU"
    NEURAL_EVOLUTION_STUDIO = "NEURAL_EVOLUTION_STUDIO"
    TRAINING = "TRAINING"
    LIVE_AI_DEMO = "LIVE_AI_DEMO"
    NEURAL_NETWORK_LAB = "NEURAL_NETWORK_LAB"
    DEEP_NN_LAB = "DEEP_NN_LAB"
    SETTINGS = "SETTINGS"
    READY = "READY"
    PLAYING = "PLAYING"
    PAUSED = "PAUSED"
    GAME_OVER = "GAME_OVER"
