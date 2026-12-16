"""Game state manager with smooth screen transition fade."""

from __future__ import annotations

import pygame

from game.game_state import GameState


class StateManager:
    """Manages active GameState and smooth visual fade transitions."""

    def __init__(self, initial_state: GameState = GameState.MAIN_MENU) -> None:
        self.state: GameState = initial_state
        self.previous_state: GameState | None = None
        self._fade_alpha: float = 0.0
        self._fade_speed: float = 950.0  # alpha units per second

    def set_state(self, new_state: GameState, transition: bool = True) -> None:
        """Transition to a new GameState with an optional smooth cross-fade flash."""
        if new_state == self.state:
            return
        self.previous_state = self.state
        self.state = new_state
        if transition:
            self._fade_alpha = 180.0

    def update_transition(self, dt: float) -> None:
        """Decay transition overlay alpha smoothly."""
        if self._fade_alpha > 0.0:
            self._fade_alpha = max(0.0, self._fade_alpha - self._fade_speed * dt)

    def draw_transition(self, surface: pygame.Surface) -> None:
        """Render subtle fade overlay during state transitions."""
        if self._fade_alpha <= 1.0:
            return
        overlay = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        overlay.fill((10, 14, 28, int(self._fade_alpha)))
        surface.blit(overlay, (0, 0))
