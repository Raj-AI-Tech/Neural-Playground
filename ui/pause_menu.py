"""Pause overlay screen preserving current simulation state."""

from __future__ import annotations

from typing import Callable

import pygame

from ui.buttons import UIButton, draw_glass_panel
from ui.theme import THEME
from ui.typography import Typography


class PauseMenuScreen:
    """Pause overlay offering Resume, Restart, and Return to Main Menu."""

    def __init__(
        self,
        on_resume: Callable[[], None],
        on_restart: Callable[[], None],
        on_main_menu: Callable[[], None],
    ) -> None:
        self.resume_btn = UIButton(
            pygame.Rect(490, 340, 300, 48),
            "RESUME  (ESC)",
            on_click=on_resume,
            variant="primary",
            font_size=18,
        )
        self.restart_btn = UIButton(
            pygame.Rect(490, 402, 300, 46),
            "RESTART  (R)",
            on_click=on_restart,
            variant="cyan",
            font_size=17,
        )
        self.menu_btn = UIButton(
            pygame.Rect(490, 462, 300, 44),
            "MAIN MENU",
            on_click=on_main_menu,
            variant="secondary",
            font_size=17,
        )
        self._buttons = [self.resume_btn, self.restart_btn, self.menu_btn]

    def update(self, mouse_pos: tuple[int, int], dt: float) -> None:
        for btn in self._buttons:
            btn.update(mouse_pos, dt)

    def handle_event(self, event: pygame.event.Event, mouse_pos: tuple[int, int]) -> bool:
        for btn in self._buttons:
            if btn.handle_event(event, mouse_pos):
                return True
        return False

    def draw(
        self,
        surface: pygame.Surface,
        typo: Typography,
        score: int,
        survival_time: float,
    ) -> None:
        backdrop = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        backdrop.fill((8, 12, 24, 155))
        surface.blit(backdrop, (0, 0))

        panel = pygame.Rect(430, 175, 420, 370)
        draw_glass_panel(surface, panel, alpha=244, radius=20)

        typo.draw_text(
            surface,
            "SIMULATION PAUSED",
            (640, 224),
            size=28,
            color=THEME.TEXT_PRIMARY,
            bold=True,
            align="center",
        )
        typo.draw_text(
            surface,
            f"Score: {score}    •    Elapsed: {survival_time:.1f}s",
            (640, 268),
            size=17,
            color=THEME.CYAN_BRIGHT,
            mono=True,
            align="center",
        )
        pygame.draw.line(surface, THEME.PANEL_BORDER, (485, 304), (795, 304), 1)

        for btn in self._buttons:
            btn.draw(surface, typo)
