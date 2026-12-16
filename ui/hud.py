"""In-game HUD, ready prompt, and optional performance monitor."""

from __future__ import annotations

import math

import pygame

from ui.buttons import draw_glass_panel
from ui.theme import THEME
from ui.typography import Typography


class GameHUD:
    """Renders score readout, READY prompt, and optional performance telemetry."""

    def __init__(self) -> None:
        self._pulse_time = 0.0

    def update(self, dt: float) -> None:
        self._pulse_time += dt

    def draw_score_hud(
        self,
        surface: pygame.Surface,
        typo: Typography,
        score: int,
        best_score: int,
    ) -> None:
        pill = pygame.Rect(572, 20, 136, 68)
        draw_glass_panel(surface, pill, alpha=210, radius=16)
        typo.draw_text(
            surface,
            str(score),
            (640, 44),
            size=36,
            color=THEME.TEXT_PRIMARY,
            bold=True,
            mono=True,
            align="center",
        )
        typo.draw_text(
            surface,
            f"BEST {best_score}",
            (640, 73),
            size=12,
            color=THEME.CYAN_BRIGHT,
            bold=True,
            mono=True,
            align="center",
        )

    def draw_ready_prompt(
        self,
        surface: pygame.Surface,
        typo: Typography,
        difficulty: str,
    ) -> None:
        pulse = 0.5 + 0.5 * math.sin(self._pulse_time * 4.2)
        border_col = tuple(
            int(THEME.CYAN_ACCENT[i] + (THEME.CYAN_BRIGHT[i] - THEME.CYAN_ACCENT[i]) * pulse)
            for i in range(3)
        )
        prompt_rect = pygame.Rect(420, 130, 440, 96)
        draw_glass_panel(
            surface,
            prompt_rect,
            bg_color=THEME.PANEL_BG,
            border_color=border_col,  # type: ignore[arg-type]
            alpha=228,
            radius=18,
        )
        typo.draw_text(
            surface,
            "PRESS SPACE TO START",
            (640, 166),
            size=26,
            color=THEME.TEXT_PRIMARY,
            bold=True,
            align="center",
        )
        typo.draw_text(
            surface,
            f"SPACE / UP : Jump   •   ESC : Pause   •   Mode: {difficulty.upper()}",
            (640, 200),
            size=14,
            color=THEME.TEXT_SECONDARY,
            mono=True,
            align="center",
        )

    def draw_performance_monitor(
        self,
        surface: pygame.Surface,
        typo: Typography,
        fps: float,
        sim_rate_hz: float,
        frame_time_ms: float,
        state_name: str,
        game_speed: float,
    ) -> None:
        panel = pygame.Rect(1024, 18, 238, 122)
        draw_glass_panel(
            surface,
            panel,
            bg_color=THEME.BG_DEEP_NAVY,
            border_color=THEME.PANEL_BORDER,
            alpha=215,
            radius=12,
            border_width=1,
        )
        typo.draw_text(
            surface,
            "PERF MONITOR [F3]",
            (1038, 30),
            size=12,
            color=THEME.CYAN_BRIGHT,
            bold=True,
            mono=True,
        )
        lines = [
            f"FPS:       {fps:6.1f}",
            f"Sim Rate:  {sim_rate_hz:6.1f} Hz ({game_speed:.2f}x)",
            f"Frame:     {frame_time_ms:6.2f} ms",
            f"State:     {state_name}",
        ]
        for idx, line in enumerate(lines):
            typo.draw_text(
                surface,
                line,
                (1038, 52 + idx * 20),
                size=13,
                color=THEME.TEXT_SECONDARY,
                mono=True,
            )
