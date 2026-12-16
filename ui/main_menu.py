"""Main menu screen for NEURAL PLAYGROUND."""

from __future__ import annotations

from typing import Callable

import pygame

from storage.score_manager import ScoreRecord
from ui.buttons import UIButton, draw_glass_panel
from ui.theme import THEME
from ui.typography import Typography


class MainMenuScreen:
    """Renders the dark scientific main menu overlay over the live animated environment."""

    def __init__(
        self,
        on_play: Callable[[], None],
        on_live_demo: Callable[[], None],
        on_training: Callable[[], None],
        on_network_lab: Callable[[], None],
        on_settings: Callable[[], None],
        on_quit: Callable[[], None],
        on_studio: Callable[[], None] | None = None,
        on_deep_nn_lab: Callable[[], None] | None = None,
    ) -> None:
        self.studio_btn = UIButton(
            pygame.Rect(110, 342, 300, 34),
            "NEURAL EVOLUTION STUDIO",
            on_click=on_studio or on_training,
            variant="primary",
            font_size=14,
        )
        self.deep_nn_btn = UIButton(
            pygame.Rect(110, 381, 300, 34),
            "DEEP NEURAL NETWORK LAB",
            on_click=on_deep_nn_lab or on_network_lab,
            variant="cyan",
            font_size=14,
        )
        self.play_btn = UIButton(
            pygame.Rect(110, 420, 300, 34),
            "PLAY SIMULATION  (HUMAN)",
            on_click=on_play,
            variant="secondary",
            font_size=14,
        )
        self.live_demo_btn = UIButton(
            pygame.Rect(110, 459, 300, 34),
            "LIVE AI DEMO  (WATCH AI)",
            on_click=on_live_demo,
            variant="cyan",
            font_size=14,
        )
        self.training_btn = UIButton(
            pygame.Rect(110, 498, 300, 34),
            "NEAT AI TRAINING LAB",
            on_click=on_training,
            variant="secondary",
            font_size=14,
        )
        self.network_lab_btn = UIButton(
            pygame.Rect(110, 537, 300, 34),
            "NEAT NEURAL NETWORK LAB",
            on_click=on_network_lab,
            variant="secondary",
            font_size=14,
        )
        self.settings_btn = UIButton(
            pygame.Rect(110, 578, 144, 36),
            "SETTINGS",
            on_click=on_settings,
            variant="secondary",
            font_size=14,
        )
        self.quit_btn = UIButton(
            pygame.Rect(266, 578, 144, 36),
            "EXIT",
            on_click=on_quit,
            variant="secondary",
            font_size=14,
        )
        self._buttons = [
            self.studio_btn,
            self.deep_nn_btn,
            self.play_btn,
            self.live_demo_btn,
            self.training_btn,
            self.network_lab_btn,
            self.settings_btn,
            self.quit_btn,
        ]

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
        score_record: ScoreRecord,
        difficulty: str,
    ) -> None:
        # Left scientific hero panel
        hero_rect = pygame.Rect(72, 74, 520, 566)
        draw_glass_panel(surface, hero_rect, alpha=232, radius=20)

        # Phase pill badge
        badge_rect = pygame.Rect(110, 108, 330, 28)
        pygame.draw.rect(surface, (18, 44, 72), badge_rect, border_radius=14)
        pygame.draw.rect(surface, THEME.CYAN_ACCENT, badge_rect, width=1, border_radius=14)
        typo.draw_text(
            surface,
            "PHASE 3  //  LIVE NEURAL VISUALIZER",
            badge_rect.center,
            size=13,
            color=THEME.CYAN_BRIGHT,
            bold=True,
            mono=True,
            align="center",
        )

        # Title branding
        typo.draw_text(
            surface,
            "NEURAL",
            (110, 156),
            size=48,
            color=THEME.TEXT_PRIMARY,
            bold=True,
            shadow=True,
        )
        typo.draw_text(
            surface,
            "PLAYGROUND",
            (110, 206),
            size=48,
            color=THEME.CYAN_BRIGHT,
            bold=True,
            shadow=True,
        )
        typo.draw_text(
            surface,
            "Deterministic Neuroevolution Flight Environment",
            (110, 266),
            size=17,
            color=THEME.VIOLET_GLOW,
            bold=True,
        )

        # Short explanation of the environment
        desc_lines = [
            "A modular, headless-capable side-scrolling physics lab built",
            "to benchmark human flight and future NEAT neural agents.",
            "Exposes normalized 5-input state telemetry every fixed step.",
        ]
        for idx, line in enumerate(desc_lines):
            typo.draw_text(
                surface,
                line,
                (110, 288 + idx * 16),
                size=13,
                color=THEME.TEXT_SECONDARY,
            )

        for btn in self._buttons:
            btn.draw(surface, typo)

        # Right-side Telemetry & Best Score Card
        stat_rect = pygame.Rect(834, 74, 374, 240)
        draw_glass_panel(surface, stat_rect, alpha=224, radius=18)

        typo.draw_text(
            surface,
            "BENCHMARK TELEMETRY",
            (864, 102),
            size=14,
            color=THEME.CYAN_BRIGHT,
            bold=True,
            mono=True,
        )
        pygame.draw.line(surface, THEME.PANEL_BORDER, (864, 128), (1178, 128), 1)

        typo.draw_text(surface, "BEST SCORE", (864, 146), size=14, color=THEME.TEXT_MUTED, bold=True)
        typo.draw_text(
            surface,
            str(score_record.best_score),
            (864, 170),
            size=44,
            color=THEME.TEXT_PRIMARY,
            bold=True,
            mono=True,
        )

        typo.draw_text(surface, "BEST SURVIVAL", (1035, 146), size=14, color=THEME.TEXT_MUTED, bold=True)
        typo.draw_text(
            surface,
            f"{score_record.best_survival_time:.1f}s",
            (1035, 176),
            size=28,
            color=THEME.CYAN_BRIGHT,
            bold=True,
            mono=True,
        )

        pygame.draw.line(surface, THEME.PANEL_BORDER, (864, 232), (1178, 232), 1)
        typo.draw_text(
            surface,
            f"Runs: {score_record.total_runs}",
            (864, 250),
            size=15,
            color=THEME.TEXT_SECONDARY,
            mono=True,
        )
        typo.draw_text(
            surface,
            f"Mode: {difficulty.upper()}",
            (1035, 250),
            size=15,
            color=THEME.VIOLET_GLOW,
            bold=True,
            mono=True,
        )
        typo.draw_text(
            surface,
            f"Pipes Cleared: {score_record.total_pipes_passed}",
            (864, 276),
            size=15,
            color=THEME.TEXT_SECONDARY,
            mono=True,
        )

        # Controls hint bar
        hint_rect = pygame.Rect(834, 540, 374, 74)
        draw_glass_panel(surface, hint_rect, alpha=210, radius=14)
        typo.draw_text(
            surface,
            "ENTER / SPACE : Start   •   F11 : Fullscreen",
            (1021, 564),
            size=14,
            color=THEME.TEXT_SECONDARY,
            mono=True,
            align="center",
        )
        typo.draw_text(
            surface,
            "F3 : Perf HUD   •   ESC : Pause / Back",
            (1021, 588),
            size=14,
            color=THEME.TEXT_MUTED,
            mono=True,
            align="center",
        )
