"""Game Over summary overlay with run metrics and transitions."""

from __future__ import annotations

from typing import Callable

import pygame

from ui.buttons import UIButton, draw_glass_panel
from ui.theme import THEME
from ui.typography import Typography


class GameOverScreen:
    """Displays final run metrics, best score, collision source, and restart controls."""

    def __init__(
        self,
        on_restart: Callable[[], None],
        on_main_menu: Callable[[], None],
    ) -> None:
        self.restart_btn = UIButton(
            pygame.Rect(420, 476, 210, 48),
            "PLAY AGAIN  (R)",
            on_click=on_restart,
            variant="primary",
            font_size=17,
        )
        self.menu_btn = UIButton(
            pygame.Rect(650, 476, 210, 48),
            "MAIN MENU",
            on_click=on_main_menu,
            variant="secondary",
            font_size=17,
        )
        self._buttons = [self.restart_btn, self.menu_btn]
        self._reveal_t = 0.0

    def reset_animation(self) -> None:
        self._reveal_t = 0.0

    def update(self, mouse_pos: tuple[int, int], dt: float) -> None:
        self._reveal_t = min(1.0, self._reveal_t + dt * 4.5)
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
        final_score: int,
        best_score: int,
        pipes_passed: int,
        survival_time: float,
        collision_source: str,
        is_new_best: bool,
    ) -> None:
        alpha_bg = int(160 * self._reveal_t)
        backdrop = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        backdrop.fill((8, 12, 24, alpha_bg))
        surface.blit(backdrop, (0, 0))

        slide_offset = int((1.0 - self._reveal_t) * 26)
        panel = pygame.Rect(370, 140 + slide_offset, 540, 420)
        draw_glass_panel(surface, panel, alpha=int(244 * self._reveal_t), radius=20)

        # Header
        typo.draw_text(
            surface,
            "RUN TERMINATED",
            (640, 184 + slide_offset),
            size=32,
            color=THEME.TEXT_PRIMARY,
            bold=True,
            align="center",
        )
        reason_text = f"IMPACT: {collision_source.replace('_', ' ')}"
        typo.draw_text(
            surface,
            reason_text,
            (640, 218 + slide_offset),
            size=14,
            color=THEME.DANGER,
            bold=True,
            mono=True,
            align="center",
        )

        if is_new_best:
            badge = pygame.Rect(555, 238 + slide_offset, 170, 26)
            pygame.draw.rect(surface, (14, 72, 92), badge, border_radius=13)
            pygame.draw.rect(surface, THEME.CYAN_BRIGHT, badge, 1, border_radius=13)
            typo.draw_text(
                surface,
                "NEW BEST RECORD!",
                badge.center,
                size=13,
                color=THEME.CYAN_BRIGHT,
                bold=True,
                mono=True,
                align="center",
            )

        # 2x2 Metrics Grid
        cards = [
            ("FINAL SCORE", str(final_score), THEME.TEXT_PRIMARY, (410, 282 + slide_offset)),
            ("BEST SCORE", str(best_score), THEME.CYAN_BRIGHT, (650, 282 + slide_offset)),
            ("PIPES PASSED", str(pipes_passed), THEME.VIOLET_GLOW, (410, 372 + slide_offset)),
            ("SURVIVAL TIME", f"{survival_time:.2f}s", THEME.SUCCESS, (650, 372 + slide_offset)),
        ]
        for label, val, col, (x, y) in cards:
            card_rect = pygame.Rect(x, y, 220, 76)
            draw_glass_panel(
                surface,
                card_rect,
                bg_color=THEME.BG_CHARCOAL,
                border_color=THEME.PANEL_BORDER,
                alpha=230,
                radius=12,
                border_width=1,
            )
            typo.draw_text(surface, label, (x + 16, y + 14), size=12, color=THEME.TEXT_MUTED, bold=True)
            typo.draw_text(surface, val, (x + 16, y + 36), size=28, color=col, bold=True, mono=True)

        # Shift buttons smoothly during transition
        for btn in self._buttons:
            orig_y = btn.rect.y
            btn.rect.y = 476 + slide_offset
            btn.draw(surface, typo)
            btn.rect.y = orig_y
