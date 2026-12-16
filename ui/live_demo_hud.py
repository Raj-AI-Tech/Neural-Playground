"""Live AI Demo HUD, interactive controls, and Game Over overlay."""

from __future__ import annotations

from typing import Callable

import pygame

from ai.live_demo import LiveDemoTelemetry
from ui.buttons import UIButton, UISegmentedControl, draw_glass_panel
from ui.theme import THEME
from ui.typography import Typography


class LiveDemoOverlay:
    """Renders real-time NEAT AI telemetry and controls over the live Flappy Bird world."""

    def __init__(
        self,
        on_toggle_pause: Callable[[], None],
        on_replay: Callable[[], None],
        on_switch_genome: Callable[[], None],
        on_speed_change: Callable[[float], None],
        on_main_menu: Callable[[], None],
    ) -> None:
        self.pause_btn = UIButton(
            pygame.Rect(28, 646, 128, 42),
            "PAUSE",
            on_click=on_toggle_pause,
            variant="cyan",
            font_size=15,
        )
        self.replay_btn = UIButton(
            pygame.Rect(166, 646, 128, 42),
            "REPLAY (R)",
            on_click=on_replay,
            variant="primary",
            font_size=15,
        )
        self.switch_btn = UIButton(
            pygame.Rect(304, 646, 184, 42),
            "SWITCH GENOME (N)",
            on_click=on_switch_genome,
            variant="secondary",
            font_size=14,
        )
        self.speed_seg = UISegmentedControl(
            pygame.Rect(510, 632, 390, 64),
            "Simulation Speed",
            [("1x", 1.0), ("2x", 2.0), ("5x", 5.0), ("MAX", 15.0)],
            1.0,
            on_change=on_speed_change,
        )
        self.menu_btn = UIButton(
            pygame.Rect(1086, 646, 166, 42),
            "MAIN MENU",
            on_click=on_main_menu,
            variant="secondary",
            font_size=15,
        )
        self._bar_widgets = [
            self.pause_btn,
            self.replay_btn,
            self.switch_btn,
            self.speed_seg,
            self.menu_btn,
        ]

        # Game Over overlay buttons
        self.go_replay_btn = UIButton(
            pygame.Rect(370, 468, 190, 46),
            "REPLAY  (R)",
            on_click=on_replay,
            variant="primary",
            font_size=16,
        )
        self.go_switch_btn = UIButton(
            pygame.Rect(574, 468, 190, 46),
            "NEXT GENOME  (N)",
            on_click=on_switch_genome,
            variant="cyan",
            font_size=15,
        )
        self.go_menu_btn = UIButton(
            pygame.Rect(778, 468, 132, 46),
            "MENU",
            on_click=on_main_menu,
            variant="secondary",
            font_size=16,
        )
        self._go_buttons = [self.go_replay_btn, self.go_switch_btn, self.go_menu_btn]
        self.is_game_over: bool = False

    def sync_speed(self, speed: float) -> None:
        choices = (1.0, 2.0, 5.0, 15.0)
        self.speed_seg.selected_value = min(choices, key=lambda c: abs(c - speed))

    def update(self, mouse_pos: tuple[int, int], dt: float, is_paused: bool, is_game_over: bool) -> None:
        self.is_game_over = is_game_over
        self.pause_btn.label = "RESUME" if is_paused else "PAUSE"
        self.pause_btn.variant = "primary" if is_paused else "cyan"
        for w in self._bar_widgets:
            w.update(mouse_pos, dt)  # type: ignore[attr-defined]
        if is_game_over:
            for btn in self._go_buttons:
                btn.update(mouse_pos, dt)

    def handle_event(
        self,
        event: pygame.event.Event,
        mouse_pos: tuple[int, int],
    ) -> bool:
        if self.is_game_over:
            for btn in self._go_buttons:
                if btn.handle_event(event, mouse_pos):
                    return True
        for w in self._bar_widgets:
            if w.handle_event(event, mouse_pos):  # type: ignore[attr-defined]
                return True
        return False

    def draw_hud(
        self,
        surface: pygame.Surface,
        typo: Typography,
        telemetry: LiveDemoTelemetry,
    ) -> None:
        # Left top AI Telemetry Panel (compact over sky)
        panel = pygame.Rect(18, 16, 376, 224)
        draw_glass_panel(surface, panel, bg_color=THEME.BG_DEEP_NAVY, alpha=218, radius=14)

        typo.draw_text(
            surface,
            "LIVE AI DEMO",
            (34, 34),
            size=15,
            color=THEME.CYAN_BRIGHT,
            bold=True,
            mono=True,
        )

        # AI Status Pill
        if telemetry.ai_status == "ACTIVE":
            st_col = THEME.SUCCESS
        elif telemetry.ai_status == "PAUSED":
            st_col = THEME.WARNING
        else:
            st_col = THEME.DANGER

        st_pill = pygame.Rect(274, 26, 104, 24)
        pygame.draw.rect(surface, (18, 26, 46), st_pill, border_radius=12)
        pygame.draw.rect(surface, st_col, st_pill, 1, border_radius=12)
        typo.draw_text(
            surface,
            telemetry.ai_status,
            st_pill.center,
            size=12,
            color=st_col,
            bold=True,
            mono=True,
            align="center",
        )

        # Trained vs Untrained badge
        src_col = THEME.CYAN_BRIGHT if telemetry.is_trained else THEME.WARNING
        src_bg = (14, 58, 76) if telemetry.is_trained else (66, 44, 14)
        src_rect = pygame.Rect(34, 58, 344, 24)
        pygame.draw.rect(surface, src_bg, src_rect, border_radius=8)
        pygame.draw.rect(surface, src_col, src_rect, 1, border_radius=8)
        typo.draw_text(
            surface,
            f"{telemetry.source_label}  ({telemetry.candidate_index + 1}/{telemetry.candidate_count})",
            src_rect.center,
            size=12,
            color=src_col,
            bold=True,
            mono=True,
            align="center",
        )

        gen_str = f"Gen {telemetry.generation}" if telemetry.generation is not None else "Gen —"
        gid_str = f"#{telemetry.genome_id}" if telemetry.genome_id is not None else "—"
        speed_label = "MAX" if telemetry.speed_multiplier >= 14.0 else f"{telemetry.speed_multiplier:.0f}x"

        typo.draw_text(
            surface,
            f"Genome: {gid_str}  ({gen_str})   Speed: {speed_label}",
            (34, 94),
            size=14,
            color=THEME.TEXT_PRIMARY,
            mono=True,
        )
        typo.draw_text(
            surface,
            f"Score: {telemetry.score}    Pipes: {telemetry.pipes_passed}    Time: {telemetry.survival_time:.1f}s",
            (34, 118),
            size=14,
            color=THEME.TEXT_SECONDARY,
            mono=True,
        )

        # Output value + threshold bar
        typo.draw_text(
            surface,
            f"NN Output: {telemetry.last_output:.3f}",
            (34, 146),
            size=14,
            color=THEME.TEXT_PRIMARY,
            mono=True,
        )
        dec_col = THEME.CYAN_BRIGHT if telemetry.last_decision == "JUMP" else THEME.TEXT_MUTED
        typo.draw_text(
            surface,
            f"Decision: {telemetry.last_decision}",
            (378, 146),
            size=14,
            color=dec_col,
            bold=True,
            mono=True,
            align="topright",
        )

        bar_bg = pygame.Rect(34, 172, 344, 12)
        pygame.draw.rect(surface, (28, 36, 60), bar_bg, border_radius=6)
        fill_ratio = max(0.0, min(1.0, telemetry.last_output))
        fill_w = max(4, int(bar_bg.width * fill_ratio))
        pygame.draw.rect(
            surface,
            THEME.CYAN_BRIGHT if telemetry.last_decision == "JUMP" else THEME.VIOLET_HOVER,
            pygame.Rect(bar_bg.left, bar_bg.top, fill_w, bar_bg.height),
            border_radius=6,
        )
        # Threshold tick at 0.50
        tx = bar_bg.left + bar_bg.width // 2
        pygame.draw.line(surface, THEME.TEXT_PRIMARY, (tx, bar_bg.top - 2), (tx, bar_bg.bottom + 2), 2)

        # Untrained warning / origin detail
        notice = telemetry.notice_message if not telemetry.is_trained else telemetry.origin_detail
        typo.draw_text(
            surface,
            notice[:48],
            (34, 198),
            size=12,
            color=THEME.WARNING if not telemetry.is_trained else THEME.TEXT_MUTED,
            mono=True,
        )

        # Bottom control strip positioned over ground band
        bar_panel = pygame.Rect(16, 622, 1248, 82)
        draw_glass_panel(surface, bar_panel, bg_color=THEME.BG_DEEP_NAVY, alpha=232, radius=14)
        for w in self._bar_widgets:
            w.draw(surface, typo)  # type: ignore[attr-defined]

    def draw_game_over_modal(
        self,
        surface: pygame.Surface,
        typo: Typography,
        telemetry: LiveDemoTelemetry,
    ) -> None:
        backdrop = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        backdrop.fill((8, 12, 24, 150))
        surface.blit(backdrop, (0, 0))

        panel = pygame.Rect(340, 140, 600, 398)
        draw_glass_panel(surface, panel, alpha=244, radius=20)

        typo.draw_text(
            surface,
            "LIVE AI DEMO — RUN COMPLETE",
            (640, 184),
            size=26,
            color=THEME.TEXT_PRIMARY,
            bold=True,
            align="center",
        )
        typo.draw_text(
            surface,
            f"IMPACT: {telemetry.collision_source.replace('_', ' ')}   •   {telemetry.source_label}",
            (640, 218),
            size=13,
            color=THEME.DANGER if telemetry.is_trained else THEME.WARNING,
            bold=True,
            mono=True,
            align="center",
        )

        cards = [
            ("FINAL SCORE", str(telemetry.score), THEME.TEXT_PRIMARY, (380, 254)),
            ("GENOME / GEN", f"#{telemetry.genome_id} / G{telemetry.generation}", THEME.CYAN_BRIGHT, (650, 254)),
            ("PIPES PASSED", str(telemetry.pipes_passed), THEME.VIOLET_GLOW, (380, 344)),
            ("SURVIVAL TIME", f"{telemetry.survival_time:.2f}s", THEME.SUCCESS, (650, 344)),
        ]
        for label, val, col, (x, y) in cards:
            c_rect = pygame.Rect(x, y, 250, 76)
            draw_glass_panel(
                surface,
                c_rect,
                bg_color=THEME.BG_CHARCOAL,
                border_color=THEME.PANEL_BORDER,
                alpha=230,
                radius=12,
                border_width=1,
            )
            typo.draw_text(surface, label, (x + 16, y + 14), size=12, color=THEME.TEXT_MUTED, bold=True)
            typo.draw_text(surface, val, (x + 16, y + 36), size=25, color=col, bold=True, mono=True)

        if not telemetry.is_trained:
            typo.draw_text(
                surface,
                "Note: Untrained Gen 0 genome active. Train in NEAT Training Lab for higher scores.",
                (640, 440),
                size=12,
                color=THEME.WARNING,
                mono=True,
                align="center",
            )

        for btn in self._go_buttons:
            btn.draw(surface, typo)
