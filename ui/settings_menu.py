"""Interactive settings screen with live persistence and difficulty presets."""

from __future__ import annotations

from typing import Callable

import pygame

from storage.settings_manager import SettingsManager
from ui.buttons import (
    UIButton,
    UISegmentedControl,
    UISlider,
    UIToggle,
    draw_glass_panel,
)
from ui.theme import THEME
from ui.typography import Typography


class SettingsMenuScreen:
    """Configures audio, display, simulation speed, and difficulty presets."""

    def __init__(
        self,
        settings: SettingsManager,
        on_apply: Callable[[], None],
        on_back: Callable[[], None],
    ) -> None:
        self.settings = settings
        self.on_apply = on_apply
        self.on_back = on_back

        self._controls: list[object] = []
        self._build_controls()

    def _build_controls(self) -> None:
        s = self.settings
        # Left column: Audio & Display
        self.master_slider = UISlider(
            pygame.Rect(210, 185, 380, 48),
            "Master Volume",
            0.0,
            1.0,
            float(s.get("audio", "master_volume", 0.8)),
            on_change=lambda v: self._update_setting("audio", "master_volume", v),
        )
        self.sfx_slider = UISlider(
            pygame.Rect(210, 255, 380, 48),
            "Sound Effects Volume",
            0.0,
            1.0,
            float(s.get("audio", "sfx_volume", 0.85)),
            on_change=lambda v: self._update_setting("audio", "sfx_volume", v),
        )
        self.music_toggle = UIToggle(
            pygame.Rect(210, 330, 380, 38),
            "Background Music",
            bool(s.get("audio", "music_enabled", True)),
            on_change=lambda v: self._update_setting("audio", "music_enabled", v),
        )
        self.fullscreen_toggle = UIToggle(
            pygame.Rect(210, 382, 380, 38),
            "Fullscreen Mode (F11)",
            bool(s.get("display", "fullscreen", False)),
            on_change=lambda v: self._update_setting("display", "fullscreen", v),
        )
        self.effects_toggle = UIToggle(
            pygame.Rect(210, 434, 380, 38),
            "Visual Effects & Particles",
            bool(s.get("display", "visual_effects", True)),
            on_change=lambda v: self._update_setting("display", "visual_effects", v),
        )
        self.perf_toggle = UIToggle(
            pygame.Rect(210, 486, 380, 38),
            "Performance Monitor (F3)",
            bool(s.get("display", "show_performance_hud", False)),
            on_change=lambda v: self._update_setting("display", "show_performance_hud", v),
        )

        # Right column: Simulation & Difficulty
        self.difficulty_seg = UISegmentedControl(
            pygame.Rect(680, 185, 390, 68),
            "Difficulty Preset",
            [("Easy", "easy"), ("Normal", "normal"), ("Hard", "hard")],
            str(s.get("gameplay", "difficulty", "normal")),
            on_change=lambda v: self._update_setting("gameplay", "difficulty", v),
        )
        self.speed_seg = UISegmentedControl(
            pygame.Rect(680, 278, 390, 68),
            "Simulation Speed",
            [("0.75x", 0.75), ("1.0x", 1.0), ("1.25x", 1.25), ("1.5x", 1.5), ("2.0x", 2.0)],
            self._nearest_speed(float(s.get("gameplay", "game_speed", 1.0))),
            on_change=lambda v: self._update_setting("gameplay", "game_speed", v),
        )
        self.ceiling_toggle = UIToggle(
            pygame.Rect(680, 372, 390, 38),
            "Ceiling Boundary Collision",
            bool(s.get("gameplay", "ceiling_collision", True)),
            on_change=lambda v: self._update_setting("gameplay", "ceiling_collision", v),
        )

        # Bottom action buttons
        self.reset_btn = UIButton(
            pygame.Rect(210, 560, 220, 46),
            "RESET DEFAULTS",
            on_click=self._reset_defaults,
            variant="secondary",
            font_size=16,
        )
        self.back_btn = UIButton(
            pygame.Rect(830, 560, 240, 46),
            "SAVE & RETURN",
            on_click=self._save_and_back,
            variant="primary",
            font_size=17,
        )

        self._controls = [
            self.master_slider,
            self.sfx_slider,
            self.music_toggle,
            self.fullscreen_toggle,
            self.effects_toggle,
            self.perf_toggle,
            self.difficulty_seg,
            self.speed_seg,
            self.ceiling_toggle,
            self.reset_btn,
            self.back_btn,
        ]

    @staticmethod
    def _nearest_speed(speed: float) -> float:
        choices = (0.75, 1.0, 1.25, 1.5, 2.0)
        return min(choices, key=lambda c: abs(c - speed))

    def sync_from_settings(self) -> None:
        """Refresh widget states from SettingsManager (e.g. after F11 or F3 shortcut)."""
        self._build_controls()

    def _update_setting(self, section: str, key: str, value: object) -> None:
        self.settings.set(section, key, value)
        self.settings.save()
        self.on_apply()

    def _reset_defaults(self) -> None:
        self.settings.reset_to_defaults()
        self._build_controls()
        self.on_apply()

    def _save_and_back(self) -> None:
        self.settings.save()
        self.on_apply()
        self.on_back()

    def update(self, mouse_pos: tuple[int, int], dt: float) -> None:
        for ctrl in self._controls:
            ctrl.update(mouse_pos, dt)  # type: ignore[attr-defined]

    def handle_event(self, event: pygame.event.Event, mouse_pos: tuple[int, int]) -> bool:
        for ctrl in self._controls:
            if ctrl.handle_event(event, mouse_pos):  # type: ignore[attr-defined]
                return True
        return False

    def draw(self, surface: pygame.Surface, typo: Typography) -> None:
        # Subtle dark dim over animated background
        dim = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        dim.fill((8, 12, 24, 145))
        surface.blit(dim, (0, 0))

        panel = pygame.Rect(160, 72, 960, 566)
        draw_glass_panel(surface, panel, alpha=244, radius=20)

        typo.draw_text(
            surface,
            "ENVIRONMENT SETTINGS",
            (210, 108),
            size=28,
            color=THEME.TEXT_PRIMARY,
            bold=True,
        )
        typo.draw_text(
            surface,
            "All changes apply immediately and persist to config/settings.json",
            (210, 142),
            size=15,
            color=THEME.TEXT_SECONDARY,
        )
        pygame.draw.line(surface, THEME.PANEL_BORDER, (210, 170), (1070, 170), 1)
        pygame.draw.line(surface, THEME.PANEL_BORDER, (635, 185), (635, 530), 1)

        for ctrl in self._controls:
            ctrl.draw(surface, typo)  # type: ignore[attr-defined]

        # Live preset preview card under right column controls
        preset = self.settings.get_difficulty_params()
        diff_name = str(self.settings.get("gameplay", "difficulty", "normal")).upper()
        preview_rect = pygame.Rect(680, 426, 390, 96)
        draw_glass_panel(
            surface,
            preview_rect,
            bg_color=THEME.BG_CHARCOAL,
            border_color=THEME.PANEL_BORDER_BRIGHT,
            alpha=220,
            radius=12,
            border_width=1,
        )
        typo.draw_text(
            surface,
            f"ACTIVE PRESET: {diff_name}",
            (700, 444),
            size=13,
            color=THEME.CYAN_BRIGHT,
            bold=True,
            mono=True,
        )
        typo.draw_text(
            surface,
            f"Pipe Speed: {preset['pipe_speed']:.0f} px/s    Gap: {preset['pipe_gap']:.0f} px",
            (700, 470),
            size=14,
            color=THEME.TEXT_SECONDARY,
            mono=True,
        )
        typo.draw_text(
            surface,
            f"Spacing:    {preset['pipe_spacing']:.0f} px",
            (700, 492),
            size=14,
            color=THEME.TEXT_SECONDARY,
            mono=True,
        )
