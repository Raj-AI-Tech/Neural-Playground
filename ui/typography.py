"""Typography and font caching utilities for crisp UI rendering."""

from __future__ import annotations

import pygame

from ui.theme import THEME, Color


class Typography:
    """Manages cached UI and monospace fonts with graceful fallback."""

    SANS_CANDIDATES = ("Segoe UI", "Calibri", "Arial", "Liberation Sans")
    MONO_CANDIDATES = ("Consolas", "Cascadia Mono", "Courier New", "DejaVu Sans Mono")

    def __init__(self) -> None:
        self._fonts: dict[tuple[int, bool, bool], pygame.font.Font] = {}
        self._sans_name = self._pick_font(self.SANS_CANDIDATES)
        self._mono_name = self._pick_font(self.MONO_CANDIDATES)

    @staticmethod
    def _pick_font(candidates: tuple[str, ...]) -> str | None:
        if not pygame.font.get_init():
            pygame.font.init()
        available = set(pygame.font.get_fonts())
        for name in candidates:
            normalized = name.replace(" ", "").lower()
            if normalized in available:
                return name
        return None

    def get_font(self, size: int, bold: bool = False, mono: bool = False) -> pygame.font.Font:
        """Retrieve or create a cached Pygame Font instance."""
        if not pygame.font.get_init():
            pygame.font.init()
        key = (int(size), bool(bold), bool(mono))
        font = self._fonts.get(key)
        if font is None:
            font_name = self._mono_name if mono else self._sans_name
            if font_name:
                font = pygame.font.SysFont(font_name, size, bold=bold)
            else:
                font = pygame.font.Font(None, size)
                font.set_bold(bold)
            self._fonts[key] = font
        return font

    def draw_text(
        self,
        surface: pygame.Surface,
        text: str,
        pos: tuple[float, float],
        size: int = 20,
        color: Color = THEME.TEXT_PRIMARY,
        bold: bool = False,
        mono: bool = False,
        align: str = "topleft",
        shadow: bool = False,
    ) -> pygame.Rect:
        """Render text onto surface with alignment and optional drop shadow."""
        font = self.get_font(size=size, bold=bold, mono=mono)
        rendered = font.render(text, True, color)
        rect = rendered.get_rect()
        setattr(rect, align, (int(pos[0]), int(pos[1])))

        if shadow:
            shadow_surf = font.render(text, True, (8, 12, 22))
            shadow_rect = rect.move(0, 2)
            surface.blit(shadow_surf, shadow_rect)

        surface.blit(rendered, rect)
        return rect
