"""Visual color, polarity, and neuron-role legend panel."""

from __future__ import annotations

import pygame

from ui.typography import Typography
from visualization.visualization_theme import VIZ_THEME


class LegendPanel:
    """Compact scientific legend explaining connection polarity, thickness, and node roles."""

    def draw(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        typo: Typography,
    ) -> None:
        typo.draw_text(
            surface,
            "VISUAL LEGEND",
            (rect.left + 12, rect.top + 6),
            size=11,
            color=VIZ_THEME.TEXT_SECONDARY,
            bold=True,
            mono=True,
        )

        entries = [
            (VIZ_THEME.POS_CYAN, "Positive Weight / Signal (+)"),
            (VIZ_THEME.NEG_PINK, "Negative Weight / Signal (-)"),
            (VIZ_THEME.NEUTRAL_SLATE, "Near-Zero Weight (~0)"),
            (VIZ_THEME.DISABLED_EDGE, "Disabled Connection (Faded)"),
            (VIZ_THEME.VIOLET_ACCENT, "Thickness = |Weight|"),
        ]
        y = rect.top + 28
        for col, text in entries:
            pygame.draw.line(surface, col, (rect.left + 14, y + 6), (rect.left + 32, y + 6), 3)
            typo.draw_text(surface, text, (rect.left + 40, y), size=11, color=VIZ_THEME.TEXT_SECONDARY)
            y += 20

        typo.draw_text(
            surface,
            "Drag: Pan • Wheel: Zoom • Click",
            (rect.left + 12, rect.bottom - 20),
            size=10,
            color=VIZ_THEME.TEXT_MUTED,
            mono=True,
        )
