"""Scientific visualization color palette and styling constants."""

from __future__ import annotations

from dataclasses import dataclass

Color = tuple[int, int, int]


@dataclass(frozen=True)
class VisualizationTheme:
    """Dark scientific workstation palette for the Neural Network Lab."""

    CANVAS_BG: Color = (7, 10, 20)
    GRID_MINOR: Color = (16, 22, 40)
    GRID_MAJOR: Color = (25, 34, 60)

    PANEL_BG: Color = (14, 19, 36)
    PANEL_CARD: Color = (20, 27, 49)
    PANEL_BORDER: Color = (46, 60, 98)
    PANEL_BORDER_ACTIVE: Color = (34, 211, 238)

    TEXT_PRIMARY: Color = (241, 245, 249)
    TEXT_SECONDARY: Color = (158, 174, 198)
    TEXT_MUTED: Color = (100, 116, 139)

    # Polarity & Accent Colors
    POS_CYAN: Color = (34, 211, 238)
    POS_BLUE: Color = (56, 189, 248)
    NEG_PINK: Color = (244, 63, 142)
    NEG_RED: Color = (251, 113, 133)
    NEUTRAL_SLATE: Color = (100, 116, 139)
    DISABLED_EDGE: Color = (52, 62, 88)

    VIOLET_ACCENT: Color = (139, 92, 246)
    VIOLET_BRIGHT: Color = (167, 139, 250)
    SUCCESS_GREEN: Color = (16, 185, 129)
    WARNING_AMBER: Color = (245, 158, 11)

    INPUT_BASE: Color = (20, 74, 102)
    HIDDEN_BASE: Color = (58, 34, 112)
    OUTPUT_BASE: Color = (24, 52, 92)
    SELECTION_GOLD: Color = (250, 204, 21)


VIZ_THEME = VisualizationTheme()
