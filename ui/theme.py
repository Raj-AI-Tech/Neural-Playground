"""Visual design system for NEURAL PLAYGROUND (dark scientific UI + bright world)."""

from __future__ import annotations

from dataclasses import dataclass

Color = tuple[int, int, int]
ColorAlpha = tuple[int, int, int, int]


@dataclass(frozen=True)
class Theme:
    """Centralized color palette and layout metrics."""

    # Scientific UI Chrome
    BG_DEEP_NAVY: Color = (10, 14, 28)
    BG_CHARCOAL: Color = (17, 23, 42)
    PANEL_BG: Color = (22, 29, 52)
    PANEL_BG_ALT: Color = (28, 37, 66)
    PANEL_BORDER: Color = (52, 66, 108)
    PANEL_BORDER_BRIGHT: Color = (78, 98, 154)

    # Accents
    VIOLET_PRIMARY: Color = (124, 58, 237)
    VIOLET_HOVER: Color = (139, 92, 246)
    VIOLET_GLOW: Color = (167, 139, 250)
    CYAN_ACCENT: Color = (6, 182, 212)
    CYAN_BRIGHT: Color = (34, 211, 238)

    # Typography
    TEXT_PRIMARY: Color = (241, 245, 249)
    TEXT_SECONDARY: Color = (158, 174, 198)
    TEXT_MUTED: Color = (100, 116, 139)

    # Status
    SUCCESS: Color = (16, 185, 129)
    WARNING: Color = (245, 158, 11)
    DANGER: Color = (244, 63, 94)

    # Atmospheric Game World
    SKY_TOP: Color = (54, 136, 214)
    SKY_MID: Color = (118, 195, 242)
    SKY_HORIZON: Color = (214, 242, 252)
    SUN_CORE: Color = (255, 250, 224)

    HILL_FAR: Color = (128, 173, 206)
    HILL_MID: Color = (84, 153, 154)
    HILL_NEAR: Color = (59, 145, 113)

    GROUND_GRASS_TOP: Color = (110, 222, 152)
    GROUND_GRASS_MAIN: Color = (54, 176, 114)
    GROUND_GRASS_SHADOW: Color = (38, 136, 88)
    GROUND_EARTH_TOP: Color = (72, 56, 62)
    GROUND_EARTH_MAIN: Color = (52, 40, 46)
    GROUND_STRIPE: Color = (64, 50, 56)

    PIPE_DARK: Color = (20, 108, 92)
    PIPE_MID: Color = (34, 162, 132)
    PIPE_LIGHT: Color = (98, 218, 176)
    PIPE_HIGHLIGHT: Color = (182, 248, 220)
    PIPE_OUTLINE: Color = (14, 72, 62)


THEME = Theme()
