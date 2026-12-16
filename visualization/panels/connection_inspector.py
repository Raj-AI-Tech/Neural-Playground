"""Connection inspection panel displaying weight polarity, status, and magnitude."""

from __future__ import annotations

import pygame

from ai.network_adapter import ConnectionInfo
from ui.typography import Typography
from visualization.visualization_theme import VIZ_THEME


class ConnectionInspectorPanel:
    """Displays detailed properties for the currently selected network connection."""

    def draw(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        typo: Typography,
        conn: ConnectionInfo,
    ) -> None:
        typo.draw_text(
            surface,
            "CONNECTION INSPECTOR",
            (rect.left + 12, rect.top + 12),
            size=12,
            color=VIZ_THEME.SELECTION_GOLD,
            bold=True,
            mono=True,
        )

        is_pos = conn.weight >= 0.0
        sign_str = "POSITIVE (Excitatory)" if is_pos else "NEGATIVE (Inhibitory)"
        sign_col = VIZ_THEME.POS_CYAN if is_pos else VIZ_THEME.NEG_PINK

        rows = [
            ("Source Node", str(conn.in_node)),
            ("Target Node", str(conn.out_node)),
            ("Weight", f"{conn.weight:+.5f}"),
            ("|Weight|", f"{abs(conn.weight):.5f}"),
            ("Status", "ENABLED" if conn.enabled else "DISABLED"),
            ("Polarity", sign_str),
        ]

        y = rect.top + 42
        for key, val in rows:
            typo.draw_text(surface, f"{key}:", (rect.left + 12, y), size=12, color=VIZ_THEME.TEXT_MUTED)
            col = sign_col if key in ("Weight", "Polarity") else VIZ_THEME.TEXT_PRIMARY
            typo.draw_text(
                surface,
                val,
                (rect.right - 12, y),
                size=12,
                color=col,
                bold=(key in ("Weight", "Polarity")),
                mono=True,
                align="topright",
            )
            y += 26

        # Interpretation box
        box = pygame.Rect(rect.left + 12, y + 10, rect.width - 24, 96)
        pygame.draw.rect(surface, VIZ_THEME.PANEL_CARD, box, border_radius=8)
        pygame.draw.rect(surface, sign_col, box, 1, border_radius=8)

        if is_pos:
            lines = (
                "Positive Weight Interpretation:",
                "Higher source activation increases",
                "the target neuron's input sum,",
                "promoting activation / JUMP.",
            )
        else:
            lines = (
                "Negative Weight Interpretation:",
                "Higher source activation decreases",
                "the target neuron's input sum,",
                "suppressing activation / JUMP.",
            )
        for idx, line in enumerate(lines):
            typo.draw_text(
                surface,
                line,
                (box.left + 10, box.top + 12 + idx * 19),
                size=11,
                color=VIZ_THEME.TEXT_PRIMARY if idx == 0 else VIZ_THEME.TEXT_SECONDARY,
                bold=(idx == 0),
            )
