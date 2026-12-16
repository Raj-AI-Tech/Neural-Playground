"""Output inspection panel showing output activation, jump threshold, and action decision."""

from __future__ import annotations

import pygame

from ui.typography import Typography
from visualization.network_snapshot import VisualizationSnapshot
from visualization.visualization_theme import VIZ_THEME


class OutputPanel:
    """Displays real output neuron activation, jump threshold, and AI decision."""

    def draw(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        typo: Typography,
        snapshot: VisualizationSnapshot | None,
    ) -> None:
        pygame.draw.rect(surface, VIZ_THEME.PANEL_BG, rect, border_radius=12)
        pygame.draw.rect(surface, VIZ_THEME.PANEL_BORDER, rect, 1, border_radius=12)

        typo.draw_text(
            surface,
            "OUTPUT & DECISION",
            (rect.left + 14, rect.top + 12),
            size=12,
            color=VIZ_THEME.VIOLET_BRIGHT,
            bold=True,
            mono=True,
        )

        if snapshot is None:
            typo.draw_text(surface, "No network loaded.", rect.center, size=13, color=VIZ_THEME.TEXT_MUTED, align="center")
            return

        is_live = snapshot.is_live and snapshot.outputs is not None
        out_val = float(snapshot.outputs[0]) if (is_live and snapshot.outputs) else None
        thresh = snapshot.jump_threshold
        is_jump = bool(is_live and out_val is not None and out_val >= thresh)

        val_str = f"{out_val:.4f}" if out_val is not None else "INACTIVE"
        typo.draw_text(
            surface,
            f"OUTPUT ACTIVATION: {val_str}",
            (rect.left + 14, rect.top + 36),
            size=14,
            color=VIZ_THEME.TEXT_PRIMARY,
            bold=True,
            mono=True,
        )
        typo.draw_text(
            surface,
            f"THRESHOLD: {thresh:.2f}",
            (rect.left + 14, rect.top + 58),
            size=12,
            color=VIZ_THEME.TEXT_SECONDARY,
            mono=True,
        )

        # Activation meter with threshold line
        bar = pygame.Rect(rect.left + 14, rect.top + 80, rect.width - 180, 14)
        pygame.draw.rect(surface, VIZ_THEME.CANVAS_BG, bar, border_radius=7)
        if out_val is not None:
            ratio = max(0.0, min(1.0, out_val))
            fw = max(4, int(bar.width * ratio))
            col = VIZ_THEME.POS_CYAN if is_jump else VIZ_THEME.VIOLET_ACCENT
            pygame.draw.rect(surface, col, pygame.Rect(bar.left, bar.top, fw, bar.height), border_radius=7)
        tx = int(bar.left + bar.width * max(0.0, min(1.0, thresh)))
        pygame.draw.line(surface, VIZ_THEME.TEXT_PRIMARY, (tx, bar.top - 3), (tx, bar.bottom + 3), 2)

        # Prominent Decision Badge
        badge = pygame.Rect(rect.right - 152, rect.top + 28, 136, 62)
        if not is_live:
            b_bg, b_border, b_col, b_txt = (34, 28, 18), VIZ_THEME.WARNING_AMBER, VIZ_THEME.WARNING_AMBER, "INACTIVE"
        elif is_jump:
            b_bg, b_border, b_col, b_txt = (12, 62, 82), VIZ_THEME.POS_CYAN, VIZ_THEME.POS_CYAN, "JUMP"
        else:
            b_bg, b_border, b_col, b_txt = (24, 30, 52), VIZ_THEME.PANEL_BORDER, VIZ_THEME.TEXT_SECONDARY, "NO JUMP"

        pygame.draw.rect(surface, b_bg, badge, border_radius=10)
        pygame.draw.rect(surface, b_border, badge, 2, border_radius=10)
        typo.draw_text(
            surface,
            "DECISION",
            (badge.centerx, badge.top + 16),
            size=10,
            color=VIZ_THEME.TEXT_MUTED,
            bold=True,
            align="center",
        )
        typo.draw_text(
            surface,
            b_txt,
            (badge.centerx, badge.top + 40),
            size=17,
            color=b_col,
            bold=True,
            mono=True,
            align="center",
        )
