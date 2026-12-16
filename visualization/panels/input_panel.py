"""Input panel displaying the five normalized Flappy Bird environment inputs."""

from __future__ import annotations

import pygame

from ui.typography import Typography
from visualization.network_snapshot import VisualizationSnapshot
from visualization.visualization_theme import VIZ_THEME


INPUT_META: tuple[tuple[str, str, float, float], ...] = (
    ("Bird Y Pos", "[0.0, 1.0]", 0.0, 1.0),
    ("Bird Velocity", "[-1.0, 1.0]", -1.0, 1.0),
    ("Pipe Dist X", "[-1.0, 1.0]", -1.0, 1.0),
    ("Top Gap dY", "[-1.0, 1.0]", -1.0, 1.0),
    ("Bottom Gap dY", "[-1.0, 1.0]", -1.0, 1.0),
)


class InputPanel:
    """Renders the 5 real observation inputs with range bars and neuron link indicators."""

    def draw(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        typo: Typography,
        snapshot: VisualizationSnapshot | None,
    ) -> None:
        typo.draw_text(
            surface,
            "GAME INPUTS (5)",
            (rect.left + 12, rect.top + 12),
            size=12,
            color=VIZ_THEME.POS_CYAN,
            bold=True,
            mono=True,
        )

        vals = snapshot.inputs if (snapshot is not None and snapshot.is_live) else None
        y = rect.top + 38
        row_h = 56

        for idx, (label, rng_str, low, high) in enumerate(INPUT_META):
            box = pygame.Rect(rect.left + 10, y, rect.width - 20, 48)
            pygame.draw.rect(surface, VIZ_THEME.PANEL_CARD, box, border_radius=8)
            pygame.draw.rect(surface, VIZ_THEME.PANEL_BORDER, box, 1, border_radius=8)

            val = vals[idx] if (vals is not None and idx < len(vals)) else None
            val_text = f"{val:+.3f}" if val is not None else "INACTIVE"
            val_col = (
                VIZ_THEME.POS_CYAN
                if (val is not None and val >= 0.0)
                else (VIZ_THEME.NEG_PINK if val is not None else VIZ_THEME.TEXT_MUTED)
            )

            typo.draw_text(
                surface,
                f"I{idx}: {label}",
                (box.left + 8, box.top + 8),
                size=12,
                color=VIZ_THEME.TEXT_PRIMARY,
                bold=True,
            )
            typo.draw_text(
                surface,
                val_text,
                (box.right - 8, box.top + 8),
                size=12,
                color=val_col,
                bold=True,
                mono=True,
                align="topright",
            )

            # Bar indicator + range caption
            bar = pygame.Rect(box.left + 8, box.top + 30, box.width - 78, 8)
            pygame.draw.rect(surface, VIZ_THEME.CANVAS_BG, bar, border_radius=4)
            if val is not None:
                norm = max(0.0, min(1.0, (val - low) / max(1e-6, high - low)))
                if low < 0.0:
                    mid_x = bar.left + bar.width // 2
                    target_x = int(bar.left + bar.width * norm)
                    rx = min(mid_x, target_x)
                    rw = max(2, abs(target_x - mid_x))
                    pygame.draw.rect(surface, val_col, pygame.Rect(rx, bar.top, rw, bar.height), border_radius=3)
                    pygame.draw.line(surface, VIZ_THEME.TEXT_MUTED, (mid_x, bar.top - 1), (mid_x, bar.bottom + 1), 1)
                else:
                    fw = max(2, int(bar.width * norm))
                    pygame.draw.rect(surface, val_col, pygame.Rect(bar.left, bar.top, fw, bar.height), border_radius=3)

            typo.draw_text(
                surface,
                rng_str,
                (box.right - 8, box.top + 28),
                size=10,
                color=VIZ_THEME.TEXT_MUTED,
                mono=True,
                align="topright",
            )

            # Visual output wire stub connecting left panel toward canvas input neurons
            wire_y = box.centery
            pygame.draw.line(surface, VIZ_THEME.PANEL_BORDER_ACTIVE if val is not None else VIZ_THEME.PANEL_BORDER, (box.right, wire_y), (rect.right + 4, wire_y), 2)
            pygame.draw.circle(surface, val_col, (box.right + 2, wire_y), 3)

            y += row_h
