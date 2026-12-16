"""Network topology statistics and complexity overview panel."""

from __future__ import annotations

import pygame

from ui.typography import Typography
from visualization.network_inspector import NetworkInspector
from visualization.network_snapshot import VisualizationSnapshot
from visualization.visualization_theme import VIZ_THEME


class NetworkOverviewPanel:
    """Displays node counts, connection counts, depth, genome ID, and complexity."""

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
            "NETWORK TOPOLOGY & COMPLEXITY",
            (rect.left + 14, rect.top + 12),
            size=12,
            color=VIZ_THEME.POS_CYAN,
            bold=True,
            mono=True,
        )

        if snapshot is None:
            typo.draw_text(surface, "No genome selected.", rect.center, size=13, color=VIZ_THEME.TEXT_MUTED, align="center")
            return

        c = NetworkInspector.compute_complexity_stats(snapshot)
        gen_str = str(snapshot.generation) if snapshot.generation is not None else "—"
        items = [
            ("GENOME ID", f"#{snapshot.genome_id}"),
            ("GENERATION", gen_str),
            ("TOTAL NEURONS", str(c["total_neurons"])),
            ("IN / HID / OUT", f"{c['input_neurons']} / {c['hidden_neurons']} / {c['output_neurons']}"),
            ("ENABLED CONNS", str(c["enabled_connections"])),
            ("DISABLED CONNS", str(c["disabled_connections"])),
            ("DEPTH", str(c["network_depth"])),
            ("MEAN |W|", f"{c['mean_abs_weight']:.3f}"),
        ]

        x0 = rect.left + 16
        y0 = rect.top + 36
        col_w = (rect.width - 32) // 4
        for idx, (label, val) in enumerate(items):
            col = idx % 4
            row = idx // 4
            px = x0 + col * col_w
            py = y0 + row * 36
            typo.draw_text(surface, label, (px, py), size=10, color=VIZ_THEME.TEXT_MUTED, bold=True)
            typo.draw_text(surface, val, (px, py + 13), size=14, color=VIZ_THEME.TEXT_PRIMARY, bold=True, mono=True)
