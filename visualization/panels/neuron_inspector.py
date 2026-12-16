"""Neuron inspection panel showing live/stored parameters and incoming/outgoing edges."""

from __future__ import annotations

import pygame

from ui.typography import Typography
from visualization.network_inspector import NetworkInspector
from visualization.network_snapshot import NeuronSnapshot, VisualizationSnapshot
from visualization.visualization_theme import VIZ_THEME


class NeuronInspectorPanel:
    """Displays detailed properties and connections for the currently selected neuron."""

    def draw(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        typo: Typography,
        snapshot: VisualizationSnapshot,
        node: NeuronSnapshot,
    ) -> None:
        typo.draw_text(
            surface,
            "NEURON INSPECTOR",
            (rect.left + 12, rect.top + 12),
            size=12,
            color=VIZ_THEME.SELECTION_GOLD,
            bold=True,
            mono=True,
        )

        act_str = f"{node.value:+.4f}" if (snapshot.is_live and node.value is not None) else "Unavailable (Inactive)"
        rows = [
            ("Node ID", str(node.node_id)),
            ("Role", node.role.upper()),
            ("Layer Depth", str(node.layer)),
            ("Activation", act_str),
            ("Bias", f"{node.bias:+.4f}"),
            ("Response", f"{node.response:+.3f}"),
            ("Act Func", node.activation_name),
            ("Agg Func", node.aggregation_name),
        ]

        y = rect.top + 38
        for key, val in rows:
            typo.draw_text(surface, f"{key}:", (rect.left + 12, y), size=12, color=VIZ_THEME.TEXT_MUTED)
            typo.draw_text(
                surface,
                val,
                (rect.right - 12, y),
                size=12,
                color=VIZ_THEME.POS_CYAN if key == "Activation" and snapshot.is_live else VIZ_THEME.TEXT_PRIMARY,
                bold=(key in ("Node ID", "Activation")),
                mono=True,
                align="topright",
            )
            y += 22

        pygame.draw.line(surface, VIZ_THEME.PANEL_BORDER, (rect.left + 12, y + 4), (rect.right - 12, y + 4), 1)
        y += 14

        incoming = NetworkInspector.get_incoming_connections(snapshot, node.node_id)
        typo.draw_text(
            surface,
            f"INCOMING ({len(incoming)})",
            (rect.left + 12, y),
            size=11,
            color=VIZ_THEME.POS_CYAN,
            bold=True,
            mono=True,
        )
        y += 18
        if incoming:
            for conn in incoming[:6]:
                col = VIZ_THEME.POS_CYAN if conn.weight >= 0 else VIZ_THEME.NEG_PINK
                typo.draw_text(
                    surface,
                    f"  {conn.in_node:>3d} -> {conn.out_node:<3d}  w={conn.weight:+.3f}",
                    (rect.left + 12, y),
                    size=11,
                    color=col,
                    mono=True,
                )
                y += 17
        else:
            typo.draw_text(surface, "  None", (rect.left + 12, y), size=11, color=VIZ_THEME.TEXT_MUTED, mono=True)
            y += 17

        y += 8
        outgoing = NetworkInspector.get_outgoing_connections(snapshot, node.node_id)
        typo.draw_text(
            surface,
            f"OUTGOING ({len(outgoing)})",
            (rect.left + 12, y),
            size=11,
            color=VIZ_THEME.VIOLET_BRIGHT,
            bold=True,
            mono=True,
        )
        y += 18
        if outgoing:
            for conn in outgoing[:6]:
                if y > rect.bottom - 20:
                    break
                col = VIZ_THEME.POS_CYAN if conn.weight >= 0 else VIZ_THEME.NEG_PINK
                typo.draw_text(
                    surface,
                    f"  {conn.in_node:>3d} -> {conn.out_node:<3d}  w={conn.weight:+.3f}",
                    (rect.left + 12, y),
                    size=11,
                    color=col,
                    mono=True,
                )
                y += 17
        else:
            typo.draw_text(surface, "  None", (rect.left + 12, y), size=11, color=VIZ_THEME.TEXT_MUTED, mono=True)
