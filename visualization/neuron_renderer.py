"""Neuron renderer with role styling, activation-scaled glow, and selection highlights."""

from __future__ import annotations

import math

import pygame

from visualization.camera import Camera2D
from visualization.network_layout import NetworkLayout
from visualization.network_snapshot import NeuronSnapshot, VisualizationSnapshot
from visualization.visualization_settings import VisualizationSettings
from visualization.visualization_theme import VIZ_THEME


class NeuronRenderer:
    """Renders input, hidden, and output neurons with activation intensity and glow."""

    def __init__(self) -> None:
        self._display_values: dict[int, float] = {}
        self._glow_cache: dict[tuple[tuple[int, int, int], int], pygame.Surface] = {}

    @staticmethod
    def neuron_world_radius(role: str) -> float:
        if role == "output":
            return 23.0
        if role == "input":
            return 18.0
        return 17.0

    def update_visual_smoothing(
        self,
        snapshot: VisualizationSnapshot,
        dt: float,
        animate: bool,
    ) -> None:
        """Smooth visual display brightness only (never alters actual neural calculations)."""
        if not snapshot.is_live:
            self._display_values.clear()
            return

        alpha = 1.0 if (not animate or dt <= 0.0) else min(1.0, dt * 16.0)
        for node in snapshot.nodes:
            target = float(node.value) if node.value is not None else 0.0
            prev = self._display_values.get(node.node_id, target)
            self._display_values[node.node_id] = prev + (target - prev) * alpha

    def _get_glow_sprite(self, color: tuple[int, int, int], radius: int, layers: int) -> pygame.Surface:
        r_bucket = max(16, int(round(radius / 4.0) * 4))
        key = (color, r_bucket + layers * 1000)
        cached = self._glow_cache.get(key)
        if cached is not None:
            return cached

        size = r_bucket * 2 + 4
        surf = pygame.Surface((size, size), pygame.SRCALPHA)
        center = (size // 2, size // 2)
        for i in range(layers):
            frac = 1.0 - (i / max(1, layers))
            rad = max(4, int(r_bucket * (0.48 + 0.52 * frac)))
            alpha = int(28 + 38 * (1.0 - frac))
            pygame.draw.circle(surf, (*color, alpha), center, rad)
        self._glow_cache[key] = surf
        return surf

    @staticmethod
    def _activation_fill(node: NeuronSnapshot, display_val: float | None) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        if node.role == "input":
            base_bg = VIZ_THEME.INPUT_BASE
            base_ring = VIZ_THEME.POS_CYAN
        elif node.role == "output":
            base_bg = VIZ_THEME.OUTPUT_BASE
            base_ring = VIZ_THEME.VIOLET_BRIGHT
        else:
            base_bg = VIZ_THEME.HIDDEN_BASE
            base_ring = VIZ_THEME.VIOLET_ACCENT

        if display_val is None:
            return base_bg, VIZ_THEME.PANEL_BORDER

        mag = max(0.0, min(1.0, abs(display_val)))
        if display_val >= 0.0:
            accent = VIZ_THEME.POS_CYAN
        else:
            accent = VIZ_THEME.NEG_PINK

        fill = tuple(int(base_bg[i] + (accent[i] - base_bg[i]) * (mag * 0.65)) for i in range(3))
        ring = tuple(int(base_ring[i] + (accent[i] - base_ring[i]) * mag) for i in range(3))
        return fill, ring  # type: ignore[return-value]

    def render(
        self,
        surface: pygame.Surface,
        viewport_rect: pygame.Rect,
        camera: Camera2D,
        snapshot: VisualizationSnapshot,
        layout: NetworkLayout,
        settings: VisualizationSettings,
        hovered_node: int | None,
        selected_node: int | None,
        label_font: pygame.font.Font | None = None,
        small_font: pygame.font.Font | None = None,
    ) -> None:
        glow_layers = settings.glow_layers()

        for node in snapshot.nodes:
            wpos = layout.positions.get(node.node_id)
            if wpos is None:
                continue
            sx, sy = camera.world_to_screen(wpos, viewport_rect)
            radius = max(7, int(round(self.neuron_world_radius(node.role) * camera.zoom)))
            if (
                sx + radius * 2 < viewport_rect.left
                or sx - radius * 2 > viewport_rect.right
                or sy + radius * 2 < viewport_rect.top
                or sy - radius * 2 > viewport_rect.bottom
            ):
                continue

            disp_val = self._display_values.get(node.node_id) if snapshot.is_live else None
            fill_col, ring_col = self._activation_fill(node, disp_val)
            center = (int(round(sx)), int(round(sy)))

            # Soft radial glow for active neurons
            if glow_layers > 0 and disp_val is not None and abs(disp_val) > 0.12:
                glow_col = VIZ_THEME.POS_CYAN if disp_val >= 0.0 else VIZ_THEME.NEG_PINK
                glow_surf = self._get_glow_sprite(glow_col, int(radius * 2.1), glow_layers)
                surface.blit(
                    glow_surf,
                    (center[0] - glow_surf.get_width() // 2, center[1] - glow_surf.get_height() // 2),
                )

            # Selection / Hover halos
            if selected_node == node.node_id:
                pygame.draw.circle(surface, VIZ_THEME.SELECTION_GOLD, center, radius + 6, 3)
            elif hovered_node == node.node_id:
                pygame.draw.circle(surface, VIZ_THEME.TEXT_PRIMARY, center, radius + 4, 2)

            # Distinct shape treatment per category
            if node.role == "input":
                rect = pygame.Rect(center[0] - radius, center[1] - radius, radius * 2, radius * 2)
                pygame.draw.rect(surface, fill_col, rect, border_radius=max(4, radius // 2))
                pygame.draw.rect(surface, ring_col, rect, 2, border_radius=max(4, radius // 2))
            elif node.role == "output":
                pts = [
                    (
                        int(center[0] + math.cos(a) * radius),
                        int(center[1] + math.sin(a) * radius),
                    )
                    for a in (i * (math.pi / 4.0) + math.pi / 8.0 for i in range(8))
                ]
                pygame.draw.polygon(surface, fill_col, pts)
                pygame.draw.polygon(surface, ring_col, pts, 3)
            else:
                pygame.draw.circle(surface, fill_col, center, radius)
                pygame.draw.circle(surface, ring_col, center, radius, 2)

            # Node ID & optional activation label
            if settings.show_node_labels and label_font is not None and camera.zoom >= 0.55:
                tag = f"I{-node.node_id - 1}" if node.role == "input" else ("OUT" if node.role == "output" else f"H{node.node_id}")
                txt = label_font.render(tag, True, VIZ_THEME.TEXT_PRIMARY)
                surface.blit(txt, txt.get_rect(center=(center[0], center[1] - (4 if disp_val is not None else 0))))
                if disp_val is not None and small_font is not None and camera.zoom >= 0.72:
                    vtxt = small_font.render(f"{disp_val:+.2f}", True, VIZ_THEME.TEXT_SECONDARY)
                    surface.blit(vtxt, vtxt.get_rect(center=(center[0], center[1] + 9)))
