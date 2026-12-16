"""Curve geometry caching and polarity-scaled NEAT connection renderer."""

from __future__ import annotations

import math

import pygame

from ai.network_adapter import ConnectionInfo
from visualization.camera import Camera2D
from visualization.network_layout import NetworkLayout
from visualization.network_snapshot import VisualizationSnapshot
from visualization.visualization_settings import VisualizationSettings
from visualization.visualization_theme import VIZ_THEME


def _eval_quad_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    t: float,
) -> tuple[float, float]:
    u = 1.0 - t
    x = u * u * p0[0] + 2.0 * u * t * p1[0] + t * t * p2[0]
    y = u * u * p0[1] + 2.0 * u * t * p1[1] + t * t * p2[1]
    return (x, y)


class ConnectionRenderer:
    """Computes cached Bézier paths and renders enabled/disabled NEAT connections."""

    def __init__(self) -> None:
        self._cached_sig: tuple | None = None
        self._cached_segments: int = 0
        self._world_curves: dict[tuple[int, int], tuple[tuple[float, float], ...]] = {}
        self._world_midpoints: dict[tuple[int, int], tuple[float, float]] = {}

    def get_cached_curves(
        self,
        snapshot: VisualizationSnapshot,
        layout: NetworkLayout,
        segments: int,
    ) -> tuple[dict[tuple[int, int], tuple[tuple[float, float], ...]], dict[tuple[int, int], tuple[float, float]]]:
        """Return cached world-space Bézier polylines and midpoints for all connections."""
        if self._cached_sig == layout.topology_signature and self._cached_segments == segments:
            return self._world_curves, self._world_midpoints

        curves: dict[tuple[int, int], tuple[tuple[float, float], ...]] = {}
        midpoints: dict[tuple[int, int], tuple[float, float]] = {}

        for conn in snapshot.connections:
            p0 = layout.positions.get(conn.in_node)
            p2 = layout.positions.get(conn.out_node)
            if p0 is None or p2 is None:
                continue

            dx = p2[0] - p0[0]
            dy = p2[1] - p0[1]
            dist = math.hypot(dx, dy)
            in_layer = snapshot.node_map[conn.in_node].layer if conn.in_node in snapshot.node_map else 0
            out_layer = snapshot.node_map[conn.out_node].layer if conn.out_node in snapshot.node_map else 1
            layer_span = abs(out_layer - in_layer)

            # Skip-layer connections get stronger arc so they remain distinguishable from direct edges
            nx = -dy / max(1.0, dist)
            ny = dx / max(1.0, dist)
            bend = (18.0 + 28.0 * max(0, layer_span - 1)) * (1.0 if ((conn.in_node + conn.out_node) % 2 == 0) else -1.0)
            if abs(dy) < 8.0 and layer_span <= 1:
                bend *= 0.25

            p1 = ((p0[0] + p2[0]) * 0.5 + nx * bend, (p0[1] + p2[1]) * 0.5 + ny * bend)
            pts = tuple(_eval_quad_bezier(p0, p1, p2, i / segments) for i in range(segments + 1))
            key = (conn.in_node, conn.out_node)
            curves[key] = pts
            midpoints[key] = _eval_quad_bezier(p0, p1, p2, 0.5)

        self._cached_sig = layout.topology_signature
        self._cached_segments = segments
        self._world_curves = curves
        self._world_midpoints = midpoints
        return curves, midpoints

    @staticmethod
    def connection_color(conn: ConnectionInfo) -> tuple[int, int, int]:
        if not conn.enabled:
            return VIZ_THEME.DISABLED_EDGE
        w = conn.weight
        if abs(w) < 0.08:
            return VIZ_THEME.NEUTRAL_SLATE
        if w > 0.0:
            return VIZ_THEME.POS_CYAN if w >= 0.8 else VIZ_THEME.POS_BLUE
        return VIZ_THEME.NEG_PINK if w <= -0.8 else VIZ_THEME.NEG_RED

    @staticmethod
    def connection_thickness(weight: float, zoom: float) -> int:
        base = 1.1 + min(abs(weight), 5.0) * 0.88
        return max(1, min(8, int(round(base * max(0.55, min(1.8, zoom))))))

    def render(
        self,
        surface: pygame.Surface,
        viewport_rect: pygame.Rect,
        camera: Camera2D,
        snapshot: VisualizationSnapshot,
        layout: NetworkLayout,
        settings: VisualizationSettings,
        hovered_conn: tuple[int, int] | None,
        selected_conn: tuple[int, int] | None,
        selected_node: int | None,
        font: pygame.font.Font | None = None,
    ) -> None:
        curves, midpoints = self.get_cached_curves(
            snapshot,
            layout,
            segments=settings.curve_segments(),
        )

        # Draw disabled edges first (only if enabled in settings), then active edges
        draw_list: list[ConnectionInfo] = []
        if settings.show_disabled_connections:
            draw_list.extend(snapshot.disabled_connections)
        draw_list.extend(snapshot.enabled_connections)

        for conn in draw_list:
            key = (conn.in_node, conn.out_node)
            world_pts = curves.get(key)
            if not world_pts:
                continue

            screen_pts = [camera.world_to_screen(pt, viewport_rect) for pt in world_pts]
            is_selected = selected_conn == key
            is_hovered = hovered_conn == key
            is_node_linked = selected_node is not None and (
                conn.in_node == selected_node or conn.out_node == selected_node
            )

            color = self.connection_color(conn)
            width = self.connection_thickness(conn.weight, camera.zoom) if conn.enabled else 1

            if is_selected:
                pygame.draw.lines(surface, VIZ_THEME.SELECTION_GOLD, False, screen_pts, width + 4)
            elif is_hovered or is_node_linked:
                highlight = VIZ_THEME.TEXT_PRIMARY if is_hovered else VIZ_THEME.VIOLET_BRIGHT
                pygame.draw.lines(surface, highlight, False, screen_pts, width + 2)

            pygame.draw.lines(surface, color, False, screen_pts, width)

            if settings.show_weight_labels and conn.enabled and font is not None and camera.zoom >= 0.55:
                mid = midpoints.get(key)
                if mid is not None:
                    smid = camera.world_to_screen(mid, viewport_rect)
                    if viewport_rect.collidepoint(int(smid[0]), int(smid[1])):
                        lbl = font.render(f"{conn.weight:+.2f}", True, color)
                        lrect = lbl.get_rect(center=(int(smid[0]), int(smid[1]) - 8))
                        pygame.draw.rect(surface, VIZ_THEME.CANVAS_BG, lrect.inflate(6, 2), border_radius=4)
                        surface.blit(lbl, lrect)
