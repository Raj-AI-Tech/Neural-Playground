"""Hit-testing and selection state for interactive neurons and connections."""

from __future__ import annotations

import math
from dataclasses import dataclass

import pygame

from visualization.camera import Camera2D
from visualization.network_layout import NetworkLayout
from visualization.network_snapshot import VisualizationSnapshot
from visualization.neuron_renderer import NeuronRenderer


def _point_to_segment_dist(
    px: float,
    py: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> float:
    dx = x2 - x1
    dy = y2 - y1
    len_sq = dx * dx + dy * dy
    if len_sq <= 1e-6:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / len_sq))
    proj_x = x1 + t * dx
    proj_y = y1 + t * dy
    return math.hypot(px - proj_x, py - proj_y)


@dataclass
class SelectionState:
    """Tracks hovered and clicked neuron/connection items."""

    hovered_node_id: int | None = None
    hovered_connection: tuple[int, int] | None = None
    selected_node_id: int | None = None
    selected_connection: tuple[int, int] | None = None


class SelectionManager:
    """Performs screen-space hit-testing on neurons and curved connections."""

    def __init__(self) -> None:
        self.state = SelectionState()

    def clear(self) -> None:
        self.state = SelectionState()

    def validate_against_snapshot(self, snapshot: VisualizationSnapshot | None) -> None:
        """Clear stale selection IDs if the inspected genome topology changes."""
        if snapshot is None:
            self.clear()
            return
        if self.state.selected_node_id is not None and self.state.selected_node_id not in snapshot.node_map:
            self.state.selected_node_id = None
        if self.state.selected_connection is not None:
            valid = any(
                (c.in_node, c.out_node) == self.state.selected_connection
                for c in snapshot.connections
            )
            if not valid:
                self.state.selected_connection = None

    def update_hover(
        self,
        mouse_pos: tuple[int, int],
        viewport_rect: pygame.Rect,
        camera: Camera2D,
        snapshot: VisualizationSnapshot | None,
        layout: NetworkLayout | None,
        curves: dict[tuple[int, int], tuple[tuple[float, float], ...]],
        include_disabled: bool,
    ) -> None:
        self.state.hovered_node_id = None
        self.state.hovered_connection = None
        if snapshot is None or layout is None or not viewport_rect.collidepoint(mouse_pos):
            return

        hit_node = self.hit_test_node(mouse_pos, viewport_rect, camera, snapshot, layout)
        if hit_node is not None:
            self.state.hovered_node_id = hit_node
            return

        hit_conn = self.hit_test_connection(
            mouse_pos, viewport_rect, camera, snapshot, curves, include_disabled
        )
        self.state.hovered_connection = hit_conn

    def handle_click(
        self,
        mouse_pos: tuple[int, int],
        viewport_rect: pygame.Rect,
        camera: Camera2D,
        snapshot: VisualizationSnapshot | None,
        layout: NetworkLayout | None,
        curves: dict[tuple[int, int], tuple[tuple[float, float], ...]],
        include_disabled: bool,
    ) -> bool:
        if snapshot is None or layout is None or not viewport_rect.collidepoint(mouse_pos):
            return False

        hit_node = self.hit_test_node(mouse_pos, viewport_rect, camera, snapshot, layout)
        if hit_node is not None:
            self.state.selected_node_id = hit_node
            self.state.selected_connection = None
            return True

        hit_conn = self.hit_test_connection(
            mouse_pos, viewport_rect, camera, snapshot, curves, include_disabled
        )
        if hit_conn is not None:
            self.state.selected_connection = hit_conn
            self.state.selected_node_id = None
            return True

        return False

    @staticmethod
    def hit_test_node(
        mouse_pos: tuple[int, int],
        viewport_rect: pygame.Rect,
        camera: Camera2D,
        snapshot: VisualizationSnapshot,
        layout: NetworkLayout,
    ) -> int | None:
        mx, my = mouse_pos
        for node in snapshot.nodes:
            wpos = layout.positions.get(node.node_id)
            if wpos is None:
                continue
            sx, sy = camera.world_to_screen(wpos, viewport_rect)
            r = NeuronRenderer.neuron_world_radius(node.role) * camera.zoom + 6.0
            if math.hypot(mx - sx, my - sy) <= r:
                return node.node_id
        return None

    @staticmethod
    def hit_test_connection(
        mouse_pos: tuple[int, int],
        viewport_rect: pygame.Rect,
        camera: Camera2D,
        snapshot: VisualizationSnapshot,
        curves: dict[tuple[int, int], tuple[tuple[float, float], ...]],
        include_disabled: bool,
    ) -> tuple[int, int] | None:
        mx, my = mouse_pos
        best_key: tuple[int, int] | None = None
        best_dist = 8.0
        pool = snapshot.connections if include_disabled else snapshot.enabled_connections

        for conn in pool:
            key = (conn.in_node, conn.out_node)
            pts = curves.get(key)
            if not pts or len(pts) < 2:
                continue
            prev = camera.world_to_screen(pts[0], viewport_rect)
            for wpt in pts[1:]:
                curr = camera.world_to_screen(wpt, viewport_rect)
                d = _point_to_segment_dist(mx, my, prev[0], prev[1], curr[0], curr[1])
                if d < best_dist:
                    best_dist = d
                    best_key = key
                prev = curr

        return best_key
