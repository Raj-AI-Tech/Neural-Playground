"""Main canvas renderer coordinating scientific grid, edges, signals, neurons, and tooltips."""

from __future__ import annotations

import pygame

from ui.typography import Typography
from visualization.camera import Camera2D
from visualization.connection_renderer import ConnectionRenderer
from visualization.network_inspector import NetworkInspector
from visualization.network_layout import NetworkLayout
from visualization.network_snapshot import VisualizationSnapshot
from visualization.neuron_renderer import NeuronRenderer
from visualization.selection_manager import SelectionState
from visualization.signal_animation import SignalAnimationManager
from visualization.visualization_settings import VisualizationSettings
from visualization.visualization_theme import VIZ_THEME


class NetworkCanvasRenderer:
    """Renders the interactive neural network canvas inside its viewport rectangle."""

    def __init__(self) -> None:
        self.connection_renderer = ConnectionRenderer()
        self.neuron_renderer = NeuronRenderer()
        self.signal_manager = SignalAnimationManager()
        self._grid_phase: float = 0.0

    def update(
        self,
        dt: float,
        snapshot: VisualizationSnapshot | None,
        settings: VisualizationSettings,
    ) -> None:
        if settings.animations_enabled and not settings.paused:
            self._grid_phase = (self._grid_phase + dt * 10.0) % 40.0
        if snapshot is not None:
            self.neuron_renderer.update_visual_smoothing(
                snapshot,
                dt=dt,
                animate=settings.animations_enabled and not settings.paused,
            )
        self.signal_manager.update(dt, snapshot, settings)

    def render(
        self,
        surface: pygame.Surface,
        viewport_rect: pygame.Rect,
        camera: Camera2D,
        snapshot: VisualizationSnapshot | None,
        layout: NetworkLayout | None,
        settings: VisualizationSettings,
        selection: SelectionState,
        typo: Typography,
        mouse_pos: tuple[int, int],
    ) -> None:
        prev_clip = surface.get_clip()
        surface.set_clip(viewport_rect)

        # Background + scientific grid
        pygame.draw.rect(surface, VIZ_THEME.CANVAS_BG, viewport_rect)
        self._draw_grid(surface, viewport_rect, camera)

        if snapshot is None or layout is None:
            typo.draw_text(
                surface,
                "NO NETWORK AVAILABLE FOR INSPECTION",
                viewport_rect.center,
                size=17,
                color=VIZ_THEME.TEXT_MUTED,
                bold=True,
                align="center",
            )
            surface.set_clip(prev_clip)
            return

        curves, _ = self.connection_renderer.get_cached_curves(
            snapshot,
            layout,
            segments=settings.curve_segments(),
        )
        label_font = typo.get_font(12, bold=True, mono=True)
        small_font = typo.get_font(10, bold=False, mono=True)

        self.connection_renderer.render(
            surface=surface,
            viewport_rect=viewport_rect,
            camera=camera,
            snapshot=snapshot,
            layout=layout,
            settings=settings,
            hovered_conn=selection.hovered_connection,
            selected_conn=selection.selected_connection,
            selected_node=selection.selected_node_id,
            font=small_font,
        )

        self.signal_manager.render(
            surface=surface,
            viewport_rect=viewport_rect,
            camera=camera,
            curves=curves,
            layout=layout,
            settings=settings,
        )

        self.neuron_renderer.render(
            surface=surface,
            viewport_rect=viewport_rect,
            camera=camera,
            snapshot=snapshot,
            layout=layout,
            settings=settings,
            hovered_node=selection.hovered_node_id,
            selected_node=selection.selected_node_id,
            label_font=label_font,
            small_font=small_font,
        )

        # Hover tooltip for connection or neuron
        if viewport_rect.collidepoint(mouse_pos):
            self._draw_hover_tooltip(surface, viewport_rect, snapshot, selection, typo, mouse_pos)

        # Inactive badge inside canvas when genome is not actively running
        if not snapshot.is_live:
            pill = pygame.Rect(viewport_rect.left + 14, viewport_rect.top + 12, 344, 26)
            pygame.draw.rect(surface, (42, 30, 16), pill, border_radius=8)
            pygame.draw.rect(surface, VIZ_THEME.WARNING_AMBER, pill, 1, border_radius=8)
            typo.draw_text(
                surface,
                "INACTIVE INSPECTION — TOPOLOGY & WEIGHTS ONLY",
                pill.center,
                size=11,
                color=VIZ_THEME.WARNING_AMBER,
                bold=True,
                mono=True,
                align="center",
            )

        surface.set_clip(prev_clip)
        pygame.draw.rect(surface, VIZ_THEME.PANEL_BORDER, viewport_rect, 1, border_radius=10)

    def _draw_grid(
        self,
        surface: pygame.Surface,
        viewport_rect: pygame.Rect,
        camera: Camera2D,
    ) -> None:
        step = max(20.0, 40.0 * camera.zoom)
        ox = (viewport_rect.centerx - camera.x * camera.zoom + self._grid_phase * 0.25) % step
        oy = (viewport_rect.centery - camera.y * camera.zoom) % step

        x = viewport_rect.left + ox
        idx = 0
        while x < viewport_rect.right:
            col = VIZ_THEME.GRID_MAJOR if idx % 4 == 0 else VIZ_THEME.GRID_MINOR
            pygame.draw.line(surface, col, (int(x), viewport_rect.top), (int(x), viewport_rect.bottom), 1)
            x += step
            idx += 1

        y = viewport_rect.top + oy
        idx = 0
        while y < viewport_rect.bottom:
            col = VIZ_THEME.GRID_MAJOR if idx % 4 == 0 else VIZ_THEME.GRID_MINOR
            pygame.draw.line(surface, col, (viewport_rect.left, int(y)), (viewport_rect.right, int(y)), 1)
            y += step
            idx += 1

    @staticmethod
    def _draw_hover_tooltip(
        surface: pygame.Surface,
        viewport_rect: pygame.Rect,
        snapshot: VisualizationSnapshot,
        selection: SelectionState,
        typo: Typography,
        mouse_pos: tuple[int, int],
    ) -> None:
        text = None
        if selection.hovered_connection is not None:
            conn = NetworkInspector.find_connection(snapshot, *selection.hovered_connection)
            if conn is not None:
                st = "ENABLED" if conn.enabled else "DISABLED"
                text = f"Conn {conn.in_node} -> {conn.out_node} | w={conn.weight:+.4f} | {st}"
        elif selection.hovered_node_id is not None:
            node = NetworkInspector.get_neuron(snapshot, selection.hovered_node_id)
            if node is not None:
                val_s = f"{node.value:+.3f}" if node.value is not None else "N/A"
                text = f"{node.role.upper()} #{node.node_id} | Act={val_s} | Bias={node.bias:+.2f}"

        if not text:
            return

        font = typo.get_font(12, mono=True)
        surf = font.render(text, True, VIZ_THEME.TEXT_PRIMARY)
        box = surf.get_rect()
        box.topleft = (
            min(viewport_rect.right - box.width - 16, mouse_pos[0] + 14),
            max(viewport_rect.top + 8, mouse_pos[1] - 26),
        )
        bg = box.inflate(14, 8)
        pygame.draw.rect(surface, VIZ_THEME.PANEL_BG, bg, border_radius=6)
        pygame.draw.rect(surface, VIZ_THEME.POS_CYAN, bg, 1, border_radius=6)
        surface.blit(surf, box)
