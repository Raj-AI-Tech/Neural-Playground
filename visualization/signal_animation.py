"""Bounded real-time signal propagation particles along evaluated NEAT connections."""

from __future__ import annotations

from dataclasses import dataclass

import pygame

from visualization.camera import Camera2D
from visualization.network_layout import NetworkLayout
from visualization.network_snapshot import VisualizationSnapshot
from visualization.visualization_settings import VisualizationSettings
from visualization.visualization_theme import VIZ_THEME


@dataclass
class _SignalParticle:
    in_node: int = 0
    out_node: int = 0
    progress: float = 0.0
    speed: float = 1.8
    positive: bool = True
    intensity: float = 0.5
    active: bool = False


class SignalAnimationManager:
    """Animates signal pulses along active connections purely from completed evaluations."""

    POOL_LIMIT = 160

    def __init__(self) -> None:
        self._pool = [_SignalParticle() for _ in range(self.POOL_LIMIT)]
        self._emit_timer: float = 0.0
        self._last_step: int | None = None

    def clear(self) -> None:
        for p in self._pool:
            p.active = False

    def active_count(self) -> int:
        return sum(1 for p in self._pool if p.active)

    def update(
        self,
        dt: float,
        snapshot: VisualizationSnapshot | None,
        settings: VisualizationSettings,
    ) -> None:
        """Advance particles and spawn pulses only when live evaluation occurs."""
        max_p = settings.max_particles()
        if (
            snapshot is None
            or not snapshot.is_live
            or settings.paused
            or max_p <= 0
            or not snapshot.enabled_connections
        ):
            if snapshot is None or not snapshot.is_live or max_p <= 0:
                self.clear()
            return

        # Advance existing particles
        for p in self._pool:
            if not p.active:
                continue
            p.progress += p.speed * dt
            if p.progress >= 1.0:
                p.active = False

        # Emit along active pathways when evaluation advances or at bounded cadence while live
        step_changed = snapshot.step is not None and snapshot.step != self._last_step
        self._emit_timer += dt
        if not step_changed and self._emit_timer < 0.14:
            return
        self._emit_timer = 0.0
        self._last_step = snapshot.step

        active_now = self.active_count()
        if active_now >= max_p:
            return

        # Emit in topological connection order weighted by actual |source_activation * weight|
        for conn in snapshot.enabled_connections:
            if active_now >= max_p:
                break
            src_val = snapshot.node_values.get(conn.in_node, 0.0)
            signal = src_val * conn.weight
            mag = abs(signal)
            if mag < 0.04:
                continue

            for p in self._pool:
                if not p.active:
                    p.in_node = conn.in_node
                    p.out_node = conn.out_node
                    p.progress = 0.0
                    p.intensity = min(1.0, mag)
                    p.speed = 1.45 + min(1.2, mag * 0.45)
                    p.positive = signal >= 0.0
                    p.active = True
                    active_now += 1
                    break

    def render(
        self,
        surface: pygame.Surface,
        viewport_rect: pygame.Rect,
        camera: Camera2D,
        curves: dict[tuple[int, int], tuple[tuple[float, float], ...]],
        layout: NetworkLayout,
        settings: VisualizationSettings,
    ) -> None:
        if settings.max_particles() <= 0:
            return

        for p in self._pool:
            if not p.active:
                continue
            pts = curves.get((p.in_node, p.out_node))
            if not pts or len(pts) < 2:
                continue

            # Sample world point along cached Bézier polyline
            idx_f = p.progress * (len(pts) - 1)
            i0 = min(len(pts) - 2, max(0, int(idx_f)))
            frac = idx_f - i0
            wx = pts[i0][0] + (pts[i0 + 1][0] - pts[i0][0]) * frac
            wy = pts[i0][1] + (pts[i0 + 1][1] - pts[i0][1]) * frac
            sx, sy = camera.world_to_screen((wx, wy), viewport_rect)

            if not viewport_rect.collidepoint(int(sx), int(sy)):
                continue

            radius = max(2, int(round((2.6 + p.intensity * 2.4) * max(0.6, min(1.5, camera.zoom)))))
            col = VIZ_THEME.POS_CYAN if p.positive else VIZ_THEME.NEG_PINK
            pygame.draw.circle(surface, col, (int(round(sx)), int(round(sy))), radius)
            pygame.draw.circle(surface, VIZ_THEME.TEXT_PRIMARY, (int(round(sx)), int(round(sy))), max(1, radius // 2))
