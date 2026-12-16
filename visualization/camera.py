"""Interactive 2D camera with smooth easing, cursor-centered zoom, and panning."""

from __future__ import annotations

import pygame


class Camera2D:
    """World-to-screen camera supporting zoom, pan, fit-to-screen, and node centering."""

    def __init__(
        self,
        min_zoom: float = 0.25,
        max_zoom: float = 3.5,
    ) -> None:
        self.min_zoom = float(min_zoom)
        self.max_zoom = float(max_zoom)

        self.x: float = 0.0
        self.y: float = 0.0
        self.zoom: float = 1.0

        self.target_x: float = 0.0
        self.target_y: float = 0.0
        self.target_zoom: float = 1.0

        self.dragging: bool = False
        self._drag_last: tuple[int, int] = (0, 0)

    def update(self, dt: float, smooth: bool = True) -> None:
        """Advance smooth camera easing toward target coordinates and zoom."""
        if not smooth or dt <= 0.0:
            self.x = self.target_x
            self.y = self.target_y
            self.zoom = self.target_zoom
            return

        alpha = min(1.0, dt * 14.0)
        self.x += (self.target_x - self.x) * alpha
        self.y += (self.target_y - self.y) * alpha
        self.zoom += (self.target_zoom - self.zoom) * alpha

    def world_to_screen(
        self,
        world_pos: tuple[float, float],
        viewport_rect: pygame.Rect,
    ) -> tuple[float, float]:
        sx = viewport_rect.centerx + (world_pos[0] - self.x) * self.zoom
        sy = viewport_rect.centery + (world_pos[1] - self.y) * self.zoom
        return (sx, sy)

    def screen_to_world(
        self,
        screen_pos: tuple[float, float],
        viewport_rect: pygame.Rect,
    ) -> tuple[float, float]:
        wx = self.x + (screen_pos[0] - viewport_rect.centerx) / max(1e-6, self.zoom)
        wy = self.y + (screen_pos[1] - viewport_rect.centery) / max(1e-6, self.zoom)
        return (wx, wy)

    def zoom_at(
        self,
        screen_pos: tuple[int, int],
        viewport_rect: pygame.Rect,
        factor: float,
    ) -> None:
        """Zoom toward the cursor position in screen coordinates."""
        world_before = self.screen_to_world(screen_pos, viewport_rect)
        new_zoom = max(self.min_zoom, min(self.max_zoom, self.target_zoom * factor))
        if abs(new_zoom - self.target_zoom) < 1e-6:
            return
        self.target_zoom = new_zoom
        # Keep world_before anchored under screen_pos after zoom
        self.target_x = world_before[0] - (screen_pos[0] - viewport_rect.centerx) / new_zoom
        self.target_y = world_before[1] - (screen_pos[1] - viewport_rect.centery) / new_zoom

    def pan_by_screen_delta(self, dx: float, dy: float) -> None:
        """Pan camera immediately by screen-space drag delta."""
        inv_zoom = 1.0 / max(1e-6, self.zoom)
        self.x -= dx * inv_zoom
        self.y -= dy * inv_zoom
        self.target_x = self.x
        self.target_y = self.y

    def fit_to_bounds(
        self,
        bounds: pygame.Rect,
        viewport_rect: pygame.Rect,
        immediate: bool = False,
    ) -> None:
        """Center and zoom camera so the entire network bounding box fits comfortably."""
        if bounds.width <= 0 or bounds.height <= 0:
            return
        zx = (viewport_rect.width * 0.88) / bounds.width
        zy = (viewport_rect.height * 0.88) / bounds.height
        fit_zoom = max(self.min_zoom, min(self.max_zoom, min(zx, zy, 1.35)))
        self.target_x = float(bounds.centerx)
        self.target_y = float(bounds.centery)
        self.target_zoom = fit_zoom
        if immediate:
            self.x = self.target_x
            self.y = self.target_y
            self.zoom = self.target_zoom

    def center_on(self, world_pos: tuple[float, float]) -> None:
        """Smoothly center the camera on a specific world point (e.g., selected neuron)."""
        self.target_x = float(world_pos[0])
        self.target_y = float(world_pos[1])

    def start_drag(self, mouse_pos: tuple[int, int]) -> None:
        self.dragging = True
        self._drag_last = mouse_pos

    def update_drag(self, mouse_pos: tuple[int, int]) -> bool:
        if not self.dragging:
            return False
        dx = mouse_pos[0] - self._drag_last[0]
        dy = mouse_pos[1] - self._drag_last[1]
        self._drag_last = mouse_pos
        if dx != 0 or dy != 0:
            self.pan_by_screen_delta(dx, dy)
            return True
        return False

    def stop_drag(self) -> None:
        self.dragging = False
