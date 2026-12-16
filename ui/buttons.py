"""Reusable interactive UI widgets (buttons, toggles, sliders, segmented controls)."""

from __future__ import annotations

from typing import Callable, Generic, TypeVar

import pygame

from ui.theme import THEME, Color
from ui.typography import Typography

T = TypeVar("T")


def draw_glass_panel(
    surface: pygame.Surface,
    rect: pygame.Rect,
    bg_color: Color = THEME.PANEL_BG,
    border_color: Color = THEME.PANEL_BORDER,
    alpha: int = 235,
    radius: int = 16,
    border_width: int = 2,
) -> None:
    """Draw a rounded translucent scientific panel with subtle inner highlight."""
    panel = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
    pygame.draw.rect(
        panel,
        (*bg_color, alpha),
        pygame.Rect(0, 0, rect.width, rect.height),
        border_radius=radius,
    )
    pygame.draw.rect(
        panel,
        (*border_color, min(255, alpha + 15)),
        pygame.Rect(0, 0, rect.width, rect.height),
        width=border_width,
        border_radius=radius,
    )
    # Subtle top highlight line
    if rect.width > 40:
        pygame.draw.line(
            panel,
            (*THEME.CYAN_BRIGHT, 38),
            (radius, 2),
            (rect.width - radius, 2),
            1,
        )
    surface.blit(panel, rect.topleft)


class UIButton:
    """Rounded interactive button with hover/press animation and variant styling."""

    def __init__(
        self,
        rect: pygame.Rect,
        label: str,
        on_click: Callable[[], None] | None = None,
        variant: str = "primary",
        font_size: int = 20,
    ) -> None:
        self.rect = pygame.Rect(rect)
        self.label = label
        self.on_click = on_click
        self.variant = variant
        self.font_size = font_size
        self.hovered = False
        self.pressed = False
        self._hover_t = 0.0

    def update(self, mouse_pos: tuple[int, int], dt: float) -> None:
        self.hovered = self.rect.collidepoint(mouse_pos)
        target = 1.0 if self.hovered else 0.0
        self._hover_t += (target - self._hover_t) * min(1.0, dt * 14.0)

    def handle_event(self, event: pygame.event.Event, mouse_pos: tuple[int, int]) -> bool:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(mouse_pos):
                self.pressed = True
                return True
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            was_pressed = self.pressed
            self.pressed = False
            if was_pressed and self.rect.collidepoint(mouse_pos):
                if self.on_click:
                    self.on_click()
                return True
        return False

    def draw(self, surface: pygame.Surface, typo: Typography) -> None:
        if self.variant == "primary":
            base = THEME.VIOLET_PRIMARY
            hover = THEME.VIOLET_HOVER
            border = THEME.VIOLET_GLOW if self.hovered else THEME.VIOLET_HOVER
        elif self.variant == "cyan":
            base = (14, 116, 144)
            hover = THEME.CYAN_ACCENT
            border = THEME.CYAN_BRIGHT if self.hovered else THEME.CYAN_ACCENT
        elif self.variant == "danger":
            base = (159, 18, 57)
            hover = THEME.DANGER
            border = (251, 113, 133) if self.hovered else THEME.DANGER
        else:
            base = THEME.PANEL_BG_ALT
            hover = (40, 52, 92)
            border = THEME.CYAN_ACCENT if self.hovered else THEME.PANEL_BORDER_BRIGHT

        color = tuple(
            int(base[i] + (hover[i] - base[i]) * self._hover_t) for i in range(3)
        )
        draw_rect = self.rect.move(0, 1) if self.pressed else self.rect

        # Subtle drop shadow
        shadow_rect = draw_rect.move(0, 3)
        pygame.draw.rect(surface, (6, 9, 18), shadow_rect, border_radius=12)

        pygame.draw.rect(surface, color, draw_rect, border_radius=12)
        pygame.draw.rect(surface, border, draw_rect, width=2, border_radius=12)

        typo.draw_text(
            surface,
            self.label,
            draw_rect.center,
            size=self.font_size,
            color=THEME.TEXT_PRIMARY,
            bold=True,
            align="center",
        )


class UIToggle:
    """Pill toggle switch bound to a boolean state."""

    def __init__(
        self,
        rect: pygame.Rect,
        label: str,
        value: bool,
        on_change: Callable[[bool], None] | None = None,
    ) -> None:
        self.rect = pygame.Rect(rect)
        self.label = label
        self.value = bool(value)
        self.on_change = on_change
        self._anim_t = 1.0 if self.value else 0.0
        self.hovered = False

    def _switch_rect(self) -> pygame.Rect:
        return pygame.Rect(self.rect.right - 58, self.rect.centery - 14, 58, 28)

    def update(self, mouse_pos: tuple[int, int], dt: float) -> None:
        self.hovered = self.rect.collidepoint(mouse_pos)
        target = 1.0 if self.value else 0.0
        self._anim_t += (target - self._anim_t) * min(1.0, dt * 15.0)

    def handle_event(self, event: pygame.event.Event, mouse_pos: tuple[int, int]) -> bool:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(mouse_pos):
                self.value = not self.value
                if self.on_change:
                    self.on_change(self.value)
                return True
        return False

    def draw(self, surface: pygame.Surface, typo: Typography) -> None:
        typo.draw_text(
            surface,
            self.label,
            (self.rect.left, self.rect.centery),
            size=18,
            color=THEME.TEXT_PRIMARY if self.hovered else THEME.TEXT_SECONDARY,
            bold=False,
            align="midleft",
        )
        sw = self._switch_rect()
        off_col = (44, 54, 84)
        on_col = THEME.CYAN_ACCENT
        track_col = tuple(int(off_col[i] + (on_col[i] - off_col[i]) * self._anim_t) for i in range(3))
        pygame.draw.rect(surface, track_col, sw, border_radius=14)
        pygame.draw.rect(
            surface,
            THEME.CYAN_BRIGHT if self.value else THEME.PANEL_BORDER_BRIGHT,
            sw,
            width=1,
            border_radius=14,
        )
        knob_x = int(sw.left + 14 + (sw.width - 28) * self._anim_t)
        pygame.draw.circle(surface, THEME.TEXT_PRIMARY, (knob_x, sw.centery), 10)


class UISlider:
    """Horizontal continuous slider with live percentage/value readout."""

    def __init__(
        self,
        rect: pygame.Rect,
        label: str,
        min_val: float,
        max_val: float,
        value: float,
        on_change: Callable[[float], None] | None = None,
        formatter: Callable[[float], str] | None = None,
    ) -> None:
        self.rect = pygame.Rect(rect)
        self.label = label
        self.min_val = float(min_val)
        self.max_val = float(max_val)
        self.value = max(self.min_val, min(self.max_val, float(value)))
        self.on_change = on_change
        self.formatter = formatter or (lambda v: f"{int(round(v * 100))}%")
        self.dragging = False
        self.hovered = False

    def _track_rect(self) -> pygame.Rect:
        return pygame.Rect(self.rect.left, self.rect.bottom - 14, self.rect.width, 8)

    def _set_from_x(self, mx: int) -> None:
        track = self._track_rect()
        ratio = max(0.0, min(1.0, (mx - track.left) / max(1, track.width)))
        new_val = self.min_val + ratio * (self.max_val - self.min_val)
        if abs(new_val - self.value) > 1e-4:
            self.value = new_val
            if self.on_change:
                self.on_change(self.value)

    def update(self, mouse_pos: tuple[int, int], dt: float) -> None:
        self.hovered = self.rect.collidepoint(mouse_pos)
        if self.dragging:
            self._set_from_x(mouse_pos[0])

    def handle_event(self, event: pygame.event.Event, mouse_pos: tuple[int, int]) -> bool:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            hit = self._track_rect().inflate(12, 20)
            if hit.collidepoint(mouse_pos) or self.rect.collidepoint(mouse_pos):
                self.dragging = True
                self._set_from_x(mouse_pos[0])
                return True
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            if self.dragging:
                self.dragging = False
                return True
        return False

    def draw(self, surface: pygame.Surface, typo: Typography) -> None:
        typo.draw_text(
            surface,
            self.label,
            (self.rect.left, self.rect.top + 8),
            size=18,
            color=THEME.TEXT_PRIMARY if (self.hovered or self.dragging) else THEME.TEXT_SECONDARY,
            align="midleft",
        )
        typo.draw_text(
            surface,
            self.formatter(self.value),
            (self.rect.right, self.rect.top + 8),
            size=17,
            color=THEME.CYAN_BRIGHT,
            bold=True,
            mono=True,
            align="midright",
        )

        track = self._track_rect()
        ratio = (self.value - self.min_val) / max(1e-6, self.max_val - self.min_val)
        pygame.draw.rect(surface, (36, 46, 74), track, border_radius=4)

        fill_w = max(4, int(track.width * ratio))
        fill_rect = pygame.Rect(track.left, track.top, fill_w, track.height)
        pygame.draw.rect(surface, THEME.VIOLET_HOVER, fill_rect, border_radius=4)

        knob_x = int(track.left + track.width * ratio)
        pygame.draw.circle(surface, THEME.CYAN_BRIGHT, (knob_x, track.centery), 9)
        pygame.draw.circle(surface, THEME.TEXT_PRIMARY, (knob_x, track.centery), 5)


class UISegmentedControl(Generic[T]):
    """Multi-option pill selector (e.g. Difficulty or Game Speed)."""

    def __init__(
        self,
        rect: pygame.Rect,
        label: str,
        options: list[tuple[str, T]],
        selected_value: T,
        on_change: Callable[[T], None] | None = None,
    ) -> None:
        self.rect = pygame.Rect(rect)
        self.label = label
        self.options = options
        self.selected_value = selected_value
        self.on_change = on_change
        self.hovered_index: int = -1

    def _option_rects(self) -> list[pygame.Rect]:
        bar = pygame.Rect(self.rect.left, self.rect.top + 24, self.rect.width, 36)
        n = max(1, len(self.options))
        gap = 6
        item_w = (bar.width - gap * (n - 1)) // n
        return [
            pygame.Rect(bar.left + i * (item_w + gap), bar.top, item_w, bar.height)
            for i in range(n)
        ]

    def update(self, mouse_pos: tuple[int, int], dt: float) -> None:
        self.hovered_index = -1
        for idx, r in enumerate(self._option_rects()):
            if r.collidepoint(mouse_pos):
                self.hovered_index = idx
                break

    def handle_event(self, event: pygame.event.Event, mouse_pos: tuple[int, int]) -> bool:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for idx, r in enumerate(self._option_rects()):
                if r.collidepoint(mouse_pos):
                    _, val = self.options[idx]
                    if val != self.selected_value:
                        self.selected_value = val
                        if self.on_change:
                            self.on_change(val)
                    return True
        return False

    def draw(self, surface: pygame.Surface, typo: Typography) -> None:
        typo.draw_text(
            surface,
            self.label,
            (self.rect.left, self.rect.top + 8),
            size=18,
            color=THEME.TEXT_SECONDARY,
            align="midleft",
        )
        for idx, (r, (text, val)) in enumerate(zip(self._option_rects(), self.options)):
            is_selected = val == self.selected_value
            is_hovered = idx == self.hovered_index
            if is_selected:
                bg = THEME.VIOLET_PRIMARY
                border = THEME.CYAN_BRIGHT
                txt_col = THEME.TEXT_PRIMARY
            elif is_hovered:
                bg = (42, 54, 92)
                border = THEME.PANEL_BORDER_BRIGHT
                txt_col = THEME.TEXT_PRIMARY
            else:
                bg = (28, 36, 62)
                border = THEME.PANEL_BORDER
                txt_col = THEME.TEXT_SECONDARY

            pygame.draw.rect(surface, bg, r, border_radius=9)
            pygame.draw.rect(surface, border, r, width=1, border_radius=9)
            typo.draw_text(
                surface,
                text,
                r.center,
                size=16,
                color=txt_col,
                bold=is_selected,
                align="center",
            )
