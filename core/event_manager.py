"""Window viewport mapping and input event handling."""

from __future__ import annotations

from dataclasses import dataclass

import pygame

from controllers.human_controller import HumanController
from game.game_state import GameState


@dataclass
class ViewportTransform:
    """Maps coordinates between the resizable window and the fixed logical canvas."""

    logical_width: int = 1280
    logical_height: int = 720
    scale: float = 1.0
    offset_x: int = 0
    offset_y: int = 0
    dest_width: int = 1280
    dest_height: int = 720

    def update(self, window_width: int, window_height: int) -> None:
        win_w = max(1, int(window_width))
        win_h = max(1, int(window_height))
        scale_x = win_w / self.logical_width
        scale_y = win_h / self.logical_height
        self.scale = min(scale_x, scale_y)
        self.dest_width = max(1, int(round(self.logical_width * self.scale)))
        self.dest_height = max(1, int(round(self.logical_height * self.scale)))
        self.offset_x = (win_w - self.dest_width) // 2
        self.offset_y = (win_h - self.dest_height) // 2

    def window_to_logical(self, pos: tuple[int, int]) -> tuple[int, int]:
        """Convert window pixel coordinates to clamped logical canvas coordinates."""
        lx = int((pos[0] - self.offset_x) / max(1e-6, self.scale))
        ly = int((pos[1] - self.offset_y) / max(1e-6, self.scale))
        lx = max(0, min(self.logical_width - 1, lx))
        ly = max(0, min(self.logical_height - 1, ly))
        return (lx, ly)


@dataclass
class FrameCommands:
    """High-level non-simulation commands emitted from events within a frame."""

    quit_requested: bool = False
    resize_size: tuple[int, int] | None = None
    toggle_fullscreen: bool = False
    toggle_perf_hud: bool = False
    pause_or_back: bool = False
    restart: bool = False
    confirm: bool = False
    start_and_jump: bool = False
    switch_genome: bool = False
    focus_lost: bool = False
    focus_gained: bool = False


class EventManager:
    """Routes Pygame input events to HumanController and high-level app commands."""

    def __init__(self, viewport: ViewportTransform) -> None:
        self.viewport = viewport

    def process_events(
        self,
        events: list[pygame.event.Event],
        state: GameState,
        controller: HumanController,
        ui_handler: object | None = None,
    ) -> FrameCommands:
        """Process a frame's Pygame events without embedding physics logic."""
        cmds = FrameCommands()
        raw_mouse = pygame.mouse.get_pos()
        logical_mouse = self.viewport.window_to_logical(raw_mouse)

        for event in events:
            if event.type == pygame.QUIT:
                cmds.quit_requested = True
                continue

            if event.type == pygame.VIDEORESIZE:
                cmds.resize_size = (max(640, event.w), max(360, event.h))
                continue

            if event.type == getattr(pygame, "WINDOWFOCUSLOST", -1):
                cmds.focus_lost = True
                continue

            if event.type == getattr(pygame, "WINDOWFOCUSGAINED", -1):
                cmds.focus_gained = True
                continue

            if event.type == pygame.KEYDOWN:
                is_repeat = bool(getattr(event, "repeat", False))
                if event.key == pygame.K_F11 and not is_repeat:
                    cmds.toggle_fullscreen = True
                    continue
                if event.key == pygame.K_F3 and not is_repeat:
                    cmds.toggle_perf_hud = True
                    continue
                if event.key == pygame.K_ESCAPE and not is_repeat:
                    cmds.pause_or_back = True
                    continue
                if event.key == pygame.K_p and not is_repeat and state in (GameState.PLAYING, GameState.LIVE_AI_DEMO, GameState.PAUSED):
                    cmds.pause_or_back = True
                    continue
                if event.key == pygame.K_r and not is_repeat and state in (
                    GameState.PLAYING,
                    GameState.LIVE_AI_DEMO,
                    GameState.PAUSED,
                    GameState.GAME_OVER,
                ):
                    cmds.restart = True
                    continue
                if event.key == pygame.K_n and not is_repeat and state in (GameState.LIVE_AI_DEMO, GameState.GAME_OVER):
                    cmds.switch_genome = True
                    continue
                if event.key == pygame.K_RETURN and not is_repeat and state in (
                    GameState.MAIN_MENU,
                    GameState.READY,
                    GameState.GAME_OVER,
                ):
                    cmds.confirm = True
                    if state == GameState.READY:
                        cmds.start_and_jump = True
                        controller.trigger_jump()
                    continue

                if event.key in (pygame.K_SPACE, pygame.K_UP) and state in (
                    GameState.MAIN_MENU,
                    GameState.READY,
                    GameState.PLAYING,
                ):
                    # Ignore held-key OS repeat events so one press equals one jump
                    if not is_repeat:
                        if state == GameState.PLAYING:
                            controller.trigger_jump()
                        elif state == GameState.READY:
                            cmds.start_and_jump = True
                            controller.trigger_jump()
                        elif state == GameState.MAIN_MENU and event.key == pygame.K_SPACE:
                            cmds.confirm = True
                    continue

            # Forward UI events if an active screen handles them
            if ui_handler is not None and hasattr(ui_handler, "handle_event"):
                ev_pos = (
                    self.viewport.window_to_logical(event.pos)
                    if hasattr(event, "pos")
                    else logical_mouse
                )
                if ui_handler.handle_event(event, ev_pos):  # type: ignore[attr-defined]
                    continue

            # Left-click on gameplay area triggers jump in READY/PLAYING
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if state == GameState.PLAYING:
                    controller.trigger_jump()
                elif state == GameState.READY:
                    cmds.start_and_jump = True
                    controller.trigger_jump()

        return cmds
