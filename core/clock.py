"""Fixed-timestep simulation clock and performance telemetry tracker."""

from __future__ import annotations

import pygame


class SimulationClock:
    """Decouples fixed-timestep physics updates from variable rendering FPS."""

    def __init__(
        self,
        fixed_dt: float = 1.0 / 60.0,
        target_fps: int = 60,
        game_speed: float = 1.0,
        max_frame_time: float = 0.1,
    ) -> None:
        self._pygame_clock = pygame.time.Clock()
        self.fixed_dt = max(1.0 / 240.0, float(fixed_dt))
        self.target_fps = max(30, int(target_fps))
        self.game_speed = max(0.5, min(2.5, float(game_speed)))
        self.max_frame_time = float(max_frame_time)

        self._accumulator: float = 0.0
        self._sim_step_counter: int = 0
        self._telemetry_timer: float = 0.0
        self.fps: float = float(target_fps)
        self.frame_time_ms: float = 1000.0 / max(1, target_fps)
        self.sim_rate_hz: float = 60.0

    def reset_accumulator(self) -> None:
        """Clear pending accumulated time (e.g., when pausing or resetting)."""
        self._accumulator = 0.0

    def prime_step(self) -> None:
        """Seed one fixed step so an immediate transition executes without a 1-frame delay."""
        self._accumulator = self.fixed_dt

    def tick(self) -> float:
        """Advance frame clock and return clamped real elapsed seconds."""
        ms = self._pygame_clock.tick(self.target_fps)
        raw_dt = ms / 1000.0
        clamped_dt = min(self.max_frame_time, max(0.0, raw_dt))

        # Smooth frame telemetry
        self.frame_time_ms += (ms - self.frame_time_ms) * 0.15
        current_fps = self._pygame_clock.get_fps()
        if current_fps > 0.0:
            self.fps = current_fps

        self._telemetry_timer += raw_dt
        if self._telemetry_timer >= 0.5:
            self.sim_rate_hz = self._sim_step_counter / self._telemetry_timer
            self._sim_step_counter = 0
            self._telemetry_timer = 0.0

        return clamped_dt

    def consume_steps(self, real_dt: float, active: bool = True, max_substeps: int = 8) -> int:
        """Accumulate scaled simulation time and return number of fixed steps to execute."""
        if not active:
            self._accumulator = 0.0
            return 0

        self._accumulator += real_dt * self.game_speed
        steps = 0
        # Cap substeps per frame to prevent spiral-of-death under heavy stalls
        cap = max(1, int(max_substeps))
        while self._accumulator >= self.fixed_dt and steps < cap:
            self._accumulator -= self.fixed_dt
            steps += 1
        self._sim_step_counter += steps
        return steps
