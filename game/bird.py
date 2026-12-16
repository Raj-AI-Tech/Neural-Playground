"""Bird entity state independent of rendering."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class Bird:
    """Represents the simulated bird state, kinematics, and animation phase."""

    x: float
    y: float
    radius: float
    start_y: float
    vy: float = 0.0
    rotation: float = 0.0
    alive: bool = True
    wing_phase: float = 0.0
    flap_timer: float = 0.0

    def reset(self, start_y: float | None = None) -> None:
        """Reset bird position, velocity, orientation, and animation timers."""
        if start_y is not None:
            self.start_y = start_y
        self.y = self.start_y
        self.vy = 0.0
        self.rotation = 0.0
        self.alive = True
        self.wing_phase = 0.0
        self.flap_timer = 0.0

    def kill(self) -> None:
        """Mark the bird as dead, stopping subsequent simulation movement."""
        self.alive = False

    def update_wing(self, dt: float, idle: bool = False) -> None:
        """Advance procedural wing-flap cycle smoothly."""
        if dt <= 0.0:
            return
        if idle:
            self.wing_phase = (self.wing_phase + dt * 7.5) % (2.0 * math.pi)
            return

        if not self.alive:
            return

        if self.flap_timer > 0.0:
            self.flap_timer = max(0.0, self.flap_timer - dt)
            speed = 24.0
        elif self.vy < 140.0:
            speed = 13.0
        else:
            # Glide when diving fast
            speed = 4.0
        self.wing_phase = (self.wing_phase + dt * speed) % (2.0 * math.pi)
