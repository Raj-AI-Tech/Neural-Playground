"""Fixed-timestep bird physics engine."""

from __future__ import annotations

import math

from game.bird import Bird


class PhysicsEngine:
    """Simulates deterministic, frame-rate-independent bird kinematics."""

    def __init__(
        self,
        gravity: float = 1100.0,
        jump_impulse: float = -380.0,
        max_fall_speed: float = 650.0,
        max_rise_speed: float = -500.0,
    ) -> None:
        self.gravity = float(gravity)
        self.jump_impulse = float(jump_impulse)
        self.max_fall_speed = float(max_fall_speed)
        self.max_rise_speed = float(max_rise_speed)

    def apply_jump(self, bird: Bird) -> bool:
        """Apply upward jump impulse if the bird is alive. Returns True if applied."""
        if not bird.alive:
            return False
        bird.vy = max(self.max_rise_speed, self.jump_impulse)
        bird.flap_timer = 0.22
        return True

    def step(self, bird: Bird, dt: float) -> None:
        """Advance bird position, velocity, and pitch rotation by dt seconds."""
        if not bird.alive or dt <= 0.0 or not math.isfinite(dt):
            return

        # Semi-implicit Euler integration for stable fixed-timestep trajectories
        next_vy = bird.vy + self.gravity * dt
        if next_vy > self.max_fall_speed:
            next_vy = self.max_fall_speed
        elif next_vy < self.max_rise_speed:
            next_vy = self.max_rise_speed

        next_y = bird.y + next_vy * dt
        if not (math.isfinite(next_vy) and math.isfinite(next_y)):
            return

        bird.vy = next_vy
        bird.y = next_y
        self._update_rotation(bird, dt)
        bird.update_wing(dt, idle=False)

    def _update_rotation(self, bird: Bird, dt: float) -> None:
        """Rotate bird smoothly based on vertical velocity."""
        if bird.vy < 0.0:
            # Snap smoothly upward on jump
            target_angle = -26.0
            blend_rate = 18.0
        elif bird.vy < 140.0:
            # Near apex: level out gently
            t = bird.vy / 140.0
            target_angle = -26.0 + t * 28.0
            blend_rate = 8.0
        else:
            # Diving downward: pitch nose down up to +75 degrees
            ratio = min(1.0, (bird.vy - 140.0) / max(1.0, self.max_fall_speed - 140.0))
            target_angle = 2.0 + ratio * 73.0
            blend_rate = 9.0

        alpha = min(1.0, dt * blend_rate)
        bird.rotation += (target_angle - bird.rotation) * alpha
