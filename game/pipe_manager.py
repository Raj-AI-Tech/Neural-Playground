"""Procedural, deterministic pipe spawning, scrolling, and recycling manager."""

from __future__ import annotations

import random

from game.pipe import PipePair


class PipeManager:
    """Manages procedural pipe pairs with fair gap constraints and optional seeding."""

    def __init__(
        self,
        world_width: float = 1280.0,
        ground_y: float = 624.0,
        pipe_width: float = 76.0,
        pipe_speed: float = 250.0,
        pipe_gap: float = 165.0,
        pipe_spacing: float = 320.0,
        min_margin_top: float = 70.0,
        min_margin_bottom: float = 70.0,
        max_gap_delta: float = 210.0,
        spawn_offset_x: float = 160.0,
        seed: int | None = None,
    ) -> None:
        self.world_width = float(world_width)
        self.ground_y = float(ground_y)
        self.pipe_width = float(pipe_width)
        self.pipe_speed = float(pipe_speed)
        self.pipe_gap = float(pipe_gap)
        self.pipe_spacing = max(self.pipe_width + 40.0, float(pipe_spacing))
        self.min_margin_top = float(min_margin_top)
        self.min_margin_bottom = float(min_margin_bottom)
        self.max_gap_delta = float(max_gap_delta)
        self.spawn_offset_x = float(spawn_offset_x)

        self._seed = seed
        self._rng = random.Random(seed)
        self._next_pipe_id = 1
        self._last_gap_center: float | None = None
        self.pipes: list[PipePair] = []

    def reset(self, seed: int | None = None) -> None:
        """Clear active pipes and optionally re-seed the deterministic RNG."""
        if seed is not None:
            self._seed = seed
        self._rng = random.Random(self._seed)
        self._next_pipe_id = 1
        self._last_gap_center = None
        self.pipes.clear()

    def configure(
        self,
        pipe_speed: float | None = None,
        pipe_gap: float | None = None,
        pipe_spacing: float | None = None,
    ) -> None:
        """Update pipe generation parameters dynamically (e.g. from settings)."""
        if pipe_speed is not None:
            self.pipe_speed = max(10.0, float(pipe_speed))
        if pipe_gap is not None:
            self.pipe_gap = max(60.0, float(pipe_gap))
        if pipe_spacing is not None:
            self.pipe_spacing = max(self.pipe_width + 40.0, float(pipe_spacing))

    def valid_gap_range(self) -> tuple[float, float]:
        """Compute minimum and maximum valid vertical center coordinates for gaps."""
        half_gap = self.pipe_gap * 0.5
        min_center = self.min_margin_top + half_gap
        max_center = self.ground_y - self.min_margin_bottom - half_gap
        if max_center < min_center:
            mid = self.ground_y * 0.5
            return (mid, mid)
        return (min_center, max_center)

    def spawn_pipe(self, x: float | None = None) -> PipePair:
        """Spawn a new PipePair at the specified X coordinate or spawn horizon."""
        spawn_x = self.world_width + self.spawn_offset_x if x is None else float(x)
        min_center, max_center = self.valid_gap_range()

        if self._last_gap_center is not None:
            low = max(min_center, self._last_gap_center - self.max_gap_delta)
            high = min(max_center, self._last_gap_center + self.max_gap_delta)
            if low > high:
                low, high = min_center, max_center
        else:
            # First pipe spawns closer to the middle band for a fair opening
            center_band = (max_center - min_center) * 0.25
            low = min_center + center_band
            high = max_center - center_band
            if low > high:
                low, high = min_center, max_center

        gap_center = self._rng.uniform(low, high)
        self._last_gap_center = gap_center

        pair = PipePair(
            pipe_id=self._next_pipe_id,
            x=spawn_x,
            width=self.pipe_width,
            gap_center=gap_center,
            gap_size=self.pipe_gap,
        )
        self._next_pipe_id += 1
        self.pipes.append(pair)
        return pair

    def update(self, dt: float) -> None:
        """Move active pipes left, recycle off-screen pipes, and spawn new ones."""
        if dt <= 0.0:
            return

        dx = self.pipe_speed * dt
        for pipe in self.pipes:
            pipe.x -= dx

        # Remove pipes cleanly once well past the left screen edge
        recycle_x = -self.pipe_width - 20.0
        if self.pipes and self.pipes[0].x < recycle_x:
            self.pipes = [p for p in self.pipes if p.x >= recycle_x]

        # Ensure continuous stream of upcoming pipes
        spawn_horizon = self.world_width + self.spawn_offset_x
        if not self.pipes:
            self.spawn_pipe(x=spawn_horizon)
        else:
            while self.pipes[-1].x <= spawn_horizon - self.pipe_spacing:
                self.spawn_pipe(x=self.pipes[-1].x + self.pipe_spacing)

    def get_next_pipe(self, bird_x: float, bird_radius: float = 0.0) -> PipePair | None:
        """Return the closest upcoming pipe that the bird has not yet cleared."""
        clearance_x = bird_x - bird_radius
        for pipe in self.pipes:
            if pipe.right >= clearance_x:
                return pipe
        return None
