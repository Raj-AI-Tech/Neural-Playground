"""Deterministic observation extraction from simulation state without rendering."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from observation.observation_schema import OBSERVATION_DIM

if TYPE_CHECKING:
    from game.bird import Bird
    from game.pipe import PipePair


def _safe_clamp(value: float, low: float, high: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return max(low, min(high, value))


class ObservationManager:
    """Extracts and normalizes the 5-element state vector for AI / NEAT agents."""

    def __init__(
        self,
        world_width: float = 1280.0,
        ground_y: float = 624.0,
        max_velocity: float = 650.0,
        default_gap_size: float = 165.0,
    ) -> None:
        self.world_width = max(1.0, float(world_width))
        self.ground_y = max(1.0, float(ground_y))
        self.max_velocity = max(1.0, float(max_velocity))
        self.default_gap_size = max(1.0, float(default_gap_size))

    @property
    def dimension(self) -> int:
        return OBSERVATION_DIM

    def extract(self, bird: Bird, next_pipe: PipePair | None) -> list[float]:
        """Compute the normalized 5-feature observation vector for the current state."""
        bird_y_norm = _safe_clamp(bird.y / self.ground_y, 0.0, 1.0)
        bird_vy_norm = _safe_clamp(bird.vy / self.max_velocity, -1.0, 1.0)

        if next_pipe is not None:
            dx_norm = _safe_clamp(
                (next_pipe.center_x - bird.x) / self.world_width,
                -1.0,
                1.0,
            )
            top_dy_norm = _safe_clamp(
                (next_pipe.top_y - bird.y) / self.ground_y,
                -1.0,
                1.0,
            )
            bottom_dy_norm = _safe_clamp(
                (next_pipe.bottom_y - bird.y) / self.ground_y,
                -1.0,
                1.0,
            )
        else:
            # Graceful deterministic fallback when no upcoming pipe exists yet
            fallback_center = self.ground_y * 0.5
            half_gap = self.default_gap_size * 0.5
            dx_norm = 1.0
            top_dy_norm = _safe_clamp(
                ((fallback_center - half_gap) - bird.y) / self.ground_y,
                -1.0,
                1.0,
            )
            bottom_dy_norm = _safe_clamp(
                ((fallback_center + half_gap) - bird.y) / self.ground_y,
                -1.0,
                1.0,
            )

        return [
            bird_y_norm,
            bird_vy_norm,
            dx_norm,
            top_dy_norm,
            bottom_dy_norm,
        ]
