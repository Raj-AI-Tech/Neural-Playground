"""Pipe obstacle data model."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PipePair:
    """Represents a single upper/lower pipe obstacle pair and its gap geometry."""

    pipe_id: int
    x: float
    width: float
    gap_center: float
    gap_size: float
    passed: bool = False
    scored: bool = False

    @property
    def top_y(self) -> float:
        """Bottom Y edge of the upper pipe (top edge of the passable gap)."""
        return self.gap_center - self.gap_size * 0.5

    @property
    def bottom_y(self) -> float:
        """Top Y edge of the lower pipe (bottom edge of the passable gap)."""
        return self.gap_center + self.gap_size * 0.5

    @property
    def right(self) -> float:
        """Rightmost X coordinate of the pipe pair."""
        return self.x + self.width

    @property
    def center_x(self) -> float:
        """Horizontal center X coordinate of the pipe pair."""
        return self.x + self.width * 0.5

    def upper_rect(self) -> tuple[float, float, float, float]:
        """Return (x, y, width, height) for the upper pipe."""
        return (self.x, 0.0, self.width, max(0.0, self.top_y))

    def lower_rect(self, ground_y: float) -> tuple[float, float, float, float]:
        """Return (x, y, width, height) for the lower pipe down to ground_y."""
        height = max(0.0, ground_y - self.bottom_y)
        return (self.x, self.bottom_y, self.width, height)
