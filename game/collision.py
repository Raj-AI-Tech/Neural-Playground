"""Pure-geometry collision detection independent of rendering."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable

from game.bird import Bird
from game.pipe import PipePair


class CollisionSource(str, Enum):
    """Identifies what obstacle caused a collision."""

    NONE = "NONE"
    UPPER_PIPE = "UPPER_PIPE"
    LOWER_PIPE = "LOWER_PIPE"
    GROUND = "GROUND"
    CEILING = "CEILING"


@dataclass(frozen=True)
class CollisionResult:
    """Outcome of a collision check."""

    collided: bool
    source: CollisionSource = CollisionSource.NONE
    pipe_id: int | None = None


def circle_intersects_rect(
    cx: float,
    cy: float,
    radius: float,
    rx: float,
    ry: float,
    rw: float,
    rh: float,
) -> bool:
    """Return True if a circle (cx, cy, radius) intersects an axis-aligned rectangle."""
    if rw <= 0.0 or rh <= 0.0 or radius <= 0.0:
        return False

    closest_x = max(rx, min(cx, rx + rw))
    closest_y = max(ry, min(cy, ry + rh))
    dx = cx - closest_x
    dy = cy - closest_y
    return (dx * dx + dy * dy) <= (radius * radius)


def check_collisions(
    bird: Bird,
    pipes: Iterable[PipePair],
    ground_y: float,
    ceiling_collision: bool = True,
    ceiling_y: float = 0.0,
) -> CollisionResult:
    """Evaluate bird collisions against ground, ceiling, and pipe pairs.

    Returns NONE immediately if the bird is already dead to avoid duplicate events.
    """
    if not bird.alive:
        return CollisionResult(collided=False, source=CollisionSource.NONE)

    if bird.y + bird.radius >= ground_y:
        return CollisionResult(collided=True, source=CollisionSource.GROUND)

    if ceiling_collision and (bird.y - bird.radius <= ceiling_y):
        return CollisionResult(collided=True, source=CollisionSource.CEILING)

    for pipe in pipes:
        # Quick horizontal broad-phase rejection
        if pipe.x - bird.radius > bird.x or pipe.right + bird.radius < bird.x:
            continue

        ux, uy, uw, uh = pipe.upper_rect()
        if circle_intersects_rect(bird.x, bird.y, bird.radius, ux, uy, uw, uh):
            return CollisionResult(
                collided=True,
                source=CollisionSource.UPPER_PIPE,
                pipe_id=pipe.pipe_id,
            )

        lx, ly, lw, lh = pipe.lower_rect(ground_y)
        if circle_intersects_rect(bird.x, bird.y, bird.radius, lx, ly, lw, lh):
            return CollisionResult(
                collided=True,
                source=CollisionSource.LOWER_PIPE,
                pipe_id=pipe.pipe_id,
            )

    return CollisionResult(collided=False, source=CollisionSource.NONE)
