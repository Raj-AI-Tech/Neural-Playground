"""Observation feature specification and normalization ranges for NEAT agents."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ObservationFeature:
    """Metadata describing a single normalized observation input."""

    index: int
    name: str
    description: str
    min_value: float
    max_value: float


OBSERVATION_SCHEMA: tuple[ObservationFeature, ...] = (
    ObservationFeature(
        index=0,
        name="bird_y_norm",
        description="Bird vertical position normalized by playable height [0.0, 1.0].",
        min_value=0.0,
        max_value=1.0,
    ),
    ObservationFeature(
        index=1,
        name="bird_vy_norm",
        description="Bird vertical velocity normalized by max velocity magnitude [-1.0, 1.0].",
        min_value=-1.0,
        max_value=1.0,
    ),
    ObservationFeature(
        index=2,
        name="next_pipe_dx_norm",
        description="Signed horizontal distance from bird to next pipe center normalized by world width [-1.0, 1.0].",
        min_value=-1.0,
        max_value=1.0,
    ),
    ObservationFeature(
        index=3,
        name="next_pipe_top_dy_norm",
        description="Signed vertical distance from bird to upper gap edge normalized by playable height [-1.0, 1.0].",
        min_value=-1.0,
        max_value=1.0,
    ),
    ObservationFeature(
        index=4,
        name="next_pipe_bottom_dy_norm",
        description="Signed vertical distance from bird to lower gap edge normalized by playable height [-1.0, 1.0].",
        min_value=-1.0,
        max_value=1.0,
    ),
)

OBSERVATION_DIM: int = len(OBSERVATION_SCHEMA)
