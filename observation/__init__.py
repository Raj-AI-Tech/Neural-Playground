"""Observation extraction package for NEAT-ready simulation inputs."""

from observation.observation_manager import ObservationManager
from observation.observation_schema import (
    OBSERVATION_DIM,
    OBSERVATION_SCHEMA,
    ObservationFeature,
)

__all__ = [
    "OBSERVATION_DIM",
    "OBSERVATION_SCHEMA",
    "ObservationFeature",
    "ObservationManager",
]
