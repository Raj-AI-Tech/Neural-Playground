"""Flappy Bird simulation engine package."""

from game.bird import Bird
from game.collision import CollisionResult, CollisionSource, check_collisions
from game.environment import FlappyEnvironment, StepResult
from game.game_state import GameState
from game.physics import PhysicsEngine
from game.pipe import PipePair
from game.pipe_manager import PipeManager
from game.scoring import ScoringSystem

__all__ = [
    "Bird",
    "CollisionResult",
    "CollisionSource",
    "FlappyEnvironment",
    "GameState",
    "PhysicsEngine",
    "PipeManager",
    "PipePair",
    "ScoringSystem",
    "StepResult",
]
