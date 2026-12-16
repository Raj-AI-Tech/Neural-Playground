"""Abstract action interface decoupling controllers from simulation physics."""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import IntEnum
from typing import Sequence


class Action(IntEnum):
    """Discrete simulation actions shared by human and future AI agents."""

    IDLE = 0
    JUMP = 1


class BaseController(ABC):
    """Base interface for any agent controlling a FlappyEnvironment."""

    @abstractmethod
    def get_action(self, observation: Sequence[float] | None = None) -> int:
        """Return Action.IDLE (0) or Action.JUMP (1) for the current step."""

    def reset(self) -> None:
        """Reset controller internal state between episodes."""
