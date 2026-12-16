"""Edge-triggered human keyboard/pointer controller for FlappyEnvironment."""

from __future__ import annotations

from typing import Sequence

from controllers.base_controller import Action, BaseController


class HumanController(BaseController):
    """Converts discrete user jump triggers into simulation actions without key-repeat spam."""

    def __init__(self) -> None:
        self._jump_queued: bool = False

    def trigger_jump(self) -> None:
        """Queue a single jump action to be consumed on the next simulation step."""
        self._jump_queued = True

    def get_action(self, observation: Sequence[float] | None = None) -> int:
        """Consume any queued jump trigger and return an integer simulation action."""
        if self._jump_queued:
            self._jump_queued = False
            return int(Action.JUMP)
        return int(Action.IDLE)

    def reset(self) -> None:
        """Clear pending input triggers."""
        self._jump_queued = False
