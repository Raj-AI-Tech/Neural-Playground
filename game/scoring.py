"""Deterministic scoring and survival metrics tracker."""

from __future__ import annotations

from typing import Iterable

from game.pipe import PipePair


class ScoringSystem:
    """Tracks score, pipes passed, best score, and survival duration."""

    def __init__(self, initial_best_score: int = 0) -> None:
        self.score: int = 0
        self.best_score: int = max(0, int(initial_best_score))
        self.pipes_passed: int = 0
        self.survival_time: float = 0.0
        self.final_score: int = 0
        self._finalized: bool = False

    def reset(self, best_score: int | None = None) -> None:
        """Reset run counters while preserving or updating best_score."""
        if best_score is not None:
            self.best_score = max(self.best_score, int(best_score))
        self.score = 0
        self.pipes_passed = 0
        self.survival_time = 0.0
        self.final_score = 0
        self._finalized = False

    def update(
        self,
        dt: float,
        bird_x: float,
        pipes: Iterable[PipePair],
        alive: bool,
    ) -> bool:
        """Update survival time and award points for newly passed pipes.

        Returns True if at least one point was awarded during this update.
        """
        if not alive or self._finalized:
            return False

        if dt > 0.0:
            self.survival_time += dt

        scored_any = False
        for pipe in pipes:
            if not pipe.passed and bird_x > pipe.center_x:
                pipe.passed = True
                if not pipe.scored:
                    pipe.scored = True
                    self.score += 1
                    self.pipes_passed += 1
                    if self.score > self.best_score:
                        self.best_score = self.score
                    scored_any = True

        return scored_any

    def finalize(self) -> int:
        """Lock final score when the run ends."""
        if not self._finalized:
            self.final_score = self.score
            self._finalized = True
        return self.final_score
