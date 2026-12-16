"""Unit tests for scoring logic and persistent JSON best-score storage."""

from __future__ import annotations

from pathlib import Path

from game.pipe import PipePair
from game.scoring import ScoringSystem
from storage.score_manager import ScoreManager


def test_score_increments_once_per_passed_pipe() -> None:
    scoring = ScoringSystem(initial_best_score=0)
    pipe = PipePair(pipe_id=1, x=200.0, width=76.0, gap_center=300.0, gap_size=160.0)
    # pipe.center_x = 238.0 -> bird at 320.0 has passed it
    assert scoring.update(dt=1.0 / 60.0, bird_x=320.0, pipes=[pipe], alive=True) is True
    assert scoring.score == 1
    assert scoring.pipes_passed == 1

    # Repeated calls with same pipe must never award duplicate points
    assert scoring.update(dt=1.0 / 60.0, bird_x=320.0, pipes=[pipe], alive=True) is False
    assert scoring.score == 1
    assert scoring.pipes_passed == 1


def test_dead_bird_cannot_score_and_finalize_locks_score() -> None:
    scoring = ScoringSystem(initial_best_score=5)
    pipe = PipePair(pipe_id=1, x=200.0, width=76.0, gap_center=300.0, gap_size=160.0)
    scoring.update(dt=0.5, bird_x=320.0, pipes=[pipe], alive=True)
    final = scoring.finalize()
    assert final == 1
    assert scoring.best_score == 5

    pipe2 = PipePair(pipe_id=2, x=150.0, width=76.0, gap_center=300.0, gap_size=160.0)
    assert scoring.update(dt=0.5, bird_x=320.0, pipes=[pipe2], alive=False) is False
    assert scoring.score == 1


def test_score_manager_persistence_and_corrupted_file_handling(tmp_path: Path) -> None:
    score_file = tmp_path / "scores.json"

    # Missing file initializes cleanly to zeros
    mgr = ScoreManager(score_path=score_file)
    assert mgr.best_score == 0

    assert mgr.record_run(score=7, survival_time=12.5, pipes_passed=7) is True
    assert mgr.best_score == 7

    # Reload from disk
    mgr2 = ScoreManager(score_path=score_file)
    assert mgr2.best_score == 7
    assert mgr2.record.total_runs == 1
    assert mgr2.record.total_pipes_passed == 7

    # Lower score does not overwrite best_score
    assert mgr2.record_run(score=3, survival_time=5.0, pipes_passed=3) is False
    assert mgr2.best_score == 7

    # Corrupted JSON recovers gracefully
    score_file.write_text("{corrupt json!!!", encoding="utf-8")
    mgr3 = ScoreManager(score_path=score_file)
    assert mgr3.best_score == 0
