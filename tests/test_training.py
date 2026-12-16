"""Tests for TrainingManager lifecycle controls and multi-generation stability."""

from __future__ import annotations

import math
from pathlib import Path
import time

from ai.training_config import TrainingConfig
from ai.training_manager import TrainingManager
from ai.training_statistics import TrainingState


def _small_config(tmp_path: Path, pop_size: int = 24) -> Path:
    src = Path(__file__).resolve().parent.parent / "config" / "neat_config.txt"
    text = src.read_text(encoding="utf-8").replace(
        "pop_size               = 100",
        f"pop_size               = {pop_size}",
    )
    out = tmp_path / f"neat_{pop_size}.txt"
    out.write_text(text, encoding="utf-8")
    return out


def test_training_manager_controls_start_pause_resume_stop_reset(tmp_path: Path) -> None:
    cfg_path = _small_config(tmp_path, pop_size=20)
    t_cfg = TrainingConfig(
        neat_config_path=cfg_path,
        max_steps_per_episode=800,
        training_speed=2.0,  # Slow enough to cleanly exercise pause/resume
        checkpoint_dir=tmp_path / "ckpts",
        champion_dir=tmp_path / "champs",
        history_path=tmp_path / "history.json",
    )
    mgr = TrainingManager(training_config=t_cfg)

    try:
        assert mgr.get_snapshot().training_state == TrainingState.IDLE
        assert mgr.start() is True
        time.sleep(0.15)
        assert mgr.get_snapshot().training_state == TrainingState.RUNNING

        assert mgr.pause() is True
        assert mgr.get_snapshot().training_state == TrainingState.PAUSED

        assert mgr.resume() is True
        assert mgr.get_snapshot().training_state == TrainingState.RUNNING

        assert mgr.stop() is True
        assert mgr.get_snapshot().training_state == TrainingState.STOPPED

        mgr.reset_population()
        snap = mgr.get_snapshot()
        assert snap.training_state == TrainingState.IDLE
        assert snap.generations_completed == 0
    finally:
        mgr.shutdown()
        assert mgr._worker is None


def test_longer_training_stability_and_performance_benchmark(tmp_path: Path) -> None:
    """Run 10 full NEAT generations at MAX speed and verify stability and real progress."""
    cfg_path = _small_config(tmp_path, pop_size=30)
    t_cfg = TrainingConfig(
        neat_config_path=cfg_path,
        max_steps_per_episode=1500,
        checkpoint_interval=5,
        training_speed=0.0,
        checkpoint_dir=tmp_path / "ckpts",
        champion_dir=tmp_path / "champs",
        history_path=tmp_path / "history.json",
    )
    mgr = TrainingManager(training_config=t_cfg)

    try:
        assert mgr.start(max_generations=10) is True
        deadline = time.perf_counter() + 25.0
        while time.perf_counter() < deadline:
            snap = mgr.get_snapshot()
            if snap.training_state in (TrainingState.COMPLETED, TrainingState.ERROR):
                break
            time.sleep(0.05)

        snap = mgr.get_snapshot()
        assert snap.training_state == TrainingState.COMPLETED, snap.last_error
        assert snap.generations_completed == 10
        assert snap.last_error is None
        assert len(snap.history) == 10
        assert snap.evaluations_per_sec > 0.0

        for gen_entry in snap.history:
            assert math.isfinite(gen_entry["best_fitness"])
            assert math.isfinite(gen_entry["avg_fitness"])
            assert gen_entry["best_fitness"] >= gen_entry["worst_fitness"]
            assert gen_entry["evaluated_count"] == 30

        # Verify real failure records, genome roster, and parent-offspring mutation tracking
        assert len(snap.recent_failures) >= 1
        assert snap.recent_failures[0].failure_reason in (
            "GROUND",
            "CEILING",
            "UPPER_PIPE",
            "LOWER_PIPE",
        )
        assert snap.mutation_summary is not None
        assert snap.mutation_summary.offspring_count > 0
        assert len(snap.genome_roster) >= 1

        # Verify individual genome pinning & cycling
        chosen_id = snap.genome_roster[0].genome_id
        mgr.select_genome(chosen_id)
        assert mgr.get_snapshot().selected_genome_id == chosen_id
        next_id = mgr.cycle_selected_genome(1)
        assert next_id is not None
    finally:
        mgr.shutdown()
        assert mgr.get_snapshot().worker_alive is False
