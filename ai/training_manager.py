"""Asynchronous training manager controlling NEAT worker lifecycle and thread safety."""

from __future__ import annotations

import logging
from pathlib import Path
import threading
from typing import Callable

from ai.neat_engine import NeatEngine, TrainingInterrupted
from ai.training_config import TrainingConfig
from ai.training_statistics import (
    TrainingSnapshot,
    TrainingState,
    TrainingStatisticsStore,
)
from storage.checkpoint_manager import CheckpointInfo
from storage.settings_manager import SimulationConfig

logger = logging.getLogger(__name__)


class TrainingManager:
    """Thread-safe controller for starting, pausing, resuming, stopping, and checkpointing NEAT."""

    def __init__(
        self,
        training_config: TrainingConfig | None = None,
        sim_config_provider: Callable[[], SimulationConfig] | None = None,
    ) -> None:
        self.training_config = training_config or TrainingConfig()
        self._sim_config_provider = sim_config_provider or SimulationConfig
        self.stats_store = TrainingStatisticsStore()
        self.stats_store.set_speed(self.training_config.training_speed)

        self.engine = NeatEngine(
            training_config=self.training_config,
            sim_config=self._sim_config_provider(),
            stats_store=self.stats_store,
        )

        self._lifecycle_lock = threading.RLock()
        self._worker: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._pause_event.set()  # Set = not paused; clear = paused
        self._worker_paused_event = threading.Event()

    def get_snapshot(self) -> TrainingSnapshot:
        """Return an immutable snapshot of current training progress and stats."""
        alive = bool(self._worker is not None and self._worker.is_alive())
        return self.stats_store.snapshot(worker_alive=alive)

    def select_genome(self, genome_id: int | None) -> None:
        """Pin a specific genome ID in the live viewer (or None for auto-leader)."""
        self.stats_store.set_selected_genome_id(genome_id)

    def cycle_selected_genome(self, step: int = 1) -> int | None:
        """Step through genomes in the active generation roster."""
        return self.stats_store.cycle_selected_genome(step=step)

    def set_speed(self, speed: float) -> None:
        """Update training simulation speed (0.0 = MAX unthrottled, >0 = real-time multiplier)."""
        clean_speed = max(0.0, float(speed))
        self.training_config.training_speed = clean_speed
        self.stats_store.set_speed(clean_speed)

    def start(self, max_generations: int | None = None) -> bool:
        """Start or resume background NEAT training. Returns True if worker started."""
        with self._lifecycle_lock:
            state = self.stats_store.snapshot().training_state
            if state == TrainingState.PAUSED:
                return self.resume()
            if state == TrainingState.RUNNING and self._worker and self._worker.is_alive():
                return False

            # Ensure previous dead worker handle is joined
            self._join_worker_locked()
            self._stop_event.clear()
            self._pause_event.set()
            self.stats_store.set_state(
                TrainingState.RUNNING,
                message="Training active — evolving neural population...",
            )
            self._worker = threading.Thread(
                target=self._worker_loop,
                args=(max_generations,),
                name="NEAT-Training-Worker",
                daemon=True,
            )
            self._worker.start()
            return True

    def pause(self) -> bool:
        """Pause training while preserving exact mid-generation or between-generation state."""
        with self._lifecycle_lock:
            if self.stats_store.snapshot().training_state != TrainingState.RUNNING:
                return False
            self._pause_event.clear()
            self.stats_store.set_state(
                TrainingState.PAUSED,
                message="Training paused. State preserved.",
            )
            return True

    def resume(self) -> bool:
        """Resume a paused training session."""
        with self._lifecycle_lock:
            if self.stats_store.snapshot().training_state != TrainingState.PAUSED:
                return False
            self._pause_event.set()
            self.stats_store.set_state(
                TrainingState.RUNNING,
                message="Training resumed.",
            )
            return True

    def stop(self, timeout: float = 5.0) -> bool:
        """Stop training cleanly without corrupting population or stored history."""
        with self._lifecycle_lock:
            state = self.stats_store.snapshot().training_state
            if state not in (TrainingState.RUNNING, TrainingState.PAUSED):
                return False

            self._stop_event.set()
            self._pause_event.set()  # Unblock if paused so worker exits promptly
            worker = self._worker

        if worker is not None and worker.is_alive():
            worker.join(timeout=timeout)

        with self._lifecycle_lock:
            self._worker = None
            if self.stats_store.snapshot().training_state != TrainingState.ERROR:
                self.stats_store.set_state(
                    TrainingState.STOPPED,
                    message="Training stopped cleanly.",
                )
            return True

    def restart(self, max_generations: int | None = None) -> bool:
        """Stop any running session, reset population, and start fresh training."""
        self.reset_population()
        return self.start(max_generations=max_generations)

    def start_fresh_experiment(
        self,
        seed: int | None = None,
        max_generations: int | None = None,
    ) -> bool:
        """Start a brand-new untrained NEAT experiment from Generation 1 without saved champions."""
        self.stop()
        with self._lifecycle_lock:
            if seed is not None:
                self.training_config.base_seed = int(seed)
            self.engine.reset_population()
            self.stats_store.set_selected_genome_id(None)
        return self.start(max_generations=max_generations)

    def continue_experiment(
        self,
        path: str | Path | None = None,
        max_generations: int | None = None,
    ) -> CheckpointInfo:
        """Load the latest (or specified) checkpoint and resume evolutionary training."""
        info = self.load_checkpoint(path=path)
        self.start(max_generations=max_generations)
        return info

    def reset_population(self) -> None:
        """Stop active training and initialize a brand-new population and history."""
        self.stop()
        with self._lifecycle_lock:
            self.engine.reset_population()

    def save_checkpoint(self) -> Path:
        """Persist a manual checkpoint cleanly, synchronizing with the worker if active."""
        with self._lifecycle_lock:
            was_running = (
                self.stats_store.snapshot().training_state == TrainingState.RUNNING
                and self._worker is not None
                and self._worker.is_alive()
            )
            if was_running:
                self._worker_paused_event.clear()
                self._pause_event.clear()
                self._worker_paused_event.wait(timeout=1.0)
            try:
                ckpt_path = self.engine.save_checkpoint()
                self.stats_store.set_status_message(f"Checkpoint saved: {ckpt_path.name}")
                return ckpt_path
            finally:
                if was_running:
                    self._pause_event.set()

    def load_checkpoint(self, path: str | Path | None = None) -> CheckpointInfo:
        """Stop current training and restore population from a checkpoint file."""
        self.stop()
        with self._lifecycle_lock:
            target = Path(path) if path is not None else None
            if target is None:
                latest = self.engine.checkpoint_manager.get_latest_checkpoint()
                if latest is None:
                    raise FileNotFoundError(
                        "No checkpoints found in data/checkpoints. Save or train first."
                    )
                target = latest.path

            info = self.engine.restore_checkpoint(target)
            self.stats_store.set_state(
                TrainingState.STOPPED,
                message=f"Loaded checkpoint '{info.path.name}' (Gen {info.generation}). Press START to resume.",
            )
            return info

    def list_checkpoints(self) -> list[CheckpointInfo]:
        return self.engine.checkpoint_manager.list_checkpoints()

    def shutdown(self) -> None:
        """Cleanly terminate background worker on application exit."""
        self.stop(timeout=5.0)

    def _join_worker_locked(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=2.0)
        self._worker = None

    def _wait_if_paused(self) -> None:
        if not self._pause_event.is_set():
            self._worker_paused_event.set()
            while not self._pause_event.is_set():
                if self._stop_event.is_set():
                    self._worker_paused_event.clear()
                    raise TrainingInterrupted("Stop requested while paused.")
                self._pause_event.wait(timeout=0.01)
            self._worker_paused_event.clear()

    def _worker_loop(self, max_generations: int | None) -> None:
        gens_run = 0
        try:
            while not self._stop_event.is_set():
                if max_generations is not None and gens_run >= max_generations:
                    self.stats_store.set_state(
                        TrainingState.COMPLETED,
                        message=f"Completed target {max_generations} generation(s).",
                    )
                    break

                self._wait_if_paused()
                if self._stop_event.is_set():
                    break

                finished, reason = self.engine.run_generation(
                    wait_if_paused=self._wait_if_paused,
                    should_stop=self._stop_event.is_set,
                    get_speed=lambda: self.training_config.training_speed,
                    sim_config=self._sim_config_provider(),
                )
                gens_run += 1

                if finished:
                    self.stats_store.set_state(
                        TrainingState.COMPLETED,
                        message=reason or "Training completed.",
                    )
                    break
        except TrainingInterrupted:
            logger.info("NEAT training worker interrupted cleanly.")
        except Exception as exc:
            logger.exception("NEAT training worker encountered an error.")
            self.stats_store.set_state(
                TrainingState.ERROR,
                message="Training halted due to error.",
                error=str(exc),
            )
