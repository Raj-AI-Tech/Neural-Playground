"""Thread-safe training statistics, genome telemetry, failure records, and evolution events."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import threading
import time
from typing import Any

from ai.evolution import GenerationStats, MutationActivitySummary, SpeciesSummary
from ai.network_adapter import NetworkSnapshot


class TrainingState(str, Enum):
    """Lifecycle states of the NEAT training manager."""

    IDLE = "IDLE"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    STOPPED = "STOPPED"
    COMPLETED = "COMPLETED"
    ERROR = "ERROR"


@dataclass(frozen=True)
class GenomeTelemetry:
    """Real-time or finalized inspection telemetry for a single genome in the active generation."""

    genome_id: int
    generation: int
    fitness: float
    survival_time: float
    pipes_passed: int
    bird_y: float
    bird_vy: float
    last_output: float
    last_decision: str
    alive: bool
    status: str  # "ALIVE", "FAILED", or "CAP_REACHED"
    failure_reason: str
    vs_avg_delta: float
    is_live_activation: bool
    network_snapshot: NetworkSnapshot | None = None
    last_env_state: dict[str, Any] | None = None


@dataclass(frozen=True)
class FailureRecord:
    """Genuine post-mortem record created when an individual genome fails."""

    genome_id: int
    generation: int
    fitness: float
    survival_time: float
    pipes_passed: int
    failure_reason: str
    above_avg: bool
    summary_text: str


@dataclass(frozen=True)
class EvolutionEvent:
    """Chronological event emitted from actual NEAT engine operations."""

    timestamp_str: str
    category: str  # "INIT", "EVAL", "SPECIES", "MUTATION", "CHAMPION", "GEN"
    message: str


@dataclass(frozen=True)
class TrainingSnapshot:
    """Immutable read-only snapshot consumed safely by the UI thread."""

    training_state: TrainingState = TrainingState.IDLE
    generation: int = 0
    population_size: int = 0
    evaluated_genomes: int = 0
    living_agents: int = 0
    best_fitness: float = 0.0
    avg_fitness: float = 0.0
    median_fitness: float = 0.0
    worst_fitness: float = 0.0
    best_pipes_passed: int = 0
    avg_pipes_passed: float = 0.0
    species_count: int = 0
    species_details: tuple[SpeciesSummary, ...] = ()
    champion_id: int | None = None
    champion_fitness: float = 0.0
    champion_pipes: int = 0
    champion_generation: int = 0
    evaluations_per_sec: float = 0.0
    generations_completed: int = 0
    training_duration: float = 0.0
    cpu_percent: float = 0.0
    training_speed: float = 0.0
    status_message: str = "Ready to evolve. Press START to begin."
    last_error: str | None = None
    history: tuple[dict[str, Any], ...] = ()
    preview_state: dict[str, Any] | None = None
    preview_network: NetworkSnapshot | None = None
    preview_seq: int = 0
    worker_alive: bool = False
    last_update_wall: float = 0.0
    selected_genome_id: int | None = None
    selected_genome: GenomeTelemetry | None = None
    genome_roster: tuple[GenomeTelemetry, ...] = ()
    recent_failures: tuple[FailureRecord, ...] = ()
    mutation_summary: MutationActivitySummary | None = None
    evolution_events: tuple[EvolutionEvent, ...] = ()
    gen_best_genome_id: int | None = None
    last_completed_gen_stats: dict[str, Any] | None = None


class TrainingStatisticsStore:
    """Thread-safe state and metrics container updated by the NEAT worker thread."""

    MAX_RECENT_FAILURES = 20
    MAX_EVOLUTION_EVENTS = 40

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._state: TrainingState = TrainingState.IDLE
        self._generation: int = 0
        self._population_size: int = 0
        self._evaluated_genomes: int = 0
        self._living_agents: int = 0

        self._best_fitness: float = 0.0
        self._avg_fitness: float = 0.0
        self._median_fitness: float = 0.0
        self._worst_fitness: float = 0.0
        self._best_pipes_passed: int = 0
        self._avg_pipes_passed: float = 0.0
        self._species_count: int = 0
        self._species_details: tuple[SpeciesSummary, ...] = ()

        self._champion_id: int | None = None
        self._champion_fitness: float = 0.0
        self._champion_pipes: int = 0
        self._champion_generation: int = 0

        self._evaluations_per_sec: float = 0.0
        self._generations_completed: int = 0
        self._accumulated_duration: float = 0.0
        self._run_started_wall: float | None = None
        self._last_cpu_wall: float = time.perf_counter()
        self._last_cpu_proc: float = time.process_time()
        self._cpu_percent: float = 0.0

        self._training_speed: float = 0.0
        self._status_message: str = "Ready to evolve. Press START to begin."
        self._last_error: str | None = None
        self._history: list[dict[str, Any]] = []
        self._preview_state: dict[str, Any] | None = None
        self._preview_network: NetworkSnapshot | None = None
        self._preview_seq: int = 0
        self._last_update_wall: float = time.perf_counter()

        self._selected_genome_id: int | None = None
        self._selected_genome: GenomeTelemetry | None = None
        self._genome_roster: tuple[GenomeTelemetry, ...] = ()
        self._recent_failures: list[FailureRecord] = []
        self._mutation_summary: MutationActivitySummary | None = None
        self._evolution_events: list[EvolutionEvent] = []
        self._gen_best_genome_id: int | None = None
        self._last_completed_gen_stats: dict[str, Any] | None = None

    def set_state(self, state: TrainingState, message: str | None = None, error: str | None = None) -> None:
        with self._lock:
            now = time.perf_counter()
            if self._state == TrainingState.RUNNING and state != TrainingState.RUNNING:
                if self._run_started_wall is not None:
                    self._accumulated_duration += max(0.0, now - self._run_started_wall)
                    self._run_started_wall = None
            elif state == TrainingState.RUNNING and self._run_started_wall is None:
                self._run_started_wall = now

            self._state = state
            self._last_update_wall = now
            if message is not None:
                self._status_message = message
            if error is not None:
                self._last_error = error
            elif state == TrainingState.RUNNING:
                self._last_error = None

    def set_speed(self, speed: float) -> None:
        with self._lock:
            self._training_speed = max(0.0, float(speed))

    def set_status_message(self, message: str) -> None:
        with self._lock:
            self._status_message = message
            self._last_update_wall = time.perf_counter()

    def add_evolution_event(self, category: str, message: str) -> None:
        with self._lock:
            ts = time.strftime("%H:%M:%S")
            self._evolution_events.insert(0, EvolutionEvent(ts, category, message))
            if len(self._evolution_events) > self.MAX_EVOLUTION_EVENTS:
                del self._evolution_events[self.MAX_EVOLUTION_EVENTS :]

    def set_selected_genome_id(self, genome_id: int | None) -> None:
        with self._lock:
            self._selected_genome_id = int(genome_id) if genome_id is not None else None
            if self._selected_genome_id is None:
                self._selected_genome = None
            else:
                for g in self._genome_roster:
                    if g.genome_id == self._selected_genome_id:
                        self._selected_genome = g
                        if g.last_env_state is not None:
                            self._preview_state = g.last_env_state
                        if g.network_snapshot is not None:
                            self._preview_network = g.network_snapshot
                        self._preview_seq += 1
                        break

    def get_selected_genome_id(self) -> int | None:
        with self._lock:
            return self._selected_genome_id

    def cycle_selected_genome(self, step: int = 1) -> int | None:
        with self._lock:
            if not self._genome_roster:
                return self._selected_genome_id
            ids = [g.genome_id for g in self._genome_roster]
            if self._selected_genome_id not in ids:
                chosen = ids[0]
            else:
                idx = ids.index(self._selected_genome_id)
                chosen = ids[(idx + step) % len(ids)]
            self.set_selected_genome_id(chosen)
            return chosen

    def load_history(self, history: list[dict[str, Any]]) -> None:
        with self._lock:
            self._history = [dict(h) for h in history]
            self._generations_completed = len(self._history)
            if self._history:
                last = self._history[-1]
                self._best_fitness = float(last.get("best_fitness", 0.0))
                self._avg_fitness = float(last.get("avg_fitness", 0.0))
                self._median_fitness = float(last.get("median_fitness", 0.0))
                self._worst_fitness = float(last.get("worst_fitness", 0.0))
                self._best_pipes_passed = int(last.get("best_pipes_passed", 0))
                self._avg_pipes_passed = float(last.get("avg_pipes_passed", 0.0))
                self._species_count = int(last.get("species_count", 0))
                self._last_completed_gen_stats = dict(last)

    def reset_all(self, status_message: str = "Population reset. Ready to start.") -> None:
        with self._lock:
            self._state = TrainingState.IDLE
            self._generation = 0
            self._population_size = 0
            self._evaluated_genomes = 0
            self._living_agents = 0
            self._best_fitness = 0.0
            self._avg_fitness = 0.0
            self._median_fitness = 0.0
            self._worst_fitness = 0.0
            self._best_pipes_passed = 0
            self._avg_pipes_passed = 0.0
            self._species_count = 0
            self._species_details = ()
            self._champion_id = None
            self._champion_fitness = 0.0
            self._champion_pipes = 0
            self._champion_generation = 0
            self._evaluations_per_sec = 0.0
            self._generations_completed = 0
            self._accumulated_duration = 0.0
            self._run_started_wall = None
            self._last_error = None
            self._status_message = status_message
            self._history = []
            self._preview_state = None
            self._preview_network = None
            self._preview_seq += 1
            self._selected_genome_id = None
            self._selected_genome = None
            self._genome_roster = ()
            self._recent_failures = []
            self._mutation_summary = None
            self._evolution_events = []
            self._gen_best_genome_id = None
            self._last_completed_gen_stats = None
            self._last_update_wall = time.perf_counter()

    def record_failure(self, failure: FailureRecord) -> None:
        with self._lock:
            self._recent_failures.insert(0, failure)
            if len(self._recent_failures) > self.MAX_RECENT_FAILURES:
                del self._recent_failures[self.MAX_RECENT_FAILURES :]

    def update_live_progress(
        self,
        generation: int,
        population_size: int,
        evaluated_genomes: int,
        living_agents: int,
        preview_state: dict[str, Any] | None,
        preview_network: NetworkSnapshot | None,
        genome_roster: tuple[GenomeTelemetry, ...] = (),
        selected_genome: GenomeTelemetry | None = None,
    ) -> None:
        with self._lock:
            now_wall = time.perf_counter()
            self._generation = int(generation)
            self._population_size = int(population_size)
            self._evaluated_genomes = int(evaluated_genomes)
            self._living_agents = int(living_agents)
            self._preview_state = preview_state
            self._preview_network = preview_network
            self._preview_seq += 1
            self._last_update_wall = now_wall
            if genome_roster:
                self._genome_roster = genome_roster
            if selected_genome is not None:
                self._selected_genome = selected_genome

            now_proc = time.process_time()
            dw = now_wall - self._last_cpu_wall
            if dw >= 0.35:
                dp = now_proc - self._last_cpu_proc
                self._cpu_percent = max(0.0, min(100.0, (dp / dw) * 100.0))
                self._last_cpu_wall = now_wall
                self._last_cpu_proc = now_proc

    def record_generation(
        self,
        stats: GenerationStats,
        champion_id: int | None,
        champion_fitness: float,
        champion_pipes: int,
        champion_generation: int,
        mutation_summary: MutationActivitySummary | None = None,
    ) -> None:
        with self._lock:
            self._generation = stats.generation
            self._population_size = stats.population_size
            self._evaluated_genomes = stats.evaluated_count
            self._living_agents = 0
            self._best_fitness = stats.best_fitness
            self._avg_fitness = stats.avg_fitness
            self._median_fitness = stats.median_fitness
            self._worst_fitness = stats.worst_fitness
            self._best_pipes_passed = stats.best_pipes_passed
            self._avg_pipes_passed = stats.avg_pipes_passed
            self._species_count = stats.species_count
            self._species_details = stats.species_details
            self._evaluations_per_sec = stats.evaluations_per_sec
            self._generations_completed += 1
            self._mutation_summary = mutation_summary
            self._gen_best_genome_id = stats.champion_genome_id
            self._last_completed_gen_stats = stats.to_dict()
            self._last_update_wall = time.perf_counter()

            self._champion_id = champion_id
            self._champion_fitness = champion_fitness
            self._champion_pipes = champion_pipes
            self._champion_generation = champion_generation

            self._history.append(stats.to_dict())

    def snapshot(self, worker_alive: bool = False) -> TrainingSnapshot:
        with self._lock:
            elapsed = self._accumulated_duration
            if self._state == TrainingState.RUNNING and self._run_started_wall is not None:
                elapsed += max(0.0, time.perf_counter() - self._run_started_wall)

            return TrainingSnapshot(
                training_state=self._state,
                generation=self._generation,
                population_size=self._population_size,
                evaluated_genomes=self._evaluated_genomes,
                living_agents=self._living_agents,
                best_fitness=self._best_fitness,
                avg_fitness=self._avg_fitness,
                median_fitness=self._median_fitness,
                worst_fitness=self._worst_fitness,
                best_pipes_passed=self._best_pipes_passed,
                avg_pipes_passed=self._avg_pipes_passed,
                species_count=self._species_count,
                species_details=self._species_details,
                champion_id=self._champion_id,
                champion_fitness=self._champion_fitness,
                champion_pipes=self._champion_pipes,
                champion_generation=self._champion_generation,
                evaluations_per_sec=self._evaluations_per_sec,
                generations_completed=self._generations_completed,
                training_duration=elapsed,
                cpu_percent=self._cpu_percent,
                training_speed=self._training_speed,
                status_message=self._status_message,
                last_error=self._last_error,
                history=tuple(self._history),
                preview_state=self._preview_state,
                preview_network=self._preview_network,
                preview_seq=self._preview_seq,
                worker_alive=worker_alive,
                last_update_wall=self._last_update_wall,
                selected_genome_id=self._selected_genome_id,
                selected_genome=self._selected_genome,
                genome_roster=self._genome_roster,
                recent_failures=tuple(self._recent_failures),
                mutation_summary=self._mutation_summary,
                evolution_events=tuple(self._evolution_events),
                gen_best_genome_id=self._gen_best_genome_id,
                last_completed_gen_stats=self._last_completed_gen_stats,
            )
