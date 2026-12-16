"""Genuine Deep Neural Network Neuroevolution Engine & Thread-safe Training Manager.

Evolves multi-layer feed-forward DeepNeuralNetworks using elitism, tournament selection,
blend/uniform crossover, and Gaussian weight/bias mutation over isolated FlappyEnvironments.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
import math
from pathlib import Path
import statistics
import threading
import time
from typing import Any, Callable

import numpy as np

from controllers.base_controller import Action
from dnn.architecture import ArchitectureSpec, LayerSpec
from dnn.model import DeepNeuralNetwork, ForwardTrace
from game.environment import FlappyEnvironment
from storage.settings_manager import SimulationConfig


class DnnEvoState(str, Enum):
    """Lifecycle states of the DNN neuroevolution worker."""

    IDLE = "IDLE"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    STOPPED = "STOPPED"
    COMPLETED = "COMPLETED"
    ERROR = "ERROR"


@dataclass(frozen=True)
class DnnClusterSummary:
    """Diversity cluster metrics based on L2 weight distances."""

    species_id: int
    size: int
    fitness: float
    adjusted_fitness: float


@dataclass(frozen=True)
class DnnFailureRecord:
    """Post-mortem evaluation record for one DNN genome."""

    genome_id: int
    generation: int
    fitness: float
    survival_time: float
    pipes_passed: int
    failure_reason: str
    above_avg: bool
    summary_text: str


@dataclass(frozen=True)
class DnnEvolutionEvent:
    """Chronological event emitted during DNN evolution."""

    timestamp_str: str
    category: str
    message: str

# Deep Neuroevolution Architecture Presets (all share exact 5 Flappy Bird inputs -> 1 jump output)
DNN_EVO_PRESETS: dict[str, tuple[str, tuple[int, ...], tuple[str, ...]]] = {
    "compact": ("Compact Deep [5-12-16-8-1]", (12, 16, 8, 1), ("tanh", "relu", "tanh", "sigmoid")),
    "standard": ("Deep 4L [5-16-32-16-1]", (16, 32, 16, 1), ("tanh", "relu", "tanh", "sigmoid")),
    "wide": ("Deep 5L [5-24-48-24-12-1]", (24, 48, 24, 12, 1), ("tanh", "gelu", "relu", "tanh", "sigmoid")),
}


def build_dnn_evo_architecture(preset_key: str = "standard", seed: int = 42) -> ArchitectureSpec:
    """Build a multi-layer DNN architecture matching Flappy Bird's 5 inputs -> 1 jump output."""
    key = preset_key.strip().lower()
    if key not in DNN_EVO_PRESETS:
        key = "standard"
    name, dims, acts = DNN_EVO_PRESETS[key]
    layers = [
        LayerSpec(
            name="Output" if i == len(dims) - 1 else f"Hidden {i + 1}",
            neurons=d,
            activation=act,
            is_output=(i == len(dims) - 1),
        )
        for i, (d, act) in enumerate(zip(dims, acts))
    ]
    return ArchitectureSpec(
        name=name,
        preset_key=key,
        input_size=5,
        layers=layers,
        weight_init="xavier",
        bias_init="small_positive",
        seed=seed,
    )


@dataclass
class DnnEvoConfig:
    """Configuration for Deep Neural Network neuroevolution."""

    preset_key: str = "standard"
    population_size: int = 80
    elite_count: int = 6
    tournament_k: int = 5
    crossover_rate: float = 0.75
    weight_mutation_rate: float = 0.22
    weight_mutation_sigma: float = 0.22
    large_mutation_prob: float = 0.04
    large_mutation_sigma: float = 0.65
    bias_mutation_rate: float = 0.22
    bias_mutation_sigma: float = 0.16
    jump_threshold: float = 0.5
    survival_reward_per_step: float = 0.015
    pipe_passage_reward: float = 10.0
    max_fitness: float = 10000.0
    max_steps_per_episode: int = 3600
    base_seed: int = 42
    checkpoint_interval: int = 5
    training_speed: float = 2.0  # 0.0 = MAX speed; >0 = real-time multiplier
    checkpoint_dir: Path = Path("data") / "dnn_evo"


@dataclass(frozen=True)
class DnnGenomeTelemetry:
    """Live or completed telemetry for one DNN genome inside a generation."""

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
    status: str  # "ALIVE", "FAILED", "CAP_REACHED"
    failure_reason: str
    vs_avg_delta: float
    is_live_activation: bool
    forward_trace: ForwardTrace | None = None
    last_env_state: dict[str, Any] | None = None


@dataclass(frozen=True)
class DnnOffspringMutation:
    """Genuine parameter mutation diff recorded between two parent DNNs and one offspring."""

    child_id: int
    parent1_id: int
    parent2_id: int
    weights_mutated: int
    biases_mutated: int
    mean_abs_delta: float
    max_abs_delta: float
    sample_diff: str
    summary_text: str


@dataclass(frozen=True)
class DnnMutationSummary:
    """Aggregate parameter mutation activity observed across one reproduction step."""

    offspring_count: int
    weights_mutated_total: int
    biases_mutated_total: int
    mean_abs_delta: float
    sample_details: tuple[DnnOffspringMutation, ...]


@dataclass(frozen=True)
class DnnEvoSnapshot:
    """Immutable snapshot consumed safely by the Studio UI thread."""

    training_state: DnnEvoState
    preset_key: str
    architecture: ArchitectureSpec
    dimensions: tuple[int, ...]
    total_neurons: int
    trainable_parameters: int
    generation: int
    population_size: int
    evaluated_genomes: int
    living_agents: int
    best_fitness: float
    avg_fitness: float
    median_fitness: float
    worst_fitness: float
    best_pipes_passed: int
    avg_pipes_passed: float
    species_count: int
    species_details: tuple[DnnClusterSummary, ...]
    champion_id: int | None
    champion_fitness: float
    champion_pipes: int
    champion_generation: int
    evaluations_per_sec: float
    generations_completed: int
    training_duration: float
    training_speed: float
    status_message: str
    last_error: str | None
    history: tuple[dict[str, Any], ...]
    preview_state: dict[str, Any] | None
    preview_trace: ForwardTrace | None
    selected_genome_id: int | None
    selected_genome: DnnGenomeTelemetry | None
    genome_roster: tuple[DnnGenomeTelemetry, ...]
    recent_failures: tuple[DnnDnnFailureRecord, ...]
    mutation_summary: DnnMutationSummary | None
    evolution_events: tuple[DnnEvolutionEvent, ...]
    gen_best_genome_id: int | None
    last_completed_gen_stats: dict[str, Any] | None
    worker_alive: bool


class _DnnAgent:
    """Pairs one DeepNeuralNetwork genome with an isolated FlappyEnvironment."""

    def __init__(
        self,
        genome_id: int,
        model: DeepNeuralNetwork,
        env: FlappyEnvironment,
        fitness_tracker: Any,
        jump_threshold: float,
        max_steps: int,
    ) -> None:
        self.genome_id = int(genome_id)
        self.model = model
        self.env = env
        self.fitness_tracker = fitness_tracker
        self.jump_threshold = float(jump_threshold)
        self.max_steps = int(max_steps)

        self.alive: bool = True
        self.steps_taken: int = 0
        self.last_output: float = 0.0
        self.last_action: int = int(Action.IDLE)
        self.last_trace: ForwardTrace = self.model.forward_pass(self.env.get_observation())

    @property
    def fitness(self) -> float:
        return self.fitness_tracker.fitness

    @property
    def survival_time(self) -> float:
        return self.env.scoring.survival_time

    @property
    def pipes_passed(self) -> int:
        return self.env.scoring.pipes_passed

    def step_once(self) -> bool:
        if not self.alive:
            return False
        obs = self.env.get_observation()
        trace = self.model.forward_pass(obs)
        self.last_trace = trace
        out_val = float(trace.final_output[0])
        self.last_output = out_val
        action = Action.JUMP if out_val >= self.jump_threshold else Action.IDLE
        self.last_action = int(action)

        res = self.env.step(action)
        self.steps_taken += 1
        self.fitness_tracker.update(
            alive=not res.done,
            pipes_passed=int(res.info.get("pipes_passed", self.env.scoring.pipes_passed)),
        )
        if res.done or self.steps_taken >= self.max_steps:
            self.alive = False
            self.fitness_tracker.finalize()
        return self.alive


def _clone_params(model: DeepNeuralNetwork) -> list[tuple[np.ndarray, np.ndarray]]:
    return [(layer.W.copy(), layer.b.copy()) for layer in model.layers]


def _set_params(model: DeepNeuralNetwork, params: list[tuple[np.ndarray, np.ndarray]]) -> None:
    for layer, (W, b) in zip(model.layers, params):
        layer.W = W.copy()
        layer.b = b.copy()


def _flatten_params(params: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    parts = [p.ravel() for W, b in params for p in (W, b)]
    return np.concatenate(parts)


class DeepNeuroEvolutionEngine:
    """Executes genuine neuroevolution on a population of DeepNeuralNetworks."""

    def __init__(self, config: DnnEvoConfig, sim_config: SimulationConfig | None = None) -> None:
        self.config = config
        self.sim_config = sim_config or SimulationConfig()
        self.config.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self.architecture: ArchitectureSpec = build_dnn_evo_architecture(
            self.config.preset_key, seed=self.config.base_seed
        )
        self._rng = np.random.default_rng(self.config.base_seed)
        self._next_genome_id: int = 1
        self.generation: int = 0
        self.population: list[tuple[int, DeepNeuralNetwork]] = []

        # Champion state (kept strictly separate from individual experiments)
        self.champion_id: int | None = None
        self.champion_fitness: float = -1e9
        self.champion_pipes: int = 0
        self.champion_generation: int = 0
        self.champion_model: DeepNeuralNetwork | None = None

        self.reset_population(seed=self.config.base_seed)

    def reset_population(self, seed: int | None = None, preset_key: str | None = None) -> None:
        with self._lock:
            if preset_key is not None:
                self.config.preset_key = preset_key
            if seed is not None:
                self.config.base_seed = int(seed)
            self._rng = np.random.default_rng(self.config.base_seed)
            self.architecture = build_dnn_evo_architecture(
                self.config.preset_key, seed=self.config.base_seed
            )
            self._next_genome_id = 1
            self.generation = 0
            self.population = []
            for _ in range(self.config.population_size):
                gid = self._next_genome_id
                self._next_genome_id += 1
                arch = self.architecture.clone()
                arch.seed = int(self._rng.integers(0, 2**31 - 1))
                self.population.append((gid, DeepNeuralNetwork(arch)))

            self.champion_id = None
            self.champion_fitness = -1e9
            self.champion_pipes = 0
            self.champion_generation = 0
            self.champion_model = None

    def get_genome_model(self, genome_id: int) -> DeepNeuralNetwork | None:
        with self._lock:
            if self.champion_id == genome_id and self.champion_model is not None:
                return self._clone_model(self.champion_model)
            for gid, model in self.population:
                if gid == genome_id:
                    return self._clone_model(model)
            return None

    def _clone_model(self, model: DeepNeuralNetwork) -> DeepNeuralNetwork:
        clone = DeepNeuralNetwork(model.architecture)
        _set_params(clone, _clone_params(model))
        return clone

    def _compute_diversity_clusters(
        self,
        agents: list[_DnnAgent],
        threshold: float = 4.2,
    ) -> tuple[DnnClusterSummary, ...]:
        """Group DNN population into genetic clusters by real L2 parameter distance."""
        if not agents:
            return ()
        vectors = [_flatten_params(_clone_params(a.model)) for a in agents]
        scale = max(1.0, math.sqrt(len(vectors[0])))
        clusters: list[tuple[np.ndarray, list[_DnnAgent]]] = []

        for vec, agent in zip(vectors, agents):
            placed = False
            for rep_vec, members in clusters:
                dist = float(np.linalg.norm(vec - rep_vec) / scale) * 10.0
                if dist <= threshold or len(clusters) >= 8:
                    members.append(agent)
                    placed = True
                    break
            if not placed:
                clusters.append((vec, [agent]))

        summaries: list[DnnClusterSummary] = []
        for cid, (_, members) in enumerate(clusters, start=1):
            fits = [a.fitness for a in members]
            summaries.append(
                DnnClusterSummary(
                    species_id=cid,
                    size=len(members),
                    fitness=max(fits) if fits else 0.0,
                    adjusted_fitness=statistics.fmean(fits) if fits else 0.0,
                )
            )
        summaries.sort(key=lambda s: s.size, reverse=True)
        return tuple(summaries)

    def _reproduce(
        self,
        ranked_agents: list[_DnnAgent],
    ) -> tuple[list[tuple[int, DeepNeuralNetwork]], DnnMutationSummary]:
        """Perform elitism, tournament selection, crossover, and Gaussian mutation."""
        pop_n = self.config.population_size
        elites = max(1, min(self.config.elite_count, len(ranked_agents)))
        next_pop: list[tuple[int, DeepNeuralNetwork]] = []

        # Preserve elites unchanged
        for agent in ranked_agents[:elites]:
            next_pop.append((agent.genome_id, self._clone_model(agent.model)))

        # Tournament selection pool
        def _pick_parent() -> _DnnAgent:
            k = min(self.config.tournament_k, len(ranked_agents))
            idxs = self._rng.choice(len(ranked_agents), size=k, replace=False)
            best = max((ranked_agents[int(i)] for i in idxs), key=lambda a: a.fitness)
            return best

        details: list[DnnOffspringMutation] = []
        total_w_mut = 0
        total_b_mut = 0
        deltas: list[float] = []
        offspring_count = pop_n - len(next_pop)

        for _ in range(offspring_count):
            p1 = _pick_parent()
            p2 = _pick_parent()
            child_id = self._next_genome_id
            self._next_genome_id += 1

            p1_params = _clone_params(p1.model)
            p2_params = _clone_params(p2.model)
            child_params: list[tuple[np.ndarray, np.ndarray]] = []

            w_mut_c = 0
            b_mut_c = 0
            c_deltas: list[float] = []
            sample_diff = ""

            for l_idx, ((w1, b1), (w2, b2)) in enumerate(zip(p1_params, p2_params)):
                if float(self._rng.random()) < self.config.crossover_rate:
                    mask_w = self._rng.random(w1.shape) < 0.5
                    cw = np.where(mask_w, w1, w2)
                    mask_b = self._rng.random(b1.shape) < 0.5
                    cb = np.where(mask_b, b1, b2)
                else:
                    cw = w1.copy()
                    cb = b1.copy()

                ref_w = cw.copy()
                ref_b = cb.copy()

                # Gaussian weight mutation + rare large perturbation
                mut_w_mask = self._rng.random(cw.shape) < self.config.weight_mutation_rate
                if np.any(mut_w_mask):
                    large_mask = mut_w_mask & (self._rng.random(cw.shape) < self.config.large_mutation_prob)
                    noise = self._rng.normal(0.0, self.config.weight_mutation_sigma, size=cw.shape)
                    noise = np.where(
                        large_mask,
                        self._rng.normal(0.0, self.config.large_mutation_sigma, size=cw.shape),
                        noise,
                    )
                    cw = np.where(mut_w_mask, np.clip(cw + noise, -5.0, 5.0), cw)
                    dw = np.abs(cw[mut_w_mask] - ref_w[mut_w_mask])
                    w_mut_c += int(np.sum(dw > 1e-6))
                    if dw.size:
                        c_deltas.append(float(np.mean(dw)))
                        if not sample_diff:
                            coords = np.argwhere(mut_w_mask)[0]
                            r_i, c_i = int(coords[0]), int(coords[1])
                            sample_diff = (
                                f"L{l_idx + 1} W[{r_i},{c_i}]: "
                                f"{float(ref_w[r_i, c_i]):+.2f}->{float(cw[r_i, c_i]):+.2f}"
                            )

                mut_b_mask = self._rng.random(cb.shape) < self.config.bias_mutation_rate
                if np.any(mut_b_mask):
                    b_noise = self._rng.normal(0.0, self.config.bias_mutation_sigma, size=cb.shape)
                    cb = np.where(mut_b_mask, np.clip(cb + b_noise, -3.0, 3.0), cb)
                    db = np.abs(cb[mut_b_mask] - ref_b[mut_b_mask])
                    b_mut_c += int(np.sum(db > 1e-6))

                child_params.append((cw, cb))

            child_model = DeepNeuralNetwork(self.architecture)
            _set_params(child_model, child_params)
            next_pop.append((child_id, child_model))

            total_w_mut += w_mut_c
            total_b_mut += b_mut_c
            mean_dw = statistics.fmean(c_deltas) if c_deltas else 0.0
            max_dw = max(c_deltas) if c_deltas else 0.0
            deltas.extend(c_deltas)

            if (w_mut_c > 0 or b_mut_c > 0) and len(details) < 8:
                summary = (
                    f"#{child_id} <- (#{p1.genome_id}, #{p2.genome_id}): "
                    f"{w_mut_c}Δw {b_mut_c}Δb (avg={mean_dw:.3f})"
                )
                details.append(
                    DnnOffspringMutation(
                        child_id=child_id,
                        parent1_id=p1.genome_id,
                        parent2_id=p2.genome_id,
                        weights_mutated=w_mut_c,
                        biases_mutated=b_mut_c,
                        mean_abs_delta=mean_dw,
                        max_abs_delta=max_dw,
                        sample_diff=sample_diff or "Bias perturbation",
                        summary_text=summary,
                    )
                )

        mut_summary = DnnMutationSummary(
            offspring_count=offspring_count,
            weights_mutated_total=total_w_mut,
            biases_mutated_total=total_b_mut,
            mean_abs_delta=statistics.fmean(deltas) if deltas else 0.0,
            sample_details=tuple(details),
        )
        return next_pop, mut_summary


class _DnnFitnessTracker:
    """Tracks survival + pipe passage rewards for one DNN agent evaluation."""

    def __init__(
        self,
        survival_reward_per_step: float = 0.015,
        pipe_passage_reward: float = 10.0,
        max_fitness: float = 10000.0,
    ) -> None:
        self.survival_reward_per_step = float(survival_reward_per_step)
        self.pipe_passage_reward = float(pipe_passage_reward)
        self.max_fitness = float(max_fitness)
        self.fitness: float = 0.0
        self._last_pipes: int = 0
        self._finalized: bool = False

    def update(self, alive: bool, pipes_passed: int) -> None:
        if self._finalized:
            return
        if alive:
            self.fitness += self.survival_reward_per_step
        delta_p = max(0, int(pipes_passed) - self._last_pipes)
        if delta_p > 0:
            self.fitness += delta_p * self.pipe_passage_reward
            self._last_pipes = int(pipes_passed)
        if self.fitness > self.max_fitness:
            self.fitness = self.max_fitness

    def finalize(self) -> float:
        self._finalized = True
        return self.fitness


class DeepNeuroEvolutionManager:
    """Thread-safe controller running DNN neuroevolution for NEURAL EVOLUTION STUDIO."""

    MAX_RECENT_FAILURES = 20
    MAX_EVOLUTION_EVENTS = 40

    def __init__(
        self,
        config: DnnEvoConfig | None = None,
        sim_config_provider: Callable[[], SimulationConfig] | None = None,
    ) -> None:
        self.config = config or DnnEvoConfig()
        self._sim_config_provider = sim_config_provider or SimulationConfig
        self.engine = DeepNeuroEvolutionEngine(
            config=self.config,
            sim_config=self._sim_config_provider(),
        )

        self._lock = threading.RLock()
        self._state: DnnEvoState = DnnEvoState.IDLE
        self._worker: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._pause_event.set()

        # Runtime stats & telemetry protected by _lock
        self._evaluated_genomes: int = 0
        self._living_agents: int = self.config.population_size
        self._best_fitness: float = 0.0
        self._avg_fitness: float = 0.0
        self._median_fitness: float = 0.0
        self._worst_fitness: float = 0.0
        self._best_pipes_passed: int = 0
        self._avg_pipes_passed: float = 0.0
        self._species_count: int = 1
        self._species_details: tuple[DnnClusterSummary, ...] = ()
        self._evaluations_per_sec: float = 0.0
        self._generations_completed: int = 0
        self._accumulated_duration: float = 0.0
        self._run_started_wall: float | None = None
        self._status_message: str = "Ready to evolve Deep Neural Networks. Press FRESH EXP."
        self._last_error: str | None = None
        self._history: list[dict[str, Any]] = []
        self._preview_state: dict[str, Any] | None = None
        self._preview_trace: ForwardTrace | None = None
        self._selected_genome_id: int | None = None
        self._selected_genome: DnnGenomeTelemetry | None = None
        self._genome_roster: tuple[DnnGenomeTelemetry, ...] = ()
        self._recent_failures: list[DnnFailureRecord] = []
        self._mutation_summary: DnnMutationSummary | None = None
        self._evolution_events: list[DnnEvolutionEvent] = []
        self._gen_best_genome_id: int | None = None
        self._last_completed_gen_stats: dict[str, Any] | None = None

        self._emit_init_event()
        # Populate initial preview trace for first idle genome
        if self.engine.population:
            gid, model = self.engine.population[0]
            env0 = FlappyEnvironment(config=self._sim_config_provider(), seed=self.config.base_seed)
            self._preview_state = env0.get_state()
            self._preview_trace = model.forward_pass(env0.get_observation())
            self._selected_genome = DnnGenomeTelemetry(
                genome_id=gid,
                generation=0,
                fitness=0.0,
                survival_time=0.0,
                pipes_passed=0,
                bird_y=env0.bird.y,
                bird_vy=env0.bird.vy,
                last_output=float(self._preview_trace.final_output[0]),
                last_decision="JUMP" if float(self._preview_trace.final_output[0]) >= self.config.jump_threshold else "DO NOTHING",
                alive=True,
                status="IDLE",
                failure_reason="NONE",
                vs_avg_delta=0.0,
                is_live_activation=False,
                forward_trace=self._preview_trace,
                last_env_state=self._preview_state,
            )

    def _emit_init_event(self) -> None:
        s = self.engine.architecture.summarize()
        dims = "-".join(str(d) for d in s.dimensions)
        self._add_event(
            "INIT",
            f"DNN Population initialized: {len(self.engine.population)} untrained [{dims}] ({s.trainable_parameters:,} params).",
        )

    def _add_event(self, category: str, message: str) -> None:
        with self._lock:
            self._evolution_events.insert(0, DnnEvolutionEvent(time.strftime("%H:%M:%S"), category, message))
            if len(self._evolution_events) > self.MAX_EVOLUTION_EVENTS:
                del self._evolution_events[self.MAX_EVOLUTION_EVENTS :]

    def _set_state(self, state: DnnEvoState, msg: str | None = None, err: str | None = None) -> None:
        with self._lock:
            now = time.perf_counter()
            if self._state == DnnEvoState.RUNNING and state != DnnEvoState.RUNNING:
                if self._run_started_wall is not None:
                    self._accumulated_duration += max(0.0, now - self._run_started_wall)
                    self._run_started_wall = None
            elif state == DnnEvoState.RUNNING and self._run_started_wall is None:
                self._run_started_wall = now
            self._state = state
            if msg is not None:
                self._status_message = msg
            if err is not None:
                self._last_error = err
            elif state == DnnEvoState.RUNNING:
                self._last_error = None

    def set_speed(self, speed: float) -> None:
        with self._lock:
            self.config.training_speed = max(0.0, float(speed))

    def select_genome(self, genome_id: int | None) -> None:
        with self._lock:
            self._selected_genome_id = int(genome_id) if genome_id is not None else None
            if self._selected_genome_id is None:
                return
            for g in self._genome_roster:
                if g.genome_id == self._selected_genome_id:
                    self._selected_genome = g
                    if g.last_env_state is not None:
                        self._preview_state = g.last_env_state
                    if g.forward_trace is not None:
                        self._preview_trace = g.forward_trace
                    break

    def cycle_selected_genome(self, step: int = 1) -> int | None:
        with self._lock:
            if not self._genome_roster:
                return self._selected_genome_id
            ids = [g.genome_id for g in self._genome_roster]
            if self._selected_genome_id not in ids:
                chosen = ids[0]
            else:
                chosen = ids[(ids.index(self._selected_genome_id) + step) % len(ids)]
            self.select_genome(chosen)
            return chosen

    def get_snapshot(self) -> DnnEvoSnapshot:
        with self._lock:
            s = self.engine.architecture.summarize()
            elapsed = self._accumulated_duration
            if self._state == DnnEvoState.RUNNING and self._run_started_wall is not None:
                elapsed += max(0.0, time.perf_counter() - self._run_started_wall)
            worker_alive = self._worker is not None and self._worker.is_alive()
            return DnnEvoSnapshot(
                training_state=self._state,
                preset_key=self.config.preset_key,
                architecture=self.engine.architecture.clone(),
                dimensions=s.dimensions,
                total_neurons=s.total_neurons,
                trainable_parameters=s.trainable_parameters,
                generation=self.engine.generation,
                population_size=len(self.engine.population),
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
                champion_id=self.engine.champion_id,
                champion_fitness=max(0.0, self.engine.champion_fitness) if self.engine.champion_id is not None else 0.0,
                champion_pipes=self.engine.champion_pipes,
                champion_generation=self.engine.champion_generation,
                evaluations_per_sec=self._evaluations_per_sec,
                generations_completed=self._generations_completed,
                training_duration=elapsed,
                training_speed=self.config.training_speed,
                status_message=self._status_message,
                last_error=self._last_error,
                history=tuple(self._history),
                preview_state=self._preview_state,
                preview_trace=self._preview_trace,
                selected_genome_id=self._selected_genome_id,
                selected_genome=self._selected_genome,
                genome_roster=self._genome_roster,
                recent_failures=tuple(self._recent_failures),
                mutation_summary=self._mutation_summary,
                evolution_events=tuple(self._evolution_events),
                gen_best_genome_id=self._gen_best_genome_id,
                last_completed_gen_stats=self._last_completed_gen_stats,
                worker_alive=worker_alive,
            )

    def start_fresh_experiment(
        self,
        seed: int | None = None,
        preset_key: str | None = None,
        max_generations: int | None = None,
    ) -> bool:
        """Start a brand-new untrained DNN evolution experiment from Generation 1."""
        self.stop()
        with self._lock:
            self.engine.reset_population(seed=seed, preset_key=preset_key)
            self._evaluated_genomes = 0
            self._living_agents = len(self.engine.population)
            self._best_fitness = 0.0
            self._avg_fitness = 0.0
            self._median_fitness = 0.0
            self._worst_fitness = 0.0
            self._best_pipes_passed = 0
            self._avg_pipes_passed = 0.0
            self._species_count = 1
            self._species_details = ()
            self._evaluations_per_sec = 0.0
            self._generations_completed = 0
            self._accumulated_duration = 0.0
            self._run_started_wall = None
            self._history.clear()
            self._genome_roster = ()
            self._recent_failures.clear()
            self._mutation_summary = None
            self._evolution_events.clear()
            self._gen_best_genome_id = None
            self._last_completed_gen_stats = None
            self._selected_genome_id = None
            self._selected_genome = None
            self._emit_init_event()
        return self.start(max_generations=max_generations)

    def start(self, max_generations: int | None = None) -> bool:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return False
            self._stop_event.clear()
            self._pause_event.set()
            self._set_state(DnnEvoState.RUNNING, "Deep neuroevolution active...")
            self._worker = threading.Thread(
                target=self._worker_loop,
                args=(max_generations,),
                name="DNN-NeuroEvo-Worker",
                daemon=True,
            )
            self._worker.start()
            return True

    def pause(self) -> bool:
        with self._lock:
            if self._state != DnnEvoState.RUNNING:
                return False
            self._pause_event.clear()
            self._set_state(DnnEvoState.PAUSED, "DNN evolution paused.")
            return True

    def resume(self) -> bool:
        with self._lock:
            if self._state != DnnEvoState.PAUSED:
                return False
            self._pause_event.set()
            self._set_state(DnnEvoState.RUNNING, "DNN evolution resumed.")
            return True

    def stop(self, timeout: float = 3.0) -> bool:
        with self._lock:
            if self._state not in (DnnEvoState.RUNNING, DnnEvoState.PAUSED):
                return False
            self._stop_event.set()
            self._pause_event.set()
            worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=timeout)
        with self._lock:
            self._worker = None
            if self._state != DnnEvoState.ERROR:
                self._set_state(DnnEvoState.STOPPED, "DNN evolution stopped cleanly.")
            return True

    def shutdown(self) -> None:
        self.stop(timeout=4.0)

    def save_checkpoint(self, filename: str = "dnn_evo_latest.json") -> Path:
        with self._lock:
            self.config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            target = self.config.checkpoint_dir / filename
            tmp = self.config.checkpoint_dir / f".{filename}.tmp"
            champ_payload = None
            if self.engine.champion_model is not None and self.engine.champion_id is not None:
                champ_payload = {
                    "genome_id": self.engine.champion_id,
                    "fitness": self.engine.champion_fitness,
                    "pipes": self.engine.champion_pipes,
                    "generation": self.engine.champion_generation,
                    "parameters": self.engine.champion_model.to_weights_dict(),
                }
            payload = {
                "preset_key": self.config.preset_key,
                "generation": self.engine.generation,
                "next_genome_id": self.engine._next_genome_id,
                "base_seed": self.config.base_seed,
                "architecture": self.engine.architecture.to_dict(),
                "history": list(self._history),
                "champion": champ_payload,
                "population": [
                    {"genome_id": gid, "parameters": model.to_weights_dict()}
                    for gid, model in self.engine.population
                ],
            }
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            tmp.replace(target)
            self._status_message = f"Saved checkpoint: {target.name}"
            return target

    def load_checkpoint(self, path: str | Path | None = None) -> dict[str, Any]:
        self.stop()
        with self._lock:
            target = Path(path) if path is not None else self.config.checkpoint_dir / "dnn_evo_latest.json"
            if not target.exists():
                raise FileNotFoundError("No DNN evolution checkpoint found in data/dnn_evo/. Start FRESH EXP first.")
            data = json.loads(target.read_text(encoding="utf-8"))
            arch = ArchitectureSpec.from_dict(data["architecture"])
            self.config.preset_key = str(data.get("preset_key", arch.preset_key))
            self.config.base_seed = int(data.get("base_seed", self.config.base_seed))
            self.engine.architecture = arch
            self.engine.generation = int(data["generation"])
            self.engine._next_genome_id = int(data.get("next_genome_id", 1000))
            pop_list: list[tuple[int, DeepNeuralNetwork]] = []
            for item in data["population"]:
                m = DeepNeuralNetwork(arch)
                m.load_weights_dict(item["parameters"])
                pop_list.append((int(item["genome_id"]), m))
            self.engine.population = pop_list

            champ = data.get("champion")
            if champ is not None:
                cm = DeepNeuralNetwork(arch)
                cm.load_weights_dict(champ["parameters"])
                self.engine.champion_id = int(champ["genome_id"])
                self.engine.champion_fitness = float(champ["fitness"])
                self.engine.champion_pipes = int(champ["pipes"])
                self.engine.champion_generation = int(champ["generation"])
                self.engine.champion_model = cm
            else:
                self.engine.champion_id = None
                self.engine.champion_model = None

            self._history = list(data.get("history", []))
            self._generations_completed = len(self._history)
            if self._history:
                last = self._history[-1]
                self._best_fitness = float(last.get("best_fitness", 0.0))
                self._avg_fitness = float(last.get("avg_fitness", 0.0))
                self._median_fitness = float(last.get("median_fitness", 0.0))
                self._worst_fitness = float(last.get("worst_fitness", 0.0))
                self._best_pipes_passed = int(last.get("best_pipes_passed", 0))
                self._avg_pipes_passed = float(last.get("avg_pipes_passed", 0.0))
                self._species_count = int(last.get("species_count", 1))
                self._last_completed_gen_stats = dict(last)

            self._set_state(
                DnnEvoState.STOPPED,
                f"Loaded DNN checkpoint '{target.name}' (Gen {self.engine.generation + 1}). Press RESUME/START.",
            )
            self._add_event("INIT", f"Loaded checkpoint Gen {self.engine.generation + 1} ({len(pop_list)} DNN genomes).")
            return {"path": target, "generation": self.engine.generation, "pop_size": len(pop_list)}

    def continue_experiment(self, path: str | Path | None = None, max_generations: int | None = None) -> dict[str, Any]:
        info = self.load_checkpoint(path=path)
        self.start(max_generations=max_generations)
        return info

    def _to_telemetry(
        self,
        agent: _DnnAgent,
        generation: int,
        mean_fit: float,
        include_trace: bool,
        env_state: dict[str, Any] | None,
    ) -> DnnGenomeTelemetry:
        status = "ALIVE" if agent.alive else ("CAP_REACHED" if agent.steps_taken >= agent.max_steps else "FAILED")
        decision = "JUMP" if agent.last_action == int(Action.JUMP) else "DO NOTHING"
        return DnnGenomeTelemetry(
            genome_id=agent.genome_id,
            generation=generation,
            fitness=agent.fitness,
            survival_time=agent.survival_time,
            pipes_passed=agent.pipes_passed,
            bird_y=agent.env.bird.y,
            bird_vy=agent.env.bird.vy,
            last_output=agent.last_output,
            last_decision=decision,
            alive=agent.alive,
            status=status,
            failure_reason=agent.env.last_collision.source.value,
            vs_avg_delta=agent.fitness - mean_fit,
            is_live_activation=agent.alive,
            forward_trace=agent.last_trace if include_trace else None,
            last_env_state=env_state,
        )

    def _run_one_generation(self) -> None:
        sim_cfg = self._sim_config_provider()
        gen = self.engine.generation
        gen_seed = self.config.base_seed + gen * 131
        gen_start = time.perf_counter()

        agents = [
            _DnnAgent(
                genome_id=gid,
                model=model,
                env=FlappyEnvironment(config=sim_cfg, seed=gen_seed),
                fitness_tracker=_DnnFitnessTracker(
                    survival_reward_per_step=self.config.survival_reward_per_step,
                    pipe_passage_reward=self.config.pipe_passage_reward,
                    max_fitness=self.config.max_fitness,
                ),
                jump_threshold=self.config.jump_threshold,
                max_steps=self.config.max_steps_per_episode,
            )
            for gid, model in self.engine.population
        ]

        agent_by_id = {a.genome_id: a for a in agents}
        total = len(agents)
        living = list(agents)
        dead_states: dict[int, dict[str, Any]] = {}
        sticky_leader = agents[0] if agents else None
        last_push = time.perf_counter()

        def _push_progress(force: bool = False) -> None:
            nonlocal sticky_leader, last_push
            now = time.perf_counter()
            if not force and (now - last_push) < 0.025:
                return
            last_push = now
            with self._lock:
                sel_id = self._selected_genome_id
            viewed = agent_by_id.get(sel_id) if sel_id is not None else sticky_leader
            if viewed is None and agents:
                viewed = agents[0]

            mean_fit = statistics.fmean(a.fitness for a in agents) if agents else 0.0
            if viewed is not None:
                st_dict = viewed.env.get_state() if viewed.alive else dict(dead_states.get(viewed.genome_id) or viewed.env.get_state())
                st_dict["flock"] = [
                    (p.env.bird.x, p.env.bird.y, p.env.bird.rotation, p.env.bird.radius)
                    for p in living[:12]
                    if p is not viewed
                ]
                sel_tel = self._to_telemetry(viewed, gen, mean_fit, include_trace=True, env_state=st_dict)
                p_trace = viewed.last_trace
            else:
                st_dict, sel_tel, p_trace = None, None, None

            ordered = sorted(agents, key=lambda a: (a.alive, a.fitness, -a.genome_id), reverse=True)
            roster = tuple(
                self._to_telemetry(a, gen, mean_fit, include_trace=False, env_state=dead_states.get(a.genome_id))
                for a in ordered
            )
            with self._lock:
                self._evaluated_genomes = total - len(living)
                self._living_agents = len(living)
                self._preview_state = st_dict
                self._preview_trace = p_trace
                self._genome_roster = roster
                if sel_tel is not None:
                    self._selected_genome = sel_tel

        _push_progress(force=True)

        while living:
            if self._stop_event.is_set():
                return
            if not self._pause_event.is_set():
                while not self._pause_event.is_set():
                    if self._stop_event.is_set():
                        return
                    self._pause_event.wait(timeout=0.02)

            tick_start = time.perf_counter()
            next_living: list[_DnnAgent] = []
            newly_dead: list[_DnnAgent] = []
            for agent in living:
                if agent.step_once():
                    next_living.append(agent)
                else:
                    newly_dead.append(agent)
            living = next_living

            if newly_dead:
                r_mean = statistics.fmean(a.fitness for a in agents) if agents else 0.0
                with self._lock:
                    for dead in newly_dead:
                        dead_states[dead.genome_id] = dead.env.get_state()
                        reason = dead.env.last_collision.source.value
                        if reason != "NONE":
                            above = dead.fitness >= r_mean
                            comp = "above" if above else "below"
                            rec = DnnFailureRecord(
                                genome_id=dead.genome_id,
                                generation=gen,
                                fitness=dead.fitness,
                                survival_time=dead.survival_time,
                                pipes_passed=dead.pipes_passed,
                                failure_reason=reason,
                                above_avg=above,
                                summary_text=f"#{dead.genome_id} G{gen + 1} {reason} | Fit {dead.fitness:.2f} ({comp})",
                            )
                            self._recent_failures.insert(0, rec)
                    if len(self._recent_failures) > self.MAX_RECENT_FAILURES:
                        del self._recent_failures[self.MAX_RECENT_FAILURES :]

            if sticky_leader is None or not sticky_leader.alive:
                sticky_leader = max(living, key=lambda a: a.fitness) if living else (max(agents, key=lambda a: a.fitness) if agents else None)

            _push_progress(force=(not living))

            speed = self.config.training_speed
            if speed > 0.0:
                target_dt = sim_cfg.fixed_dt / max(0.25, speed)
                while True:
                    if self._stop_event.is_set():
                        return
                    if not self._pause_event.is_set():
                        break
                    rem = target_dt - (time.perf_counter() - tick_start)
                    if rem <= 0.0005:
                        break
                    time.sleep(min(0.01, rem))

        if self._stop_event.is_set():
            return

        # Complete generation: compute real statistics, diversity clusters, champion & reproduce
        gen_dur = time.perf_counter() - gen_start
        fits = [a.fitness for a in agents]
        pipes = [a.pipes_passed for a in agents]
        ranked = sorted(agents, key=lambda a: (a.fitness, a.pipes_passed), reverse=True)
        gen_best = ranked[0]
        clusters = self.engine._compute_diversity_clusters(agents)
        next_pop, mut_summary = self.engine._reproduce(ranked)

        new_champ = False
        if gen_best.fitness > self.engine.champion_fitness:
            self.engine.champion_fitness = gen_best.fitness
            self.engine.champion_id = gen_best.genome_id
            self.engine.champion_pipes = gen_best.pipes_passed
            self.engine.champion_generation = gen
            self.engine.champion_model = self.engine._clone_model(gen_best.model)
            new_champ = True

        stats_dict = {
            "generation": gen,
            "best_fitness": round(gen_best.fitness, 4),
            "avg_fitness": round(statistics.fmean(fits), 4),
            "median_fitness": round(statistics.median(fits), 4),
            "worst_fitness": round(min(fits), 4),
            "best_pipes_passed": max(pipes),
            "avg_pipes_passed": round(statistics.fmean(pipes), 4),
            "species_count": len(clusters),
            "population_size": len(agents),
            "evaluated_count": len(agents),
            "champion_genome_id": gen_best.genome_id,
            "duration_seconds": round(gen_dur, 4),
            "evaluations_per_sec": round(len(agents) / max(1e-6, gen_dur), 2),
        }

        with self._lock:
            self.engine.population = next_pop
            self.engine.generation = gen + 1
            self._best_fitness = stats_dict["best_fitness"]
            self._avg_fitness = stats_dict["avg_fitness"]
            self._median_fitness = stats_dict["median_fitness"]
            self._worst_fitness = stats_dict["worst_fitness"]
            self._best_pipes_passed = stats_dict["best_pipes_passed"]
            self._avg_pipes_passed = stats_dict["avg_pipes_passed"]
            self._species_count = len(clusters)
            self._species_details = clusters
            self._evaluations_per_sec = stats_dict["evaluations_per_sec"]
            self._generations_completed += 1
            self._mutation_summary = mut_summary
            self._gen_best_genome_id = gen_best.genome_id
            self._last_completed_gen_stats = stats_dict
            self._history.append(stats_dict)

        self._add_event(
            "EVAL",
            f"Gen {gen + 1} evaluated {len(agents)} DNNs | Best {gen_best.fitness:.2f} (#{gen_best.genome_id}), Avg {stats_dict['avg_fitness']:.2f}, Pipes {stats_dict['best_pipes_passed']}",
        )
        self._add_event(
            "SPECIES",
            f"Diversity clusters: {len(clusters)} (sizes: {', '.join(str(c.size) for c in clusters[:5])})",
        )
        self._add_event(
            "MUTATION",
            f"Evolved {mut_summary.offspring_count} DNN offspring: {mut_summary.weights_mutated_total} weights mutated, {mut_summary.biases_mutated_total} biases mutated",
        )
        if mut_summary.sample_details:
            self._add_event("MUTATION", mut_summary.sample_details[0].summary_text)
        if new_champ:
            self._add_event(
                "CHAMPION",
                f"New DNN Champion #{gen_best.genome_id} (Gen {gen + 1}): Fit {gen_best.fitness:.2f}, Pipes {gen_best.pipes_passed}",
            )
        self._add_event("GEN", f"Gen {gen + 2} DNN population initialized ({len(next_pop)} networks)")

        if (gen + 1) % self.config.checkpoint_interval == 0:
            self.save_checkpoint()

    def _worker_loop(self, max_generations: int | None) -> None:
        gens = 0
        try:
            while not self._stop_event.is_set():
                if max_generations is not None and gens >= max_generations:
                    self._set_state(DnnEvoState.COMPLETED, f"Completed {gens} generation(s).")
                    break
                if not self._pause_event.is_set():
                    self._pause_event.wait(timeout=0.02)
                    continue
                self._run_one_generation()
                gens += 1
        except Exception as exc:
            self._set_state(DnnEvoState.ERROR, f"Evolution error: {exc}", err=str(exc))
