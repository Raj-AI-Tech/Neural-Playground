"""Isolated Live AI Demo runner executing real NEAT genomes in an independent environment."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import neat

from ai.network_adapter import NetworkAdapter, NetworkSnapshot
from ai.training_config import TrainingConfig, load_and_validate_neat_config
from ai.training_manager import TrainingManager
from controllers.base_controller import Action
from game.environment import FlappyEnvironment, StepResult
from storage.checkpoint_manager import CheckpointManager
from storage.genome_manager import GenomeManager
from storage.settings_manager import SimulationConfig


@dataclass(frozen=True)
class DemoGenomeCandidate:
    """Immutable descriptor for an available genome in LIVE AI DEMO."""

    genome_id: int
    generation: int
    fitness: float
    pipes_passed: int
    is_trained: bool
    source_label: str
    origin_detail: str
    genome: neat.DefaultGenome


@dataclass(frozen=True)
class LiveDemoTelemetry:
    """Real-time runtime snapshot displayed on the LIVE AI DEMO HUD."""

    ai_status: str  # "ACTIVE", "PAUSED", or "GAME OVER"
    genome_id: int | None
    generation: int | None
    is_trained: bool
    source_label: str
    origin_detail: str
    candidate_index: int
    candidate_count: int
    score: int
    pipes_passed: int
    survival_time: float
    last_inputs: tuple[float, ...]
    last_output: float
    last_decision: str  # "JUMP" or "DO NOTHING"
    collision_source: str
    speed_multiplier: float
    notice_message: str


class LiveAIDemoSession:
    """Drives an independent FlappyEnvironment with a real NEAT neural network.

    Completely decoupled from background training and human gameplay:
    - Owns its own FlappyEnvironment instance and NetworkAdapter.
    - Deep-copies selected genomes so demo runs never mutate training or saved files.
    """

    SPEED_OPTIONS: tuple[tuple[str, float], ...] = (
        ("1x", 1.0),
        ("2x", 2.0),
        ("5x", 5.0),
        ("MAX", 15.0),
    )

    def __init__(
        self,
        training_config: TrainingConfig | None = None,
        sim_config_provider: Callable[[], SimulationConfig] | None = None,
        training_manager: TrainingManager | None = None,
        seed: int = 100,
    ) -> None:
        self.training_config = training_config or TrainingConfig()
        self._sim_config_provider = sim_config_provider or SimulationConfig
        self.training_manager = training_manager
        self.seed = int(seed)

        self.neat_config: neat.Config = load_and_validate_neat_config(
            self.training_config.neat_config_path
        )
        self.genome_manager = GenomeManager(self.training_config.champion_dir)
        self.checkpoint_manager = CheckpointManager(self.training_config.checkpoint_dir)

        self.env = FlappyEnvironment(config=self._sim_config_provider(), seed=self.seed)
        self.candidates: list[DemoGenomeCandidate] = []
        self.selected_index: int = 0
        self.network: NetworkAdapter | None = None
        self.speed_multiplier: float = 1.0

        self.last_inputs: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)
        self.last_output: float = 0.0
        self.last_decision: str = "DO NOTHING"
        self.notice_message: str = ""

    def discover_candidates(self) -> list[DemoGenomeCandidate]:
        """Collect available trained champions, checkpoint genomes, or live population genomes."""
        found: list[DemoGenomeCandidate] = []
        seen_keys: set[tuple[int, int, str]] = set()

        # 1. Saved champions from data/champions/ (prefer highest fitness / pipes)
        for meta in self.genome_manager.list_champions():
            fname = meta.get("file")
            if not fname:
                continue
            pkl_path = self.genome_manager.champion_dir / str(fname)
            try:
                genome, loaded_meta = self.genome_manager.load_genome(pkl_path)
                gid = int(loaded_meta.get("genome_id", genome.key))
                gen = int(loaded_meta.get("generation", 0))
                fit = float(loaded_meta.get("fitness", 0.0))
                pipes = int(loaded_meta.get("pipes_passed", 0))
                is_trained = (gen >= 1) or (pipes >= 1)
                label = "TRAINED CHAMPION" if is_trained else "UNTRAINED / GEN 0"
                key = (gid, gen, label)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                found.append(
                    DemoGenomeCandidate(
                        genome_id=gid,
                        generation=gen,
                        fitness=fit,
                        pipes_passed=pipes,
                        is_trained=is_trained,
                        source_label=label,
                        origin_detail=f"Saved file: {pkl_path.name}",
                        genome=copy.deepcopy(genome),
                    )
                )
            except Exception:
                continue

        # 2. Best genomes from saved checkpoints in data/checkpoints/
        for ckpt in self.checkpoint_manager.list_checkpoints()[:3]:
            try:
                pop, _ = self.checkpoint_manager.load_checkpoint(ckpt.path, self.neat_config)
                scored_genomes = [
                    g for g in pop.population.values() if g.fitness is not None
                ]
                pick_pool = scored_genomes or list(pop.population.values())
                if not pick_pool:
                    continue
                best_g = max(
                    pick_pool,
                    key=lambda g: float(g.fitness) if g.fitness is not None else -1.0,
                )
                gen = int(pop.generation)
                fit = float(best_g.fitness) if best_g.fitness is not None else 0.0
                is_trained = gen >= 1
                label = "CHECKPOINT GENOME" if is_trained else "UNTRAINED CHECKPOINT"
                key = (int(best_g.key), gen, label)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                found.append(
                    DemoGenomeCandidate(
                        genome_id=int(best_g.key),
                        generation=gen,
                        fitness=fit,
                        pipes_passed=0,
                        is_trained=is_trained,
                        source_label=label,
                        origin_detail=f"Checkpoint: {ckpt.path.name}",
                        genome=copy.deepcopy(best_g),
                    )
                )
            except Exception:
                continue

        # 3. Current-generation genomes from active TrainingManager population (fallback or extra choices)
        if self.training_manager is not None and self.training_manager.engine.pop_manager is not None:
            pop = self.training_manager.engine.pop_manager.population
            pop_gen = int(pop.generation)
            # Take top few genomes safely via copy
            raw_list = list(pop.population.values())
            raw_list.sort(
                key=lambda g: float(g.fitness) if g.fitness is not None else 0.0,
                reverse=True,
            )
            for g in raw_list[:5]:
                fit = float(g.fitness) if g.fitness is not None else 0.0
                is_trained = pop_gen >= 1 and fit > 0.0
                label = "EVOLVING AI" if is_trained else "UNTRAINED / EVOLVING AI"
                key = (int(g.key), pop_gen, label)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                found.append(
                    DemoGenomeCandidate(
                        genome_id=int(g.key),
                        generation=pop_gen,
                        fitness=fit,
                        pipes_passed=0,
                        is_trained=is_trained,
                        source_label=label,
                        origin_detail=f"Active Population (Gen {pop_gen})",
                        genome=copy.deepcopy(g),
                    )
                )

        # Fallback: construct a fresh valid NEAT population genome if everything else is empty
        if not found:
            fresh_pop = neat.Population(self.neat_config, seed=self.training_config.base_seed)
            first_id, first_g = next(iter(fresh_pop.population.items()))
            found.append(
                DemoGenomeCandidate(
                    genome_id=int(first_id),
                    generation=0,
                    fitness=0.0,
                    pipes_passed=0,
                    is_trained=False,
                    source_label="UNTRAINED / EVOLVING AI",
                    origin_detail="Fresh Gen 0 Genome (No trained checkpoint found)",
                    genome=copy.deepcopy(first_g),
                )
            )

        # Sort trained champions first by fitness & pipes passed
        found.sort(
            key=lambda c: (c.is_trained, c.pipes_passed, c.fitness, c.generation),
            reverse=True,
        )
        self.candidates = found
        return self.candidates

    def start_session(self, candidate_index: int | None = None) -> DemoGenomeCandidate:
        """Discover available genomes, build the NEAT network, and reset the demo environment."""
        self.neat_config = load_and_validate_neat_config(
            self.training_config.neat_config_path
        )
        self.discover_candidates()
        if candidate_index is not None:
            self.selected_index = candidate_index % len(self.candidates)
        else:
            self.selected_index = 0

        return self._activate_selected_candidate()

    def _activate_selected_candidate(self) -> DemoGenomeCandidate:
        cand = self.candidates[self.selected_index]
        self.network = NetworkAdapter(
            genome_id=cand.genome_id,
            genome=copy.deepcopy(cand.genome),
            neat_config=self.neat_config,
        )
        self.env.apply_config(self._sim_config_provider())
        self.env.reset(seed=self.seed)

        obs = self.env.get_observation()
        self.last_inputs = tuple(obs)
        outputs = self.network.activate(obs)
        self.last_output = float(outputs[0])
        self.last_decision = (
            "JUMP"
            if self.last_output >= self.training_config.jump_threshold
            else "DO NOTHING"
        )

        if not cand.is_trained:
            self.notice_message = (
                "No trained champion checkpoint found — running untrained Gen 0 genome."
            )
        else:
            self.notice_message = f"Loaded {cand.source_label} #{cand.genome_id} (Gen {cand.generation})."

        return cand

    def replay(self) -> DemoGenomeCandidate:
        """Reset the environment so the currently selected genome plays another attempt."""
        if not self.candidates:
            return self.start_session()
        return self._activate_selected_candidate()

    def switch_genome(self, step: int = 1) -> DemoGenomeCandidate:
        """Refresh candidate list and switch to another available genome."""
        prev_key = (
            (self.current_candidate.genome_id, self.current_candidate.generation)
            if self.current_candidate
            else None
        )
        self.discover_candidates()
        if prev_key is not None:
            for idx, cand in enumerate(self.candidates):
                if (cand.genome_id, cand.generation) == prev_key:
                    self.selected_index = idx
                    break
        self.selected_index = (self.selected_index + step) % len(self.candidates)
        return self._activate_selected_candidate()

    def set_speed(self, speed: float) -> None:
        self.speed_multiplier = max(0.5, float(speed))

    @property
    def current_candidate(self) -> DemoGenomeCandidate | None:
        if not self.candidates or not (0 <= self.selected_index < len(self.candidates)):
            return None
        return self.candidates[self.selected_index]

    def step_once(self) -> StepResult:
        """Advance the independent demo environment by one fixed physics step using NEAT."""
        if self.network is None or self.current_candidate is None:
            self.start_session()
        assert self.network is not None

        if not self.env.is_alive():
            obs = self.env.get_observation()
            return StepResult(
                observation=obs,
                reward=0.0,
                done=True,
                info={
                    "score": self.env.scoring.score,
                    "scored": False,
                    "jumped": False,
                    "collision": self.env.last_collision.source.value,
                },
            )

        obs = self.env.get_observation()
        outputs = self.network.activate(obs)
        out_val = float(outputs[0])
        action = (
            Action.JUMP
            if out_val >= self.training_config.jump_threshold
            else Action.IDLE
        )

        self.last_inputs = tuple(obs)
        self.last_output = out_val
        self.last_decision = "JUMP" if action == Action.JUMP else "DO NOTHING"

        return self.env.step(int(action))

    def get_network_snapshot(self) -> NetworkSnapshot | None:
        return self.network.get_snapshot() if self.network is not None else None

    def get_telemetry(self, paused: bool = False) -> LiveDemoTelemetry:
        cand = self.current_candidate
        if not self.env.is_alive():
            status = "GAME OVER"
        elif paused:
            status = "PAUSED"
        else:
            status = "ACTIVE"

        return LiveDemoTelemetry(
            ai_status=status,
            genome_id=cand.genome_id if cand else None,
            generation=cand.generation if cand else None,
            is_trained=cand.is_trained if cand else False,
            source_label=cand.source_label if cand else "NONE",
            origin_detail=cand.origin_detail if cand else "",
            candidate_index=self.selected_index,
            candidate_count=len(self.candidates),
            score=self.env.scoring.score,
            pipes_passed=self.env.scoring.pipes_passed,
            survival_time=self.env.scoring.survival_time,
            last_inputs=self.last_inputs,
            last_output=self.last_output,
            last_decision=self.last_decision,
            collision_source=self.env.last_collision.source.value,
            speed_multiplier=self.speed_multiplier,
            notice_message=self.notice_message,
        )
