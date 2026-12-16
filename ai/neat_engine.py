"""Core NEAT neuroevolution engine orchestrating generation evaluations and evolution."""

from __future__ import annotations

import logging
import math
from pathlib import Path
import statistics
import time
from typing import Any, Callable

import neat

from ai.champion_manager import ChampionManager
from ai.evolution import (
    EvolutionReporter,
    compute_generation_stats,
    compute_mutation_activity,
    snapshot_population_structure,
)
from ai.genome_controller import GenomeController
from ai.population_manager import PopulationManager
from ai.training_config import TrainingConfig, load_and_validate_neat_config
from ai.training_statistics import (
    FailureRecord,
    GenomeTelemetry,
    TrainingStatisticsStore,
)
from controllers.base_controller import Action
from storage.checkpoint_manager import CheckpointInfo, CheckpointManager
from storage.genome_manager import GenomeManager
from storage.settings_manager import SimulationConfig
from storage.training_history import TrainingHistoryStore

logger = logging.getLogger("neural_playground.neat_engine")


class TrainingInterrupted(Exception):
    """Internal control-flow signal raised when training is stopped mid-generation."""


def _agent_to_telemetry(
    agent: GenomeController,
    generation: int,
    mean_fitness: float,
    include_network: bool = False,
    last_env_state: dict[str, Any] | None = None,
) -> GenomeTelemetry:
    if agent.alive:
        status = "ALIVE"
    elif agent.steps_taken >= agent.max_steps:
        status = "CAP_REACHED"
    else:
        status = "FAILED"

    decision = "JUMP" if agent.last_action == int(Action.JUMP) else "DO NOTHING"
    return GenomeTelemetry(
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
        vs_avg_delta=agent.fitness - mean_fitness,
        is_live_activation=agent.alive,
        network_snapshot=agent.get_network_snapshot() if include_network else None,
        last_env_state=last_env_state,
    )


class NeatEngine:
    """Executes genuine NEAT-Python generations over independent FlappyEnvironment instances."""

    def __init__(
        self,
        training_config: TrainingConfig | None = None,
        sim_config: SimulationConfig | None = None,
        stats_store: TrainingStatisticsStore | None = None,
    ) -> None:
        self.training_config = training_config or TrainingConfig()
        self.training_config.validate()
        self.sim_config = sim_config or SimulationConfig()
        self.stats_store = stats_store or TrainingStatisticsStore()

        self.neat_config: neat.Config = load_and_validate_neat_config(
            self.training_config.neat_config_path
        )
        self.checkpoint_manager = CheckpointManager(self.training_config.checkpoint_dir)
        self.genome_manager = GenomeManager(self.training_config.champion_dir)
        self.champion_manager = ChampionManager(self.genome_manager)
        self.history_store = TrainingHistoryStore(self.training_config.history_path)

        self.reporter = EvolutionReporter()
        self.pop_manager: PopulationManager | None = None
        self._init_fresh_population(clear_history=False)

    def _init_fresh_population(self, clear_history: bool) -> None:
        self.neat_config = load_and_validate_neat_config(self.training_config.neat_config_path)
        self.reporter = EvolutionReporter()
        self.pop_manager = PopulationManager(
            self.neat_config,
            seed=self.training_config.base_seed,
        )
        self.pop_manager.population.add_reporter(self.reporter)
        self.champion_manager.reset()
        if clear_history:
            self.history_store.clear(base_seed=self.training_config.base_seed)
            self.stats_store.reset_all("Fresh NEAT population initialized.")
        else:
            self.history_store.load()
        self.stats_store.add_evolution_event(
            "INIT",
            f"Population initialized: {len(self.pop_manager.population.population)} untrained genomes (5 inputs -> 1 output).",
        )

    def reset_population(self) -> None:
        """Reset NEAT population, champion state, and training history cleanly."""
        self._init_fresh_population(clear_history=True)
        logger.info("NEAT population reset to Generation 0.")

    def restore_checkpoint(self, checkpoint_path: str | Path) -> CheckpointInfo:
        """Load and validate a saved NEAT population checkpoint."""
        self.neat_config = load_and_validate_neat_config(self.training_config.neat_config_path)
        restored_pop, meta = self.checkpoint_manager.load_checkpoint(
            checkpoint_path,
            expected_config=self.neat_config,
        )
        self.reporter = EvolutionReporter()
        restored_pop.add_reporter(self.reporter)
        self.pop_manager = PopulationManager.from_existing_population(
            restored_pop,
            seed=self.training_config.base_seed,
        )
        if "base_seed" in meta and meta["base_seed"] is not None:
            self.training_config.base_seed = int(meta["base_seed"])

        self.history_store.load()
        self.stats_store.load_history(self.history_store.generations)
        self.stats_store.update_live_progress(
            generation=restored_pop.generation,
            population_size=len(restored_pop.population),
            evaluated_genomes=0,
            living_agents=len(restored_pop.population),
            preview_state=None,
            preview_network=None,
        )

        info = CheckpointInfo(
            path=Path(checkpoint_path),
            generation=int(restored_pop.generation),
            timestamp=str(meta.get("timestamp", "")),
            champion_fitness=float(meta.get("champion_fitness", 0.0)),
            pop_size=len(restored_pop.population),
            base_seed=self.training_config.base_seed,
        )
        logger.info("Restored checkpoint %s at generation %d.", info.path.name, info.generation)
        return info

    def save_checkpoint(self) -> Path:
        """Save the current NEAT population checkpoint immediately."""
        if self.pop_manager is None:
            raise RuntimeError("No active NEAT population to checkpoint.")
        path = self.checkpoint_manager.save_checkpoint(
            self.pop_manager.population,
            metadata={
                "base_seed": self.training_config.base_seed,
                "champion_pipes": (
                    self.champion_manager.best_record.pipes_passed
                    if self.champion_manager.best_record
                    else 0
                ),
            },
        )
        logger.info("Saved checkpoint %s.", path.name)
        return path

    def run_generation(
        self,
        wait_if_paused: Callable[[], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
        get_speed: Callable[[], float] | None = None,
        sim_config: SimulationConfig | None = None,
    ) -> tuple[bool, str]:
        """Execute exactly one NEAT generation (evaluate all genomes -> evolve -> record stats)."""
        if self.pop_manager is None:
            self._init_fresh_population(clear_history=False)
        assert self.pop_manager is not None

        if sim_config is not None:
            self.sim_config = sim_config

        pop = self.pop_manager.population
        current_gen = int(pop.generation)
        gen_start = time.perf_counter()
        evaluated_agents: list[GenomeController] = []

        # Snapshot parent topologies before NEAT mutates/reproduces this generation
        pre_repro_snapshot = snapshot_population_structure(pop.population)

        def evaluate_genomes(genomes, config) -> None:
            nonlocal evaluated_agents
            agents = self.pop_manager.spawn_generation_agents(
                genomes=genomes,
                neat_config=config,
                sim_config=self.sim_config,
                training_config=self.training_config,
                generation=current_gen,
            )
            evaluated_agents = agents
            agent_by_id = {a.genome_id: a for a in agents}
            total = len(agents)
            living = [a for a in agents]
            dead_env_states: dict[int, dict[str, Any]] = {}
            step_tick = 0
            sticky_leader = agents[0] if agents else None
            last_ui_push = time.perf_counter()
            last_gil_yield = last_ui_push

            def _pick_viewed_agent() -> GenomeController | None:
                sel_id = self.stats_store.get_selected_genome_id()
                if sel_id is not None and sel_id in agent_by_id:
                    return agent_by_id[sel_id]
                return sticky_leader

            def _build_preview_and_roster(viewed: GenomeController | None, living_list: list[GenomeController]):
                mean_fit = statistics.fmean(a.fitness for a in agents) if agents else 0.0
                if viewed is not None:
                    state_dict = (
                        viewed.env.get_state()
                        if viewed.alive
                        else dict(dead_env_states.get(viewed.genome_id) or viewed.env.get_state())
                    )
                    flock = []
                    for peer in living_list[:12]:
                        if peer is viewed:
                            continue
                        flock.append(
                            (
                                peer.env.bird.x,
                                peer.env.bird.y,
                                peer.env.bird.rotation,
                                peer.env.bird.radius,
                            )
                        )
                    state_dict["flock"] = flock
                    p_net = viewed.get_network_snapshot()
                    sel_tel = _agent_to_telemetry(
                        viewed,
                        current_gen,
                        mean_fit,
                        include_network=True,
                        last_env_state=state_dict,
                    )
                else:
                    state_dict, p_net, sel_tel = None, None, None

                # Full sorted roster so every genome slot in the population strip is addressable
                ordered = sorted(
                    agents,
                    key=lambda a: (a.alive, a.fitness, -a.genome_id),
                    reverse=True,
                )
                roster = tuple(
                    _agent_to_telemetry(
                        a,
                        current_gen,
                        mean_fit,
                        include_network=False,
                        last_env_state=dead_env_states.get(a.genome_id),
                    )
                    for a in ordered
                )
                return state_dict, p_net, roster, sel_tel

            p_state, p_net, roster, sel_tel = _build_preview_and_roster(_pick_viewed_agent(), living)
            self.stats_store.update_live_progress(
                generation=current_gen,
                population_size=total,
                evaluated_genomes=0,
                living_agents=total,
                preview_state=p_state,
                preview_network=p_net,
                genome_roster=roster,
                selected_genome=sel_tel,
            )

            while living:
                if should_stop is not None and should_stop():
                    raise TrainingInterrupted("Stop requested during generation evaluation.")
                if wait_if_paused is not None:
                    wait_if_paused()
                if should_stop is not None and should_stop():
                    raise TrainingInterrupted("Stop requested after pause.")

                tick_start = time.perf_counter()
                next_living: list[GenomeController] = []
                newly_dead: list[GenomeController] = []
                for agent in living:
                    if agent.step_once():
                        next_living.append(agent)
                    else:
                        newly_dead.append(agent)
                living = next_living
                step_tick += 1

                # Record real failure post-mortems cleanly when agents die
                if newly_dead:
                    running_mean = statistics.fmean(a.fitness for a in agents) if agents else 0.0
                    for dead in newly_dead:
                        dead_env_states[dead.genome_id] = dead.env.get_state()
                        reason = dead.env.last_collision.source.value
                        if reason != "NONE":
                            above = dead.fitness >= running_mean
                            comp = "above" if above else "below"
                            summary = (
                                f"Genome #{dead.genome_id} (Gen {current_gen + 1}) — {reason} — "
                                f"Fit {dead.fitness:.2f} ({comp} avg {running_mean:.2f}), "
                                f"Pipes {dead.pipes_passed}"
                            )
                            self.stats_store.record_failure(
                                FailureRecord(
                                    genome_id=dead.genome_id,
                                    generation=current_gen,
                                    fitness=dead.fitness,
                                    survival_time=dead.survival_time,
                                    pipes_passed=dead.pipes_passed,
                                    failure_reason=reason,
                                    above_avg=above,
                                    summary_text=summary,
                                )
                            )

                # Sticky leader stays locked until death so preview never jumps erratically
                if sticky_leader is None or not sticky_leader.alive:
                    if living:
                        sticky_leader = max(living, key=lambda a: a.fitness)
                    elif agents:
                        sticky_leader = max(agents, key=lambda a: a.fitness)

                now = time.perf_counter()
                speed = get_speed() if get_speed is not None else self.training_config.training_speed
                if not living or (now - last_ui_push) >= 0.02:
                    last_ui_push = now
                    p_state, p_net, roster, sel_tel = _build_preview_and_roster(
                        _pick_viewed_agent(),
                        living,
                    )
                    self.stats_store.update_live_progress(
                        generation=current_gen,
                        population_size=total,
                        evaluated_genomes=total - len(living),
                        living_agents=len(living),
                        preview_state=p_state,
                        preview_network=p_net,
                        genome_roster=roster,
                        selected_genome=sel_tel,
                    )

                # Interruptible speed pacing so pause/stop respond within ~10ms
                if speed > 0.0:
                    target_dt = self.sim_config.fixed_dt / max(0.25, speed)
                    while True:
                        if should_stop is not None and should_stop():
                            raise TrainingInterrupted("Stop requested during sleep.")
                        if wait_if_paused is not None:
                            wait_if_paused()
                        remaining = target_dt - (time.perf_counter() - tick_start)
                        if remaining <= 0.0005:
                            break
                        time.sleep(min(0.01, remaining))
                elif (now - last_gil_yield) >= 0.015:
                    time.sleep(0.002)
                    last_gil_yield = time.perf_counter()

            # Assign validated fitness values back onto NEAT genome objects
            for agent in agents:
                fit = float(agent.fitness_tracker.finalize())
                if not math.isfinite(fit):
                    raise ValueError(
                        f"Invalid non-finite fitness {fit!r} for genome {agent.genome_id}"
                    )
                agent.genome.fitness = fit

        # Execute one NEAT generation (evaluation + selection + crossover + mutation + speciation)
        pop.run(evaluate_genomes, n=1)

        gen_duration = time.perf_counter() - gen_start
        stats = compute_generation_stats(
            generation=current_gen,
            agents=evaluated_agents,
            species_details=self.reporter.last_species_details,
            duration_seconds=gen_duration,
        )

        # Measure real parent->offspring structural & weight mutations produced by reproduction
        ancestors = getattr(pop.reproduction, "ancestors", {})
        mutation_summary = compute_mutation_activity(
            prev_snapshot=pre_repro_snapshot,
            new_population=pop.population,
            ancestors=ancestors,
        )

        new_champ = False
        if evaluated_agents:
            gen_best = max(evaluated_agents, key=lambda a: (a.fitness, a.pipes_passed))
            new_champ = self.champion_manager.update_from_agent(
                gen_best, generation=current_gen, save=True
            )

        champ = self.champion_manager.best_record
        self.stats_store.record_generation(
            stats=stats,
            champion_id=champ.genome_id if champ else stats.champion_genome_id,
            champion_fitness=champ.fitness if champ else stats.best_fitness,
            champion_pipes=champ.pipes_passed if champ else stats.best_pipes_passed,
            champion_generation=champ.generation if champ else current_gen,
            mutation_summary=mutation_summary,
        )
        self.history_store.append_generation(
            stats.to_dict(),
            base_seed=self.training_config.base_seed,
        )

        # Emit real chronological evolution events from this NEAT step
        self.stats_store.add_evolution_event(
            "EVAL",
            f"Gen {current_gen + 1} evaluated {stats.evaluated_count} genomes | "
            f"Best {stats.best_fitness:.2f} (#{stats.champion_genome_id}), Avg {stats.avg_fitness:.2f}, Pipes {stats.best_pipes_passed}",
        )
        size_str = ", ".join(str(s.size) for s in stats.species_details[:5])
        self.stats_store.add_evolution_event(
            "SPECIES",
            f"Species updated: {stats.species_count} active"
            + (f" (sizes: {size_str})" if size_str else ""),
        )
        self.stats_store.add_evolution_event(
            "MUTATION",
            f"Selected & evolved {mutation_summary.offspring_count} offspring: "
            f"+{mutation_summary.nodes_added_total}N +{mutation_summary.connections_added_total}C "
            f"{mutation_summary.connections_toggled_total}T {mutation_summary.weights_mutated_total}Δw",
        )
        if mutation_summary.sample_details:
            self.stats_store.add_evolution_event(
                "MUTATION",
                f"Offspring {mutation_summary.sample_details[0].summary_text}",
            )
        if new_champ and champ is not None:
            self.stats_store.add_evolution_event(
                "CHAMPION",
                f"New Champion #{champ.genome_id} (Gen {champ.generation + 1}): "
                f"Fit {champ.fitness:.2f}, Pipes {champ.pipes_passed}",
            )
        if not self.reporter.extinct and not self.reporter.found_solution:
            self.stats_store.add_evolution_event(
                "GEN",
                f"Gen {current_gen + 2} initialized ({len(pop.population)} genomes)",
            )

        logger.info(
            "Generation %d complete: best=%.2f avg=%.2f pipes=%d species=%d evals/s=%.1f",
            current_gen,
            stats.best_fitness,
            stats.avg_fitness,
            stats.best_pipes_passed,
            stats.species_count,
            stats.evaluations_per_sec,
        )

        interval = self.training_config.checkpoint_interval
        if (current_gen + 1) % interval == 0:
            self.save_checkpoint()

        if self.reporter.found_solution:
            self.save_checkpoint()
            return True, f"Fitness threshold ({self.neat_config.fitness_threshold}) reached!"
        if self.reporter.extinct:
            return True, "All species went extinct."

        return False, ""
