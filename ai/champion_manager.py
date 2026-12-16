"""All-time champion genome tracking and persistence coordination."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import neat

from ai.genome_controller import GenomeController
from storage.genome_manager import GenomeManager


@dataclass(frozen=True)
class ChampionRecord:
    """Summary metadata for the best genome achieved across training."""

    genome_id: int
    generation: int
    fitness: float
    pipes_passed: int
    survival_time: float
    total_nodes: int
    enabled_connections: int


class ChampionManager:
    """Tracks the best genome discovered so far and persists champion artifacts."""

    def __init__(self, genome_manager: GenomeManager) -> None:
        self.genome_manager = genome_manager
        self.best_record: ChampionRecord | None = None
        self.best_genome: neat.DefaultGenome | None = None

    def reset(self) -> None:
        self.best_record = None
        self.best_genome = None

    def update_from_agent(self, agent: GenomeController, generation: int, save: bool = True) -> bool:
        """Update champion if agent surpasses the current best fitness. Returns True if updated."""
        if self.best_record is not None and agent.fitness <= self.best_record.fitness:
            return False

        genome_copy = copy.deepcopy(agent.genome)
        genome_copy.fitness = float(agent.fitness)
        enabled_conns = sum(1 for cg in genome_copy.connections.values() if cg.enabled)

        self.best_genome = genome_copy
        self.best_record = ChampionRecord(
            genome_id=int(agent.genome_id),
            generation=int(generation),
            fitness=float(agent.fitness),
            pipes_passed=int(agent.pipes_passed),
            survival_time=float(agent.survival_time),
            total_nodes=len(genome_copy.nodes),
            enabled_connections=enabled_conns,
        )

        if save:
            self.genome_manager.save_genome(
                genome_copy,
                generation=generation,
                fitness=agent.fitness,
                pipes_passed=agent.pipes_passed,
                filename="champion_latest",
            )
            self.genome_manager.save_genome(
                genome_copy,
                generation=generation,
                fitness=agent.fitness,
                pipes_passed=agent.pipes_passed,
            )
        return True
