"""NEAT evolution statistics, parent-offspring mutation diffing, and species tracking."""

from __future__ import annotations

from dataclasses import dataclass
import statistics
from typing import Any

import neat

from ai.genome_controller import GenomeController


@dataclass(frozen=True)
class SpeciesSummary:
    """Read-only summary of a single NEAT species in a generation."""

    species_id: int
    size: int
    fitness: float
    adjusted_fitness: float


@dataclass(frozen=True)
class OffspringMutationDetail:
    """Real parent-to-offspring structural and weight changes for one evolved child."""

    child_id: int
    parent1_id: int
    parent2_id: int
    added_nodes: tuple[int, ...]
    added_connections: tuple[tuple[int, int, float], ...]
    toggled_connections: tuple[tuple[int, int, bool, bool], ...]  # (in, out, old_en, new_en)
    weight_mutations: tuple[tuple[int, int, float, float], ...]  # (in, out, old_w, new_w)
    summary_text: str


@dataclass(frozen=True)
class MutationActivitySummary:
    """Actual structural and weight changes observed across a reproduction step."""

    offspring_count: int
    nodes_added_total: int
    connections_added_total: int
    connections_toggled_total: int
    weights_mutated_total: int
    mean_abs_weight_delta: float
    sample_diff_text: str
    sample_details: tuple[OffspringMutationDetail, ...] = ()


@dataclass(frozen=True)
class GenerationStats:
    """Complete evolutionary metrics recorded at the end of a generation."""

    generation: int
    best_fitness: float
    avg_fitness: float
    median_fitness: float
    worst_fitness: float
    best_pipes_passed: int
    avg_pipes_passed: float
    species_count: int
    species_details: tuple[SpeciesSummary, ...]
    population_size: int
    evaluated_count: int
    cap_reached_count: int
    champion_genome_id: int
    champion_survival_time: float
    duration_seconds: float
    evaluations_per_sec: float

    def to_dict(self) -> dict[str, Any]:
        """Convert generation stats to a JSON-serializable dictionary."""
        return {
            "generation": self.generation,
            "best_fitness": round(self.best_fitness, 4),
            "avg_fitness": round(self.avg_fitness, 4),
            "median_fitness": round(self.median_fitness, 4),
            "worst_fitness": round(self.worst_fitness, 4),
            "best_pipes_passed": self.best_pipes_passed,
            "avg_pipes_passed": round(self.avg_pipes_passed, 4),
            "species_count": self.species_count,
            "population_size": self.population_size,
            "evaluated_count": self.evaluated_count,
            "cap_reached_count": self.cap_reached_count,
            "champion_genome_id": self.champion_genome_id,
            "champion_survival_time": round(self.champion_survival_time, 4),
            "duration_seconds": round(self.duration_seconds, 4),
            "evaluations_per_sec": round(self.evaluations_per_sec, 2),
        }


class EvolutionReporter(neat.reporting.BaseReporter):
    """NEAT-Python reporter capturing genuine post-evaluation species and termination events."""

    def __init__(self) -> None:
        self.found_solution: bool = False
        self.extinct: bool = False
        self.last_species_details: tuple[SpeciesSummary, ...] = ()
        self.last_best_genome_id: int | None = None

    def start_generation(self, generation: int) -> None:
        self.found_solution = False
        self.extinct = False

    def post_evaluate(self, config, population, species, best_genome) -> None:
        self.last_best_genome_id = int(best_genome.key) if best_genome is not None else None
        summaries: list[SpeciesSummary] = []
        for sid, sp in sorted(species.species.items()):
            member_fits = [
                float(m.fitness)
                for m in sp.members.values()
                if m.fitness is not None
            ]
            sp_fit = max(member_fits) if member_fits else 0.0
            adj_fit = float(sp.adjusted_fitness) if sp.adjusted_fitness is not None else 0.0
            summaries.append(
                SpeciesSummary(
                    species_id=int(sid),
                    size=len(sp.members),
                    fitness=sp_fit,
                    adjusted_fitness=adj_fit,
                )
            )
        self.last_species_details = tuple(summaries)

    def found_solution(self, config, generation, best) -> None:
        self.found_solution = True

    def complete_extinction(self) -> None:
        self.extinct = True


def snapshot_population_structure(
    population: dict[int, neat.DefaultGenome],
) -> dict[int, tuple[set[int], dict[tuple[int, int], tuple[float, bool]]]]:
    """Capture lightweight node and connection signatures prior to reproduction."""
    snap: dict[int, tuple[set[int], dict[tuple[int, int], tuple[float, bool]]]] = {}
    for gid, genome in population.items():
        nodes = set(genome.nodes.keys())
        conns = {
            tuple(cg.key): (float(cg.weight), bool(cg.enabled))
            for cg in genome.connections.values()
        }
        snap[int(gid)] = (nodes, conns)
    return snap


def compute_mutation_activity(
    prev_snapshot: dict[int, tuple[set[int], dict[tuple[int, int], tuple[float, bool]]]],
    new_population: dict[int, neat.DefaultGenome],
    ancestors: dict[int, tuple[int, int]],
) -> MutationActivitySummary:
    """Measure actual structural and weight mutations between parents and evolved offspring."""
    offspring_count = 0
    nodes_added_total = 0
    conns_added_total = 0
    conns_toggled_total = 0
    weights_mutated_total = 0
    weight_deltas: list[float] = []
    details: list[OffspringMutationDetail] = []
    sample_diff_text = "Elites preserved; awaiting structural mutation."

    for gid, child in new_population.items():
        parent_ids = ancestors.get(gid)
        if not parent_ids or len(parent_ids) < 2:
            continue
        p1_id, p2_id = parent_ids[0], parent_ids[1]
        if p1_id not in prev_snapshot:
            continue

        offspring_count += 1
        p1_nodes, p1_conns = prev_snapshot[p1_id]
        p2_nodes, p2_conns = prev_snapshot.get(p2_id, (set(), {}))
        parent_nodes = p1_nodes | p2_nodes
        parent_conn_keys = set(p1_conns.keys()) | set(p2_conns.keys())

        added_nodes = tuple(sorted(int(n) for n in (set(child.nodes.keys()) - parent_nodes)))
        child_conns = child.connections
        added_conns = tuple(
            (int(ck[0]), int(ck[1]), float(child_conns[ck].weight))
            for ck in sorted(set(child_conns.keys()) - parent_conn_keys)
        )

        toggled_list: list[tuple[int, int, bool, bool]] = []
        w_muts: list[tuple[int, int, float, float]] = []
        child_w_deltas: list[float] = []

        for ckey, cg in child_conns.items():
            if ckey not in parent_conn_keys:
                continue
            c1 = p1_conns.get(ckey)
            c2 = p2_conns.get(ckey)
            new_w = float(cg.weight)
            new_en = bool(cg.enabled)

            # A weight truly mutated if it matches neither parent's weight
            w_candidates = [c[0] for c in (c1, c2) if c is not None]
            if w_candidates and all(abs(new_w - pw) > 1e-6 for pw in w_candidates):
                ref_w = min(w_candidates, key=lambda pw: abs(new_w - pw))
                dw = abs(new_w - ref_w)
                child_w_deltas.append(dw)
                w_muts.append((int(ckey[0]), int(ckey[1]), ref_w, new_w))

            en_candidates = [c[1] for c in (c1, c2) if c is not None]
            if en_candidates and all(new_en != pen for pen in en_candidates):
                toggled_list.append((int(ckey[0]), int(ckey[1]), en_candidates[0], new_en))

        nodes_added_total += len(added_nodes)
        conns_added_total += len(added_conns)
        conns_toggled_total += len(toggled_list)
        weights_mutated_total += len(w_muts)
        weight_deltas.extend(child_w_deltas)

        has_change = bool(added_nodes or added_conns or toggled_list or w_muts)
        if has_change and len(details) < 8:
            mean_dw = statistics.fmean(child_w_deltas) if child_w_deltas else 0.0
            summary = (
                f"#{gid} <- (#{p1_id}, #{p2_id}): "
                f"+{len(added_nodes)}N +{len(added_conns)}C {len(toggled_list)}T "
                f"{len(w_muts)}Δw (avg={mean_dw:.3f})"
            )
            details.append(
                OffspringMutationDetail(
                    child_id=int(gid),
                    parent1_id=int(p1_id),
                    parent2_id=int(p2_id),
                    added_nodes=added_nodes,
                    added_connections=added_conns,
                    toggled_connections=tuple(toggled_list),
                    weight_mutations=tuple(w_muts[:6]),
                    summary_text=summary,
                )
            )
            if added_nodes or added_conns or sample_diff_text.startswith("Elites"):
                sample_diff_text = summary

    mean_abs_w = statistics.fmean(weight_deltas) if weight_deltas else 0.0
    return MutationActivitySummary(
        offspring_count=offspring_count,
        nodes_added_total=nodes_added_total,
        connections_added_total=conns_added_total,
        connections_toggled_total=conns_toggled_total,
        weights_mutated_total=weights_mutated_total,
        mean_abs_weight_delta=mean_abs_w,
        sample_diff_text=sample_diff_text,
        sample_details=tuple(details),
    )


def compute_generation_stats(
    generation: int,
    agents: list[GenomeController],
    species_details: tuple[SpeciesSummary, ...],
    duration_seconds: float,
) -> GenerationStats:
    """Compute genuine statistical summaries from evaluated generation agents."""
    if not agents:
        return GenerationStats(
            generation=generation,
            best_fitness=0.0,
            avg_fitness=0.0,
            median_fitness=0.0,
            worst_fitness=0.0,
            best_pipes_passed=0,
            avg_pipes_passed=0.0,
            species_count=len(species_details),
            species_details=species_details,
            population_size=0,
            evaluated_count=0,
            cap_reached_count=0,
            champion_genome_id=-1,
            champion_survival_time=0.0,
            duration_seconds=max(0.0, duration_seconds),
            evaluations_per_sec=0.0,
        )

    fitnesses = [a.fitness for a in agents]
    pipes = [a.pipes_passed for a in agents]
    cap_count = sum(1 for a in agents if a.steps_taken >= a.max_steps)
    best_agent = max(agents, key=lambda a: (a.fitness, a.pipes_passed, -a.genome_id))

    clean_dur = max(1e-6, float(duration_seconds))
    return GenerationStats(
        generation=int(generation),
        best_fitness=max(fitnesses),
        avg_fitness=statistics.fmean(fitnesses),
        median_fitness=statistics.median(fitnesses),
        worst_fitness=min(fitnesses),
        best_pipes_passed=max(pipes),
        avg_pipes_passed=statistics.fmean(pipes),
        species_count=len(species_details),
        species_details=species_details,
        population_size=len(agents),
        evaluated_count=len(agents),
        cap_reached_count=cap_count,
        champion_genome_id=best_agent.genome_id,
        champion_survival_time=best_agent.survival_time,
        duration_seconds=duration_seconds,
        evaluations_per_sec=len(agents) / clean_dur,
    )
