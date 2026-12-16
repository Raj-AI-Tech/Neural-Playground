"""Tests for population evaluation isolation, NEAT speciation, and multi-generation evolution."""

from __future__ import annotations

from pathlib import Path

from ai.neat_engine import NeatEngine
from ai.population_manager import PopulationManager
from ai.training_config import TrainingConfig, load_and_validate_neat_config
from storage.settings_manager import SimulationConfig


def _write_small_neat_config(dest: Path, pop_size: int = 20) -> Path:
    src = Path(__file__).resolve().parent.parent / "config" / "neat_config.txt"
    text = src.read_text(encoding="utf-8").replace(
        "pop_size               = 100",
        f"pop_size               = {pop_size}",
    )
    dest.write_text(text, encoding="utf-8")
    return dest


def test_population_agents_have_independent_environments(tmp_path: Path) -> None:
    cfg_path = _write_small_neat_config(tmp_path / "neat.txt", pop_size=12)
    neat_cfg = load_and_validate_neat_config(cfg_path)
    pm = PopulationManager(neat_cfg, seed=42)

    agents = PopulationManager.spawn_generation_agents(
        genomes=list(pm.population.population.items()),
        neat_config=neat_cfg,
        sim_config=SimulationConfig(),
        training_config=TrainingConfig(neat_config_path=cfg_path),
        generation=0,
    )

    assert len(agents) == 12
    # Stepping agent 0 must not move agent 1
    y1_before = agents[1].env.bird.y
    agents[0].env.step(1)
    assert agents[1].env.bird.y == y1_before
    assert agents[0].env is not agents[1].env


def test_neat_evolves_generations_and_tracks_species(tmp_path: Path) -> None:
    cfg_path = _write_small_neat_config(tmp_path / "neat.txt", pop_size=24)
    t_cfg = TrainingConfig(
        neat_config_path=cfg_path,
        max_steps_per_episode=1200,
        checkpoint_interval=2,
        checkpoint_dir=tmp_path / "ckpts",
        champion_dir=tmp_path / "champs",
        history_path=tmp_path / "history.json",
    )
    engine = NeatEngine(training_config=t_cfg)

    for expected_gen in range(3):
        finished, _ = engine.run_generation()
        assert finished is False
        assert engine.pop_manager is not None
        assert engine.pop_manager.population.generation == expected_gen + 1

    snap = engine.stats_store.snapshot()
    assert snap.generations_completed == 3
    assert snap.species_count >= 1
    assert snap.champion_id is not None
    assert len(snap.history) == 3
    assert all(h["population_size"] == 24 for h in snap.history)
