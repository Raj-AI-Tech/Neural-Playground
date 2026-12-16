"""Tests for NEAT checkpoint save/load, validation, champion genomes, and history."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai.neat_engine import NeatEngine
from ai.training_config import TrainingConfig
from storage.checkpoint_manager import CheckpointError
from storage.genome_manager import GenomeStorageError
from storage.training_history import TrainingHistoryStore


def _small_config(tmp_path: Path, pop_size: int = 16, num_inputs: int = 5) -> Path:
    src = Path(__file__).resolve().parent.parent / "config" / "neat_config.txt"
    text = src.read_text(encoding="utf-8").replace(
        "pop_size               = 100",
        f"pop_size               = {pop_size}",
    )
    if num_inputs != 5:
        text = text.replace("num_inputs              = 5", f"num_inputs              = {num_inputs}")
    out = tmp_path / f"neat_{pop_size}_{num_inputs}.txt"
    out.write_text(text, encoding="utf-8")
    return out


def test_checkpoint_save_restore_and_resume_evolution(tmp_path: Path) -> None:
    cfg_path = _small_config(tmp_path, pop_size=16)
    t_cfg = TrainingConfig(
        neat_config_path=cfg_path,
        max_steps_per_episode=800,
        checkpoint_interval=2,
        checkpoint_dir=tmp_path / "ckpts",
        champion_dir=tmp_path / "champs",
        history_path=tmp_path / "history.json",
    )
    engine = NeatEngine(training_config=t_cfg)
    engine.run_generation()
    engine.run_generation()  # Auto-saves checkpoint at gen 2

    ckpts = engine.checkpoint_manager.list_checkpoints()
    assert len(ckpts) >= 1
    latest = ckpts[0]
    assert latest.generation == 2

    # Restore into a brand-new engine and continue evolving
    engine2 = NeatEngine(training_config=t_cfg)
    info = engine2.restore_checkpoint(latest.path)
    assert info.generation == 2
    assert engine2.pop_manager is not None
    assert engine2.pop_manager.population.generation == 2

    engine2.run_generation()
    assert engine2.pop_manager.population.generation == 3

    # Verify champion genome saved separately and loads cleanly
    champs = engine.genome_manager.list_champions()
    assert len(champs) >= 1
    loaded_genome, meta = engine.genome_manager.load_genome(
        t_cfg.champion_dir / "champion_latest.pkl"
    )
    assert hasattr(loaded_genome, "connections")
    assert meta["fitness"] >= 0.0


def test_checkpoint_errors_on_missing_corrupt_and_incompatible(tmp_path: Path) -> None:
    cfg_path = _small_config(tmp_path, pop_size=16)
    t_cfg = TrainingConfig(
        neat_config_path=cfg_path,
        checkpoint_dir=tmp_path / "ckpts",
        champion_dir=tmp_path / "champs",
        history_path=tmp_path / "history.json",
    )
    engine = NeatEngine(training_config=t_cfg)

    with pytest.raises(CheckpointError, match="not found"):
        engine.restore_checkpoint(tmp_path / "ckpts" / "missing")

    corrupt = tmp_path / "ckpts" / "neat-checkpoint-9"
    corrupt.parent.mkdir(parents=True, exist_ok=True)
    corrupt.write_bytes(b"corrupted gzip bytes")
    with pytest.raises(CheckpointError, match="Corrupted"):
        engine.restore_checkpoint(corrupt)

    # Test metadata incompatibility check
    ckpt = engine.save_checkpoint()
    meta_file = ckpt.with_name(f"{ckpt.name}.meta.json")
    meta_text = meta_file.read_text(encoding="utf-8").replace('"num_inputs": 5', '"num_inputs": 7')
    meta_file.write_text(meta_text, encoding="utf-8")
    with pytest.raises(CheckpointError, match="Incompatible checkpoint"):
        engine.restore_checkpoint(ckpt)

    with pytest.raises(GenomeStorageError, match="not found"):
        engine.genome_manager.load_genome(tmp_path / "champs" / "none.pkl")


def test_training_history_recovers_from_corrupt_json(tmp_path: Path) -> None:
    h_path = tmp_path / "training_history.json"
    h_path.write_text("{bad json", encoding="utf-8")
    store = TrainingHistoryStore(h_path)
    assert store.generations == []
    assert store.append_generation({"generation": 0, "best_fitness": 12.5}) is True
    assert len(TrainingHistoryStore(h_path).generations) == 1
