"""Champion and individual genome persistence."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
from typing import Any

import neat


class GenomeStorageError(RuntimeError):
    """Raised when saving or loading a genome fails."""


class GenomeManager:
    """Saves and loads individual NEAT genomes alongside readable metadata."""

    def __init__(self, champion_dir: str | Path | None = None) -> None:
        if champion_dir is None:
            champion_dir = Path(__file__).resolve().parent.parent / "data" / "champions"
        self.champion_dir = Path(champion_dir)

    def save_genome(
        self,
        genome: neat.DefaultGenome,
        generation: int,
        fitness: float,
        pipes_passed: int = 0,
        filename: str | None = None,
    ) -> Path:
        """Atomically save a genome pickle and companion JSON metadata."""
        if genome is None:
            raise GenomeStorageError("Cannot save None genome.")
        self.champion_dir.mkdir(parents=True, exist_ok=True)
        stem = filename or f"champion_gen_{int(generation):04d}_id_{int(genome.key)}"
        pkl_path = self.champion_dir / f"{stem}.pkl"
        tmp_pkl = pkl_path.with_suffix(".pkl.tmp")
        tmp_pkl.write_bytes(pickle.dumps(genome, protocol=pickle.HIGHEST_PROTOCOL))
        tmp_pkl.replace(pkl_path)

        enabled_conns = sum(1 for cg in genome.connections.values() if cg.enabled)
        meta = {
            "genome_id": int(genome.key),
            "generation": int(generation),
            "fitness": float(fitness),
            "pipes_passed": int(pipes_passed),
            "total_nodes": len(genome.nodes),
            "total_connections": len(genome.connections),
            "enabled_connections": enabled_conns,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "file": pkl_path.name,
        }
        meta_path = self.champion_dir / f"{stem}.meta.json"
        tmp_meta = meta_path.with_suffix(".json.tmp")
        tmp_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        tmp_meta.replace(meta_path)
        return pkl_path

    def load_genome(self, path: str | Path) -> tuple[neat.DefaultGenome, dict[str, Any]]:
        """Load a saved genome and validate its structure."""
        target = Path(path)
        if not target.exists():
            raise GenomeStorageError(f"Genome file not found: '{target}'.")

        try:
            genome = pickle.loads(target.read_bytes())
        except Exception as exc:
            raise GenomeStorageError(f"Corrupted genome file '{target}': {exc}") from exc

        if not hasattr(genome, "nodes") or not hasattr(genome, "connections"):
            raise GenomeStorageError(f"Invalid genome object in '{target}'.")

        meta: dict[str, Any] = {}
        meta_path = target.with_suffix(".meta.json")
        if meta_path.exists():
            try:
                loaded = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    meta = loaded
            except (OSError, json.JSONDecodeError):
                meta = {}
        return genome, meta

    def list_champions(self) -> list[dict[str, Any]]:
        """Return saved champion metadata entries sorted by fitness descending."""
        if not self.champion_dir.exists():
            return []
        entries: list[dict[str, Any]] = []
        for meta_file in self.champion_dir.glob("*.meta.json"):
            try:
                data = json.loads(meta_file.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    entries.append(data)
            except (OSError, json.JSONDecodeError):
                continue
        entries.sort(key=lambda d: float(d.get("fitness", 0.0)), reverse=True)
        return entries
