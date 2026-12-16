"""Safe NEAT-Python population checkpoint persistence, discovery, and validation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import pickle
import random
from typing import Any

import neat


class CheckpointError(RuntimeError):
    """Raised when a checkpoint is missing, corrupted, or incompatible."""


@dataclass(frozen=True)
class CheckpointInfo:
    """Metadata describing a saved NEAT population checkpoint."""

    path: Path
    generation: int
    timestamp: str
    champion_fitness: float
    pop_size: int
    base_seed: int | None = None


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_bytes(payload)
    tmp.replace(target)


def _atomic_write_text(target: Path, text: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(target)


class CheckpointManager:
    """Saves, discovers, validates, and restores full NEAT population checkpoints."""

    PREFIX = "neat-checkpoint-"

    def __init__(self, checkpoint_dir: str | Path | None = None) -> None:
        if checkpoint_dir is None:
            checkpoint_dir = Path(__file__).resolve().parent.parent / "data" / "checkpoints"
        self.checkpoint_dir = Path(checkpoint_dir)

    def save_checkpoint(
        self,
        population: neat.Population,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Atomically save full NEAT population, species, RNG state, and metadata."""
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        gen = int(population.generation)
        filename = f"{self.PREFIX}{gen}"
        ckpt_path = self.checkpoint_dir / filename

        # Ensure config carries the active innovation tracker before pickling
        if hasattr(population.reproduction, "innovation_tracker"):
            population.config.genome_config.innovation_tracker = (
                population.reproduction.innovation_tracker
            )

        data = (
            gen,
            population.config,
            population.population,
            population.species,
            random.getstate(),
        )
        compressed = gzip.compress(pickle.dumps(data, protocol=pickle.HIGHEST_PROTOCOL), compresslevel=5)
        _atomic_write_bytes(ckpt_path, compressed)

        meta = {
            "generation": gen,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "pop_size": int(population.config.pop_size),
            "num_inputs": int(population.config.genome_config.num_inputs),
            "num_outputs": int(population.config.genome_config.num_outputs),
            "feed_forward": bool(population.config.genome_config.feed_forward),
            "champion_fitness": float(
                population.best_genome.fitness
                if population.best_genome and population.best_genome.fitness is not None
                else 0.0
            ),
        }
        if metadata:
            meta.update(metadata)

        meta_path = ckpt_path.with_name(f"{filename}.meta.json")
        _atomic_write_text(meta_path, json.dumps(meta, indent=2) + "\n")
        return ckpt_path

    def load_checkpoint(
        self,
        checkpoint_path: str | Path,
        expected_config: neat.Config,
    ) -> tuple[neat.Population, dict[str, Any]]:
        """Validate and restore a NEAT population checkpoint safely."""
        path = Path(checkpoint_path)
        if not path.exists():
            raise CheckpointError(f"Checkpoint file not found: '{path}'.")

        meta: dict[str, Any] = {}
        meta_path = path.with_name(f"{path.name}.meta.json")
        if meta_path.exists():
            try:
                loaded_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(loaded_meta, dict):
                    meta = loaded_meta
            except (OSError, json.JSONDecodeError):
                meta = {}

        # Validate compatibility from sidecar metadata first if available
        if meta:
            self._validate_compat(
                saved_inputs=meta.get("num_inputs"),
                saved_outputs=meta.get("num_outputs"),
                saved_ff=meta.get("feed_forward"),
                expected_config=expected_config,
                path=path,
            )

        try:
            with gzip.open(path, "rb") as f:
                unpacked = pickle.load(f)
        except Exception as exc:
            raise CheckpointError(f"Corrupted or unreadable checkpoint '{path}': {exc}") from exc

        if not isinstance(unpacked, tuple) or len(unpacked) != 5:
            raise CheckpointError(f"Invalid checkpoint payload format in '{path}'.")

        _gen, saved_config, _pop, _species, _rnd = unpacked
        self._validate_compat(
            saved_inputs=getattr(getattr(saved_config, "genome_config", None), "num_inputs", None),
            saved_outputs=getattr(getattr(saved_config, "genome_config", None), "num_outputs", None),
            saved_ff=getattr(getattr(saved_config, "genome_config", None), "feed_forward", None),
            expected_config=expected_config,
            path=path,
        )

        try:
            restored_pop = neat.Checkpointer.restore_checkpoint(
                str(path),
                new_config=expected_config,
            )
        except Exception as exc:
            raise CheckpointError(f"Failed to restore NEAT population from '{path}': {exc}") from exc

        return restored_pop, meta

    @staticmethod
    def _validate_compat(
        saved_inputs: Any,
        saved_outputs: Any,
        saved_ff: Any,
        expected_config: neat.Config,
        path: Path,
    ) -> None:
        eg = expected_config.genome_config
        if saved_inputs is not None and int(saved_inputs) != eg.num_inputs:
            raise CheckpointError(
                f"Incompatible checkpoint '{path}': checkpoint expects {saved_inputs} inputs, "
                f"current config has {eg.num_inputs}."
            )
        if saved_outputs is not None and int(saved_outputs) != eg.num_outputs:
            raise CheckpointError(
                f"Incompatible checkpoint '{path}': checkpoint expects {saved_outputs} outputs, "
                f"current config has {eg.num_outputs}."
            )
        if saved_ff is not None and bool(saved_ff) != bool(eg.feed_forward):
            raise CheckpointError(
                f"Incompatible checkpoint '{path}': feed_forward={saved_ff} mismatches "
                f"current config ({eg.feed_forward})."
            )

    def list_checkpoints(self) -> list[CheckpointInfo]:
        """Discover saved checkpoints sorted by generation descending."""
        if not self.checkpoint_dir.exists():
            return []

        items: list[CheckpointInfo] = []
        for entry in self.checkpoint_dir.iterdir():
            if not entry.is_file() or not entry.name.startswith(self.PREFIX):
                continue
            if entry.name.endswith(".meta.json") or entry.name.endswith(".tmp"):
                continue

            gen = self._parse_generation(entry.name)
            meta_path = entry.with_name(f"{entry.name}.meta.json")
            timestamp = ""
            champ_fit = 0.0
            pop_size = 0
            base_seed = None
            if meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    if isinstance(meta, dict):
                        gen = int(meta.get("generation", gen))
                        timestamp = str(meta.get("timestamp", ""))
                        champ_fit = float(meta.get("champion_fitness", 0.0))
                        pop_size = int(meta.get("pop_size", 0))
                        base_seed = meta.get("base_seed")
                except (OSError, json.JSONDecodeError, ValueError, TypeError):
                    pass

            items.append(
                CheckpointInfo(
                    path=entry,
                    generation=gen,
                    timestamp=timestamp,
                    champion_fitness=champ_fit,
                    pop_size=pop_size,
                    base_seed=base_seed,
                )
            )

        items.sort(key=lambda c: (c.generation, c.path.stat().st_mtime), reverse=True)
        return items

    def get_latest_checkpoint(self) -> CheckpointInfo | None:
        items = self.list_checkpoints()
        return items[0] if items else None

    @classmethod
    def _parse_generation(cls, filename: str) -> int:
        suffix = filename[len(cls.PREFIX) :]
        try:
            return int(suffix)
        except ValueError:
            return 0
