"""Persistent JSON storage for per-generation neuroevolution training history."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


class TrainingHistoryStore:
    """Appends and loads generation-level training analytics cleanly in JSON."""

    def __init__(self, history_path: str | Path | None = None) -> None:
        if history_path is None:
            history_path = Path(__file__).resolve().parent.parent / "data" / "training_history.json"
        self.path = Path(history_path)
        self.session_started_at: str = datetime.now(timezone.utc).isoformat()
        self.base_seed: int = 42
        self.generations: list[dict[str, Any]] = []
        self.load()

    def load(self) -> list[dict[str, Any]]:
        """Load generation history from disk, recovering gracefully from corruption."""
        self.generations = []
        if not self.path.exists():
            return self.generations

        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("generations"), list):
                self.session_started_at = str(
                    raw.get("session_started_at", self.session_started_at)
                )
                self.base_seed = int(raw.get("base_seed", self.base_seed))
                self.generations = [
                    dict(entry) for entry in raw["generations"] if isinstance(entry, dict)
                ]
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            self.generations = []
        return self.generations

    def append_generation(self, entry: dict[str, Any], base_seed: int | None = None) -> bool:
        """Append or replace a generation record and save atomically."""
        if base_seed is not None:
            self.base_seed = int(base_seed)

        gen_num = int(entry.get("generation", -1))
        # Replace existing entry for same generation index if resuming from checkpoint
        self.generations = [
            g for g in self.generations if int(g.get("generation", -2)) != gen_num
        ]
        self.generations.append(dict(entry))
        self.generations.sort(key=lambda g: int(g.get("generation", 0)))
        return self.save()

    def clear(self, base_seed: int | None = None) -> bool:
        """Reset stored training history for a fresh session."""
        self.session_started_at = datetime.now(timezone.utc).isoformat()
        if base_seed is not None:
            self.base_seed = int(base_seed)
        self.generations = []
        return self.save()

    def save(self) -> bool:
        """Persist history safely using temp-file replacement."""
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "session_started_at": self.session_started_at,
                "base_seed": self.base_seed,
                "generations": self.generations,
            }
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            tmp.replace(self.path)
            return True
        except OSError:
            return False
