"""Persistent best-score and run statistics storage in local JSON."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class ScoreRecord:
    """Stored lifetime high-score metadata."""

    best_score: int = 0
    best_survival_time: float = 0.0
    total_runs: int = 0
    total_pipes_passed: int = 0


class ScoreManager:
    """Loads and saves persistent best scores safely to JSON."""

    def __init__(self, score_path: str | Path | None = None) -> None:
        if score_path is None:
            project_root = Path(__file__).resolve().parent.parent
            score_path = project_root / "data" / "scores.json"
        self.path = Path(score_path)
        self.record = ScoreRecord()
        self.load()

    @property
    def best_score(self) -> int:
        return self.record.best_score

    def load(self) -> ScoreRecord:
        """Load score data from disk, falling back cleanly if missing or corrupted."""
        self.record = ScoreRecord()
        if not self.path.exists():
            return self.record

        try:
            raw = self.path.read_text(encoding="utf-8")
            data = json.loads(raw)
            if not isinstance(data, dict):
                return self.record

            best_score = int(data.get("best_score", 0))
            best_survival = float(data.get("best_survival_time", 0.0))
            total_runs = int(data.get("total_runs", 0))
            total_pipes = int(data.get("total_pipes_passed", 0))

            self.record = ScoreRecord(
                best_score=max(0, best_score),
                best_survival_time=max(0.0, best_survival),
                total_runs=max(0, total_runs),
                total_pipes_passed=max(0, total_pipes),
            )
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            self.record = ScoreRecord()
        return self.record

    def save(self) -> bool:
        """Persist score data to disk."""
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps(asdict(self.record), indent=2) + "\n",
                encoding="utf-8",
            )
            return True
        except OSError:
            return False

    def record_run(self, score: int, survival_time: float, pipes_passed: int) -> bool:
        """Update lifetime stats and best score. Returns True if a new best was achieved."""
        clean_score = max(0, int(score))
        clean_time = max(0.0, float(survival_time))
        clean_pipes = max(0, int(pipes_passed))

        new_best = clean_score > self.record.best_score
        if new_best:
            self.record.best_score = clean_score
        if clean_time > self.record.best_survival_time:
            self.record.best_survival_time = clean_time
        self.record.total_runs += 1
        self.record.total_pipes_passed += clean_pipes
        self.save()
        return new_best
