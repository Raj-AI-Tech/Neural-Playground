"""Save, load, and export utilities for custom Deep Neural Network Explorer models."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any

from dnn.architecture import ArchitectureSpec
from dnn.trainer import DNNLossPoint, DNNTrainingConfig, DNNTrainingManager


@dataclass(frozen=True)
class SavedDNNInfo:
    """Metadata summary for a persisted DNN model file."""

    path: Path
    name: str
    dimensions: tuple[int, ...]
    trainable_parameters: int
    epochs_trained: int
    timestamp: str


class DNNStorageManager:
    """Persists complete custom DNN architectures, parameters, configs, and training history."""

    def __init__(
        self,
        models_dir: str | Path = Path("data") / "dnn_models",
        exports_dir: str | Path = Path("data") / "dnn_exports",
    ) -> None:
        self.models_dir = Path(models_dir)
        self.exports_dir = Path(exports_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.exports_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _slug(name: str) -> str:
        cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in name.strip().lower())
        while "__" in cleaned:
            cleaned = cleaned.replace("__", "_")
        return cleaned.strip("_") or "dnn_model"

    def save_model(
        self,
        manager: DNNTrainingManager,
        filename: str | None = None,
    ) -> Path:
        """Atomically save architecture, NumPy weights/biases, config, and loss history to JSON."""
        snap = manager.get_snapshot()
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        fname = filename or f"{self._slug(snap.summary.architecture_name)}_latest.json"
        if not fname.endswith(".json"):
            fname += ".json"
        target = self.models_dir / fname
        tmp = self.models_dir / f".{fname}.tmp"

        payload: dict[str, Any] = {
            "format_version": 1,
            "timestamp": ts,
            "architecture": manager.architecture.to_dict(),
            "summary": asdict(snap.summary),
            "training_config": asdict(snap.config),
            "history": [asdict(pt) for pt in snap.loss_history],
            "parameters": manager.model.to_weights_dict(),
        }
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(target)
        return target

    def list_saved_models(self) -> list[SavedDNNInfo]:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        items: list[SavedDNNInfo] = []
        for path in sorted(self.models_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                summary = data.get("summary", {})
                hist = data.get("history", [])
                items.append(
                    SavedDNNInfo(
                        path=path,
                        name=str(data.get("architecture", {}).get("name", path.stem)),
                        dimensions=tuple(int(d) for d in summary.get("dimensions", ())),
                        trainable_parameters=int(summary.get("trainable_parameters", 0)),
                        epochs_trained=len(hist),
                        timestamp=str(data.get("timestamp", "")),
                    )
                )
            except Exception:
                continue
        return items

    def load_model(
        self,
        manager: DNNTrainingManager,
        path: str | Path | None = None,
    ) -> SavedDNNInfo:
        target = Path(path) if path is not None else None
        if target is None:
            saved = self.list_saved_models()
            if not saved:
                raise FileNotFoundError("No saved DNN models found in data/dnn_models.")
            target = saved[0].path
        if not target.exists():
            raise FileNotFoundError(f"DNN model file not found: {target}")

        data = json.loads(target.read_text(encoding="utf-8"))
        arch = ArchitectureSpec.from_dict(data["architecture"])
        cfg_raw = data.get("training_config", {})
        cfg = DNNTrainingConfig(
            dataset_name=str(cfg_raw.get("dataset_name", "clusters")),
            loss_name=str(cfg_raw.get("loss_name", "cce")),
            optimizer_name=str(cfg_raw.get("optimizer_name", "adam")),
            learning_rate=float(cfg_raw.get("learning_rate", 0.006)),
            batch_size=int(cfg_raw.get("batch_size", 32)),
            epochs=int(cfg_raw.get("epochs", 40)),
            val_ratio=float(cfg_raw.get("val_ratio", 0.25)),
            seed=int(cfg_raw.get("seed", 77)),
        )
        history = [
            DNNLossPoint(
                epoch=int(pt["epoch"]),
                train_loss=float(pt["train_loss"]),
                val_loss=float(pt["val_loss"]),
                train_acc=float(pt["train_acc"]) if pt.get("train_acc") is not None else None,
                val_acc=float(pt["val_acc"]) if pt.get("val_acc") is not None else None,
            )
            for pt in data.get("history", [])
        ]
        params = data["parameters"]
        manager.load_saved_state(arch, params, cfg, history)
        summary = arch.summarize()
        return SavedDNNInfo(
            path=target,
            name=arch.name,
            dimensions=summary.dimensions,
            trainable_parameters=summary.trainable_parameters,
            epochs_trained=len(history),
            timestamp=str(data.get("timestamp", "")),
        )

    def export_architecture_summary(self, manager: DNNTrainingManager) -> Path:
        """Write a human-readable Markdown + metrics report describing the actual model."""
        snap = manager.get_snapshot()
        s = snap.summary
        slug = self._slug(s.architecture_name)
        out_path = self.exports_dir / f"{slug}_summary.md"

        lines = [
            f"# Architecture Summary: {s.architecture_name}",
            "",
            f"- **Preset**: `{manager.architecture.preset_key}`",
            f"- **Dimensions**: `{' -> '.join(str(d) for d in s.dimensions)}`",
            f"- **Total Layers**: {s.total_layers} ({s.hidden_layer_count} hidden + Input + Output)",
            f"- **Total Neurons**: {s.total_neurons}",
            f"- **Total Connections (Weights)**: {s.weight_count}",
            f"- **Total Biases**: {s.bias_count}",
            f"- **Trainable Parameters**: {s.trainable_parameters}",
            f"- **Estimated Parameter Memory (float64)**: {s.estimated_memory_bytes / 1024.0:.2f} KB",
            f"- **Weight Init / Bias Init**: `{manager.architecture.weight_init}` / `{manager.architecture.bias_init}`",
            "",
            "## Layer Breakdown",
            "",
            "| # | Layer | Shape (W) | Shape (b) | Activation | Min W | Max W | Mean W | Std W | Params |",
            "|---|---|---|---|---|---:|---:|---:|---:|---:|",
        ]
        for ls in snap.layer_stats:
            lines.append(
                f"| {ls.layer_index + 1} | {ls.name} | {ls.weight_shape} | {ls.bias_shape} | "
                f"`{ls.activation}` | {ls.weight_min:+.4f} | {ls.weight_max:+.4f} | "
                f"{ls.weight_mean:+.4f} | {ls.weight_std:.4f} | {ls.param_count} |"
            )
        lines.extend(
            [
                "",
                "## Training State",
                "",
                f"- **Dataset**: `{snap.config.dataset_name}` | **Loss**: `{snap.config.loss_name}` | **Optimizer**: `{snap.config.optimizer_name}` (`lr={snap.config.learning_rate}`)",
                f"- **Epoch**: {snap.epoch} / {snap.total_epochs}",
                f"- **Train Loss**: {f'{snap.train_loss:.6f}' if snap.train_loss is not None else 'N/A'}",
                f"- **Val Loss**: {f'{snap.val_loss:.6f}' if snap.val_loss is not None else 'N/A'}",
            ]
        )
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out_path
