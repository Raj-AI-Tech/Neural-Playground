"""Settings management with schema defaults, validation, and JSON persistence."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_SETTINGS: dict[str, Any] = {
    "display": {
        "logical_width": 1280,
        "logical_height": 720,
        "window_width": 1280,
        "window_height": 720,
        "fullscreen": False,
        "target_fps": 60,
        "show_performance_hud": False,
        "visual_effects": True,
    },
    "audio": {
        "master_volume": 0.8,
        "sfx_volume": 0.85,
        "music_enabled": True,
    },
    "gameplay": {
        "difficulty": "normal",
        "game_speed": 1.0,
        "ceiling_collision": True,
    },
    "physics": {
        "fixed_dt": 1.0 / 60.0,
        "gravity": 1100.0,
        "jump_impulse": -380.0,
        "max_fall_speed": 650.0,
        "max_rise_speed": -500.0,
        "bird_x": 320.0,
        "bird_start_y": 310.0,
        "bird_radius": 16.0,
        "ground_height": 96.0,
    },
    "difficulty_presets": {
        "easy": {
            "pipe_speed": 210.0,
            "pipe_gap": 195.0,
            "pipe_spacing": 360.0,
        },
        "normal": {
            "pipe_speed": 250.0,
            "pipe_gap": 165.0,
            "pipe_spacing": 320.0,
        },
        "hard": {
            "pipe_speed": 300.0,
            "pipe_gap": 140.0,
            "pipe_spacing": 285.0,
        },
    },
    "pipes": {
        "width": 76.0,
        "min_margin_top": 70.0,
        "min_margin_bottom": 70.0,
        "max_gap_delta": 210.0,
        "spawn_offset_x": 160.0,
    },
}


@dataclass(frozen=True)
class SimulationConfig:
    """Resolved simulation parameters independent of UI and rendering."""

    world_width: float = 1280.0
    world_height: float = 720.0
    ground_height: float = 96.0
    fixed_dt: float = 1.0 / 60.0
    gravity: float = 1100.0
    jump_impulse: float = -380.0
    max_fall_speed: float = 650.0
    max_rise_speed: float = -500.0
    bird_x: float = 320.0
    bird_start_y: float = 310.0
    bird_radius: float = 16.0
    pipe_width: float = 76.0
    pipe_speed: float = 250.0
    pipe_gap: float = 165.0
    pipe_spacing: float = 320.0
    min_margin_top: float = 70.0
    min_margin_bottom: float = 70.0
    max_gap_delta: float = 210.0
    spawn_offset_x: float = 160.0
    ceiling_collision: bool = True

    @property
    def ground_y(self) -> float:
        """Top Y coordinate of the ground plane."""
        return self.world_height - self.ground_height


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override values onto a copy of base."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class SettingsManager:
    """Loads, validates, updates, and persists application settings in JSON."""

    VALID_DIFFICULTIES = ("easy", "normal", "hard")

    def __init__(self, settings_path: str | Path | None = None) -> None:
        if settings_path is None:
            project_root = Path(__file__).resolve().parent.parent
            settings_path = project_root / "config" / "settings.json"
        self.path = Path(settings_path)
        self._data: dict[str, Any] = copy.deepcopy(DEFAULT_SETTINGS)
        self.load()

    @property
    def data(self) -> dict[str, Any]:
        """Return a deep copy of current settings dictionary."""
        return copy.deepcopy(self._data)

    def load(self) -> dict[str, Any]:
        """Load settings from JSON, falling back safely to defaults on error."""
        self._data = copy.deepcopy(DEFAULT_SETTINGS)
        if self.path.exists():
            try:
                raw = self.path.read_text(encoding="utf-8")
                loaded = json.loads(raw)
                if isinstance(loaded, dict):
                    self._data = _deep_merge(DEFAULT_SETTINGS, loaded)
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                self._data = copy.deepcopy(DEFAULT_SETTINGS)
        self._sanitize()
        return self.data

    def save(self) -> bool:
        """Persist current settings to disk."""
        self._sanitize()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps(self._data, indent=2) + "\n",
                encoding="utf-8",
            )
            return True
        except OSError:
            return False

    def reset_to_defaults(self) -> None:
        """Restore default settings and save."""
        self._data = copy.deepcopy(DEFAULT_SETTINGS)
        self.save()

    def get(self, section: str, key: str, default: Any = None) -> Any:
        """Read a nested setting value."""
        return self._data.get(section, {}).get(key, default)

    def set(self, section: str, key: str, value: Any) -> None:
        """Update a nested setting value and sanitize constraints."""
        if section not in self._data or not isinstance(self._data[section], dict):
            self._data[section] = {}
        self._data[section][key] = value
        self._sanitize()

    def get_difficulty_params(self, difficulty: str | None = None) -> dict[str, float]:
        """Return pipe speed, gap, and spacing for the active or requested difficulty."""
        diff = difficulty or self.get("gameplay", "difficulty", "normal")
        if diff not in self.VALID_DIFFICULTIES:
            diff = "normal"
        presets = self._data["difficulty_presets"]
        preset = presets.get(diff, presets["normal"])
        return {
            "pipe_speed": float(preset["pipe_speed"]),
            "pipe_gap": float(preset["pipe_gap"]),
            "pipe_spacing": float(preset["pipe_spacing"]),
        }

    def build_simulation_config(self) -> SimulationConfig:
        """Create a validated SimulationConfig from current settings."""
        disp = self._data["display"]
        phys = self._data["physics"]
        pipes = self._data["pipes"]
        gameplay = self._data["gameplay"]
        preset = self.get_difficulty_params()

        return SimulationConfig(
            world_width=float(disp["logical_width"]),
            world_height=float(disp["logical_height"]),
            ground_height=float(phys["ground_height"]),
            fixed_dt=float(phys["fixed_dt"]),
            gravity=float(phys["gravity"]),
            jump_impulse=float(phys["jump_impulse"]),
            max_fall_speed=float(phys["max_fall_speed"]),
            max_rise_speed=float(phys["max_rise_speed"]),
            bird_x=float(phys["bird_x"]),
            bird_start_y=float(phys["bird_start_y"]),
            bird_radius=float(phys["bird_radius"]),
            pipe_width=float(pipes["width"]),
            pipe_speed=float(preset["pipe_speed"]),
            pipe_gap=float(preset["pipe_gap"]),
            pipe_spacing=float(preset["pipe_spacing"]),
            min_margin_top=float(pipes["min_margin_top"]),
            min_margin_bottom=float(pipes["min_margin_bottom"]),
            max_gap_delta=float(pipes["max_gap_delta"]),
            spawn_offset_x=float(pipes["spawn_offset_x"]),
            ceiling_collision=bool(gameplay["ceiling_collision"]),
        )

    def _sanitize(self) -> None:
        disp = self._data["display"]
        disp["logical_width"] = max(640, int(disp.get("logical_width", 1280)))
        disp["logical_height"] = max(360, int(disp.get("logical_height", 720)))
        disp["window_width"] = max(640, int(disp.get("window_width", 1280)))
        disp["window_height"] = max(360, int(disp.get("window_height", 720)))
        disp["fullscreen"] = bool(disp.get("fullscreen", False))
        disp["target_fps"] = int(_clamp(float(disp.get("target_fps", 60)), 30, 240))
        disp["show_performance_hud"] = bool(disp.get("show_performance_hud", False))
        disp["visual_effects"] = bool(disp.get("visual_effects", True))

        audio = self._data["audio"]
        audio["master_volume"] = _clamp(float(audio.get("master_volume", 0.8)), 0.0, 1.0)
        audio["sfx_volume"] = _clamp(float(audio.get("sfx_volume", 0.85)), 0.0, 1.0)
        audio["music_enabled"] = bool(audio.get("music_enabled", True))

        gameplay = self._data["gameplay"]
        diff = str(gameplay.get("difficulty", "normal")).lower()
        gameplay["difficulty"] = diff if diff in self.VALID_DIFFICULTIES else "normal"
        gameplay["game_speed"] = _clamp(float(gameplay.get("game_speed", 1.0)), 0.5, 2.5)
        gameplay["ceiling_collision"] = bool(gameplay.get("ceiling_collision", True))

        phys = self._data["physics"]
        phys["fixed_dt"] = _clamp(float(phys.get("fixed_dt", 1.0 / 60.0)), 1.0 / 240.0, 1.0 / 20.0)
        phys["gravity"] = max(100.0, float(phys.get("gravity", 1100.0)))
        phys["jump_impulse"] = min(-50.0, float(phys.get("jump_impulse", -380.0)))
        phys["max_fall_speed"] = max(100.0, float(phys.get("max_fall_speed", 650.0)))
        phys["max_rise_speed"] = min(-100.0, float(phys.get("max_rise_speed", -500.0)))
        phys["bird_radius"] = _clamp(float(phys.get("bird_radius", 16.0)), 6.0, 40.0)
        phys["ground_height"] = _clamp(float(phys.get("ground_height", 96.0)), 40.0, 200.0)
