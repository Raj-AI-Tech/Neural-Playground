"""Configurable visualization settings (quality, overlays, and animations)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class VisualizationQuality(str, Enum):
    """Graphics quality presets that adjust rendering detail without altering AI math."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


@dataclass
class VisualizationSettings:
    """User-adjustable toggles and quality parameters for the Neural Network Lab."""

    quality: VisualizationQuality = VisualizationQuality.HIGH
    show_signal_particles: bool = True
    show_node_labels: bool = True
    show_weight_labels: bool = False
    show_disabled_connections: bool = False
    animations_enabled: bool = True
    paused: bool = False

    def max_particles(self) -> int:
        if not self.show_signal_particles or not self.animations_enabled:
            return 0
        if self.quality == VisualizationQuality.LOW:
            return 40
        if self.quality == VisualizationQuality.MEDIUM:
            return 90
        return 160

    def glow_layers(self) -> int:
        if self.quality == VisualizationQuality.LOW:
            return 0
        if self.quality == VisualizationQuality.MEDIUM:
            return 1
        return 3

    def curve_segments(self) -> int:
        if self.quality == VisualizationQuality.LOW:
            return 6
        if self.quality == VisualizationQuality.MEDIUM:
            return 10
        return 14

    def cycle_quality(self) -> VisualizationQuality:
        order = (
            VisualizationQuality.LOW,
            VisualizationQuality.MEDIUM,
            VisualizationQuality.HIGH,
        )
        idx = order.index(self.quality)
        self.quality = order[(idx + 1) % len(order)]
        return self.quality
