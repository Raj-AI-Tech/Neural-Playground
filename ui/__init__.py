"""UI theme, typography, reusable widgets, and screen views."""

from ui.buttons import (
    UIButton,
    UISegmentedControl,
    UISlider,
    UIToggle,
    draw_glass_panel,
)
from ui.deep_nn_lab import DeepNeuralNetworkLabScreen
from ui.game_over import GameOverScreen
from ui.hud import GameHUD
from ui.live_demo_hud import LiveDemoOverlay
from ui.main_menu import MainMenuScreen
from ui.neural_evolution_studio import NeuralEvolutionStudioScreen
from ui.neural_network_lab import NeuralNetworkLabScreen
from ui.pause_menu import PauseMenuScreen
from ui.settings_menu import SettingsMenuScreen
from ui.theme import THEME, Theme
from ui.training_dashboard import TrainingDashboardScreen
from ui.typography import Typography

__all__ = [
    "DeepNeuralNetworkLabScreen",
    "GameHUD",
    "GameOverScreen",
    "LiveDemoOverlay",
    "MainMenuScreen",
    "NeuralEvolutionStudioScreen",
    "NeuralNetworkLabScreen",
    "PauseMenuScreen",
    "SettingsMenuScreen",
    "THEME",
    "Theme",
    "TrainingDashboardScreen",
    "Typography",
    "UIButton",
    "UISegmentedControl",
    "UISlider",
    "UIToggle",
    "draw_glass_panel",
]
