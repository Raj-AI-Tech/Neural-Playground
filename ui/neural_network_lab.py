"""Integrated NEURAL NETWORK LAB screen for real-time NEAT visualization."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import pygame

from core.clock import SimulationClock
from ui.buttons import UIButton
from ui.typography import Typography
from visualization.network_inspector import NetworkInspector
from visualization.network_snapshot import VisualizationSnapshot
from visualization.panels import (
    ConnectionInspectorPanel,
    InputPanel,
    LegendPanel,
    NetworkOverviewPanel,
    NeuronInspectorPanel,
    OutputPanel,
)
from visualization.visualization_manager import VisualizationManager
from visualization.visualization_theme import VIZ_THEME

if TYPE_CHECKING:
    from game.game_renderer import GameRenderer


class NeuralNetworkLabScreen:
    """Full-screen interactive Neural Network Lab integrated into NEURAL PLAYGROUND."""

    CANVAS_RECT = pygame.Rect(274, 88, 708, 502)
    LEFT_PANEL_RECT = pygame.Rect(14, 88, 252, 502)
    RIGHT_PANEL_RECT = pygame.Rect(990, 88, 276, 502)
    BOTTOM_OUT_RECT = pygame.Rect(14, 598, 530, 112)
    BOTTOM_STAT_RECT = pygame.Rect(554, 598, 712, 112)

    def __init__(
        self,
        viz_manager: VisualizationManager,
        on_back: Callable[[], None],
        on_run_in_demo: Callable[[], None] | None = None,
        on_switch_dnn: Callable[[], None] | None = None,
    ) -> None:
        self.viz = viz_manager
        self.on_back = on_back
        self.on_run_in_demo = on_run_in_demo
        self.on_switch_dnn = on_switch_dnn

        self.input_panel = InputPanel()
        self.legend_panel = LegendPanel()
        self.neuron_inspector = NeuronInspectorPanel()
        self.connection_inspector = ConnectionInspectorPanel()
        self.output_panel = OutputPanel()
        self.overview_panel = NetworkOverviewPanel()

        self._demo_clock = SimulationClock(fixed_dt=1.0 / 60.0, target_fps=60, game_speed=1.0)
        self._mini_preview = pygame.Surface((1280, 720))
        self._mini_scaled = pygame.Surface((176, 99))
        self._auto_replay_timer: float = 0.0
        self._node_list_hitboxes: list[tuple[pygame.Rect, int]] = []

        # Row 1 Top Bar (y=10..44): Source selection + status + back
        self.src_buttons: dict[str, UIButton] = {
            "live_demo": UIButton(pygame.Rect(204, 11, 96, 32), "LIVE DEMO", lambda: self._set_source("live_demo"), "primary", 12),
            "live_training": UIButton(pygame.Rect(306, 11, 92, 32), "TRAINING", lambda: self._set_source("live_training"), "secondary", 12),
            "champion": UIButton(pygame.Rect(404, 11, 92, 32), "CHAMPION", lambda: self._set_source("champion"), "secondary", 12),
            "saved": UIButton(pygame.Rect(502, 11, 76, 32), "SAVED", lambda: self._set_source("saved"), "secondary", 12),
        }
        self.prev_btn = UIButton(pygame.Rect(586, 11, 38, 32), "<", lambda: self._cycle(-1), "secondary", 13)
        self.next_btn = UIButton(pygame.Rect(628, 11, 38, 32), ">", lambda: self._cycle(1), "secondary", 13)
        self.eval_demo_btn = UIButton(pygame.Rect(850, 11, 146, 32), "WATCH IN DEMO", self._launch_in_demo, "cyan", 12)
        self.switch_dnn_btn = UIButton(
            pygame.Rect(1002, 11, 126, 32),
            "MODE B: DEEP NN",
            self._switch_to_dnn,
            "primary",
            11,
        )
        self.back_btn = UIButton(pygame.Rect(1134, 11, 132, 32), "BACK (ESC)", self.on_back, "secondary", 12)

        # Row 2 Toolbar (y=50..80): Camera + toggles + quality
        self.zoom_in_btn = UIButton(pygame.Rect(14, 51, 56, 28), "Z+", self._zoom_in, "secondary", 12)
        self.zoom_out_btn = UIButton(pygame.Rect(74, 51, 56, 28), "Z-", self._zoom_out, "secondary", 12)
        self.fit_btn = UIButton(pygame.Rect(134, 51, 56, 28), "FIT", lambda: self.viz.fit_network(self.CANVAS_RECT), "secondary", 12)
        self.reset_cam_btn = UIButton(pygame.Rect(194, 51, 72, 28), "RESET", lambda: self.viz.reset_camera(self.CANVAS_RECT), "secondary", 12)
        self.center_btn = UIButton(pygame.Rect(274, 51, 76, 28), "CENTER", self.viz.center_selected_neuron, "secondary", 12)
        self.pause_viz_btn = UIButton(pygame.Rect(358, 51, 108, 28), "PAUSE VIZ", self.viz.toggle_pause_viz, "cyan", 12)
        self.signals_btn = UIButton(pygame.Rect(474, 51, 96, 28), "SIGNALS", self._toggle_signals, "cyan", 11)
        self.labels_btn = UIButton(pygame.Rect(576, 51, 90, 28), "LABELS", self._toggle_labels, "cyan", 11)
        self.weights_btn = UIButton(pygame.Rect(672, 51, 96, 28), "WEIGHTS", self._toggle_weights, "secondary", 11)
        self.disabled_btn = UIButton(pygame.Rect(774, 51, 102, 28), "DISABLED", self._toggle_disabled, "secondary", 11)
        self.anim_btn = UIButton(pygame.Rect(882, 51, 84, 28), "ANIM", self._toggle_anim, "cyan", 11)
        self.quality_btn = UIButton(pygame.Rect(972, 51, 126, 28), "QUAL: HIGH", self._cycle_quality, "secondary", 11)

        self._buttons = [
            *self.src_buttons.values(),
            self.prev_btn,
            self.next_btn,
            self.eval_demo_btn,
            self.switch_dnn_btn,
            self.back_btn,
            self.zoom_in_btn,
            self.zoom_out_btn,
            self.fit_btn,
            self.reset_cam_btn,
            self.center_btn,
            self.pause_viz_btn,
            self.signals_btn,
            self.labels_btn,
            self.weights_btn,
            self.disabled_btn,
            self.anim_btn,
            self.quality_btn,
        ]

    def on_enter(self, source_mode: str | None = None) -> None:
        """Initialize or refresh the lab upon opening."""
        if source_mode is not None:
            self.viz.set_source_mode(source_mode, self.CANVAS_RECT)
        else:
            self.viz.refresh_snapshot(self.CANVAS_RECT)
        self._demo_clock.reset_accumulator()
        self._auto_replay_timer = 0.0

    def _set_source(self, mode: str) -> None:
        self.viz.set_source_mode(mode, self.CANVAS_RECT)

    def _cycle(self, step: int) -> None:
        self.viz.cycle_saved_genome(step, self.CANVAS_RECT)

    def _launch_in_demo(self) -> None:
        if self.on_run_in_demo is not None:
            self.on_run_in_demo()

    def _switch_to_dnn(self) -> None:
        if self.on_switch_dnn is not None:
            self.on_switch_dnn()

    def _zoom_in(self) -> None:
        self.viz.camera.zoom_at(self.CANVAS_RECT.center, self.CANVAS_RECT, 1.22)

    def _zoom_out(self) -> None:
        self.viz.camera.zoom_at(self.CANVAS_RECT.center, self.CANVAS_RECT, 1.0 / 1.22)

    def _toggle_signals(self) -> None:
        self.viz.settings.show_signal_particles = not self.viz.settings.show_signal_particles

    def _toggle_labels(self) -> None:
        self.viz.settings.show_node_labels = not self.viz.settings.show_node_labels

    def _toggle_weights(self) -> None:
        self.viz.settings.show_weight_labels = not self.viz.settings.show_weight_labels

    def _toggle_disabled(self) -> None:
        self.viz.settings.show_disabled_connections = not self.viz.settings.show_disabled_connections

    def _toggle_anim(self) -> None:
        self.viz.settings.animations_enabled = not self.viz.settings.animations_enabled

    def _cycle_quality(self) -> None:
        self.viz.settings.cycle_quality()

    def update(self, mouse_pos: tuple[int, int], dt: float) -> None:
        # Advance live demo simulation if inspecting LIVE DEMO and visualization isn't paused
        if self.viz.source_mode == "live_demo" and not self.viz.settings.paused:
            if self.viz.live_demo.network is None:
                self.viz.live_demo.start_session()
            if self.viz.live_demo.env.is_alive():
                steps = self._demo_clock.consume_steps(dt, active=True, max_substeps=4)
                for _ in range(steps):
                    res = self.viz.live_demo.step_once()
                    if res.done:
                        self._auto_replay_timer = 0.9
                        break
            else:
                self._auto_replay_timer -= dt
                if self._auto_replay_timer <= 0.0:
                    self.viz.live_demo.replay()
                    self._demo_clock.reset_accumulator()

        # Sync toolbar toggle button visuals
        for mode, btn in self.src_buttons.items():
            btn.variant = "primary" if self.viz.source_mode == mode else "secondary"

        s = self.viz.settings
        self.pause_viz_btn.label = "RESUME VIZ" if s.paused else "PAUSE VIZ"
        self.pause_viz_btn.variant = "primary" if s.paused else "cyan"
        self.signals_btn.variant = "cyan" if s.show_signal_particles else "secondary"
        self.labels_btn.variant = "cyan" if s.show_node_labels else "secondary"
        self.weights_btn.variant = "cyan" if s.show_weight_labels else "secondary"
        self.disabled_btn.variant = "cyan" if s.show_disabled_connections else "secondary"
        self.anim_btn.variant = "cyan" if s.animations_enabled else "secondary"
        self.quality_btn.label = f"QUAL: {s.quality.value.upper()}"

        self.viz.update(dt, self.CANVAS_RECT, mouse_pos)
        for btn in self._buttons:
            btn.update(mouse_pos, dt)

    def handle_event(self, event: pygame.event.Event, mouse_pos: tuple[int, int]) -> bool:
        # Clickable right-panel node roster when nothing is selected
        if (
            self.viz.selection.state.selected_node_id is None
            and self.viz.selection.state.selected_connection is None
            and event.type == pygame.MOUSEBUTTONDOWN
            and event.button == 1
        ):
            for rect, nid in self._node_list_hitboxes:
                if rect.collidepoint(mouse_pos):
                    self.viz.selection.state.selected_node_id = nid
                    self.viz.selection.state.selected_connection = None
                    return True

        for btn in self._buttons:
            if btn.handle_event(event, mouse_pos):
                return True

        return self.viz.handle_canvas_event(event, self.CANVAS_RECT, mouse_pos)

    def draw(
        self,
        surface: pygame.Surface,
        typo: Typography,
        renderer: GameRenderer,
        mouse_pos: tuple[int, int],
    ) -> None:
        surface.fill(VIZ_THEME.CANVAS_BG)
        snap = self.viz.refresh_snapshot(self.CANVAS_RECT)

        # Top Bar Chrome
        top_bar = pygame.Rect(10, 6, 1260, 78)
        pygame.draw.rect(surface, VIZ_THEME.PANEL_BG, top_bar, border_radius=12)
        pygame.draw.rect(surface, VIZ_THEME.PANEL_BORDER, top_bar, 1, border_radius=12)

        typo.draw_text(
            surface,
            "NEURAL NETWORK LAB",
            (22, 27),
            size=15,
            color=VIZ_THEME.TEXT_PRIMARY,
            bold=True,
            align="midleft",
        )

        # Genome & Live status badge in Row 1
        if snap is not None:
            gen_txt = f"G{snap.generation}" if snap.generation is not None else "G—"
            st_txt = "LIVE" if (snap.is_live and not self.viz.settings.paused) else ("PAUSED" if self.viz.settings.paused else "INACTIVE")
            st_col = (
                VIZ_THEME.SUCCESS_GREEN
                if st_txt == "LIVE"
                else VIZ_THEME.WARNING_AMBER
            )
            badge = pygame.Rect(674, 13, 168, 28)
            pygame.draw.rect(surface, VIZ_THEME.PANEL_CARD, badge, border_radius=8)
            pygame.draw.rect(surface, st_col, badge, 1, border_radius=8)
            typo.draw_text(
                surface,
                f"#{snap.genome_id} ({gen_txt}) • {st_txt}",
                badge.center,
                size=11,
                color=st_col,
                bold=True,
                mono=True,
                align="center",
            )

        # Left Panel (Inputs + Legend)
        pygame.draw.rect(surface, VIZ_THEME.PANEL_BG, self.LEFT_PANEL_RECT, border_radius=12)
        pygame.draw.rect(surface, VIZ_THEME.PANEL_BORDER, self.LEFT_PANEL_RECT, 1, border_radius=12)
        input_rect = pygame.Rect(self.LEFT_PANEL_RECT.left, self.LEFT_PANEL_RECT.top, self.LEFT_PANEL_RECT.width, 326)
        legend_rect = pygame.Rect(self.LEFT_PANEL_RECT.left, self.LEFT_PANEL_RECT.top + 334, self.LEFT_PANEL_RECT.width, 164)
        self.input_panel.draw(surface, input_rect, typo, snap)
        pygame.draw.line(surface, VIZ_THEME.PANEL_BORDER, (self.LEFT_PANEL_RECT.left + 10, legend_rect.top - 4), (self.LEFT_PANEL_RECT.right - 10, legend_rect.top - 4), 1)
        self.legend_panel.draw(surface, legend_rect, typo)

        # Main Center Interactive Network Canvas
        self.viz.canvas_renderer.render(
            surface=surface,
            viewport_rect=self.CANVAS_RECT,
            camera=self.viz.camera,
            snapshot=snap,
            layout=self.viz._cached_layout,
            settings=self.viz.settings,
            selection=self.viz.selection.state,
            typo=typo,
            mouse_pos=mouse_pos,
        )

        # Mini live-game Picture-in-Picture when inspecting LIVE DEMO so cause & effect are visible together
        if self.viz.source_mode == "live_demo" and self.viz.live_demo.network is not None:
            renderer.render_world(self._mini_preview, self.viz.live_demo.env, show_bird=True)
            pygame.transform.smoothscale(self._mini_preview, (176, 99), self._mini_scaled)
            pip_rect = pygame.Rect(self.CANVAS_RECT.right - 188, self.CANVAS_RECT.top + 10, 176, 99)
            surface.blit(self._mini_scaled, pip_rect.topleft)
            pygame.draw.rect(surface, VIZ_THEME.POS_CYAN, pip_rect, 1)

        # Right Panel (Neuron / Connection Inspector or Node Quick-Select)
        pygame.draw.rect(surface, VIZ_THEME.PANEL_BG, self.RIGHT_PANEL_RECT, border_radius=12)
        pygame.draw.rect(surface, VIZ_THEME.PANEL_BORDER, self.RIGHT_PANEL_RECT, 1, border_radius=12)
        self._draw_right_inspector(surface, typo, snap)

        # Bottom Panels (Output + Overview)
        self.output_panel.draw(surface, self.BOTTOM_OUT_RECT, typo, snap)
        self.overview_panel.draw(surface, self.BOTTOM_STAT_RECT, typo, snap)

        # Top Bar & Toolbar Buttons
        for btn in self._buttons:
            btn.draw(surface, typo)

    def _draw_right_inspector(
        self,
        surface: pygame.Surface,
        typo: Typography,
        snap: VisualizationSnapshot | None,
    ) -> None:
        self._node_list_hitboxes = []
        if snap is None:
            typo.draw_text(surface, "No genome loaded.", self.RIGHT_PANEL_RECT.center, size=13, color=VIZ_THEME.TEXT_MUTED, align="center")
            return

        sel = self.viz.selection.state
        if sel.selected_node_id is not None:
            node = NetworkInspector.get_neuron(snap, sel.selected_node_id)
            if node is not None:
                self.neuron_inspector.draw(surface, self.RIGHT_PANEL_RECT, typo, snap, node)
                return

        if sel.selected_connection is not None:
            conn = NetworkInspector.find_connection(snap, *sel.selected_connection)
            if conn is not None:
                self.connection_inspector.draw(surface, self.RIGHT_PANEL_RECT, typo, conn)
                return

        # Default prompt + clickable node list
        typo.draw_text(
            surface,
            "INSPECTOR",
            (self.RIGHT_PANEL_RECT.left + 12, self.RIGHT_PANEL_RECT.top + 12),
            size=12,
            color=VIZ_THEME.POS_CYAN,
            bold=True,
            mono=True,
        )
        typo.draw_text(
            surface,
            "Click any neuron or edge on the",
            (self.RIGHT_PANEL_RECT.left + 12, self.RIGHT_PANEL_RECT.top + 36),
            size=12,
            color=VIZ_THEME.TEXT_SECONDARY,
        )
        typo.draw_text(
            surface,
            "canvas, or pick a node below:",
            (self.RIGHT_PANEL_RECT.left + 12, self.RIGHT_PANEL_RECT.top + 54),
            size=12,
            color=VIZ_THEME.TEXT_SECONDARY,
        )

        y = self.RIGHT_PANEL_RECT.top + 84
        for node in snap.nodes[:13]:
            pill = pygame.Rect(self.RIGHT_PANEL_RECT.left + 12, y, self.RIGHT_PANEL_RECT.width - 24, 26)
            self._node_list_hitboxes.append((pill, node.node_id))
            pygame.draw.rect(surface, VIZ_THEME.PANEL_CARD, pill, border_radius=6)
            pygame.draw.rect(surface, VIZ_THEME.PANEL_BORDER, pill, 1, border_radius=6)
            val_s = f"{node.value:+.2f}" if (snap.is_live and node.value is not None) else "—"
            typo.draw_text(
                surface,
                f"{node.role.upper():<6s} #{node.node_id:<4d}  val={val_s}",
                (pill.left + 10, pill.centery),
                size=11,
                color=VIZ_THEME.TEXT_PRIMARY,
                mono=True,
                align="midleft",
            )
            y += 31
