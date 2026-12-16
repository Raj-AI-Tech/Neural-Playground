"""MODE B: DEEP NEURAL NETWORK LAB — Independent Multi-Layer DNN Explorer & Trainer."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
import pygame

from dnn.architecture import (
    PRESET_ORDER,
    SUPPORTED_BIAS_INITS,
    SUPPORTED_WEIGHT_INITS,
    build_preset_architecture,
)
from dnn.datasets import SUPPORTED_DATASETS
from dnn.losses import SUPPORTED_LOSSES
from dnn.optimizers import SUPPORTED_OPTIMIZERS
from dnn.trainer import DNNTrainingManager, DNNTrainingSnapshot, DNNTrainingState
from storage.dnn_storage import DNNStorageManager
from ui.buttons import UIButton, draw_glass_panel
from ui.theme import THEME
from ui.typography import Typography
from visualization.camera import Camera2D
from visualization.dnn_renderer import DeepNetworkCanvasRenderer, DeepNetworkLayout
from visualization.dnn_stepper import ComputationStepper
from visualization.visualization_theme import VIZ_THEME


class DeepNeuralNetworkLabScreen:
    """Dedicated MODE B interface for building, stepping, inspecting, and training DNNs."""

    WORLD_WIDTH = 1280
    WORLD_HEIGHT = 720

    TOP_BAR_RECT = pygame.Rect(12, 6, 1256, 42)
    TOOLBAR_RECT = pygame.Rect(12, 52, 1256, 30)
    LEFT_PANEL_RECT = pygame.Rect(12, 86, 254, 498)
    CANVAS_RECT = pygame.Rect(272, 86, 726, 498)
    RIGHT_PANEL_RECT = pygame.Rect(1004, 86, 264, 498)
    BOTTOM_TIMELINE_RECT = pygame.Rect(12, 590, 740, 122)
    BOTTOM_LOSS_RECT = pygame.Rect(760, 590, 508, 122)

    def __init__(
        self,
        dnn_manager: DNNTrainingManager,
        dnn_storage: DNNStorageManager,
        on_switch_neat: Callable[[], None],
        on_back: Callable[[], None],
    ) -> None:
        self.dnn_manager = dnn_manager
        self.storage = dnn_storage
        self.on_switch_neat = on_switch_neat
        self.on_back = on_back

        self.camera = Camera2D(min_zoom=0.18, max_zoom=3.8)
        self.renderer = DeepNetworkCanvasRenderer()
        self.stepper = ComputationStepper()

        self._left_tab: str = "BUILDER"  # "BUILDER" | "TRAINING" | "FILES"
        self._right_tab: str = "INSPECT"  # "INSPECT" | "PARAMS" | "STATS"
        self._layer_scroll: int = 0
        self._param_layer_idx: int = 0
        self._sample_index: int = 0
        self._last_dims: tuple[int, ...] | None = None
        self._last_trace_step: int = -1
        self._drag_start_pos: tuple[int, int] = (0, 0)

        self._dynamic_hitboxes: list[tuple[pygame.Rect, Callable[[], None]]] = []
        self._notice: str = ""
        self._notice_timer: float = 0.0

        # Sync initial trace without delaying first render
        snap = self.dnn_manager.get_snapshot()
        self.stepper.load_trace(snap.forward_trace, auto_play=False, show_all=True)
        self._last_trace_step = snap.forward_trace.step_id if snap.forward_trace else -1
        self._fit_camera(immediate=True)

        # --- Static Top Bar Buttons ---
        self.btn_mode_a = UIButton(
            pygame.Rect(18, 13, 108, 28), "MODE A: NEAT", on_click=self._on_switch_to_neat, variant="secondary", font_size=11
        )
        self.btn_mode_b = UIButton(
            pygame.Rect(130, 13, 122, 28),
            "MODE B: DEEP NN",
            on_click=lambda: self._set_notice("Active: MODE B Deep Neural Network Explorer.", 2.0),
            variant="primary",
            font_size=11,
        )
        self.btn_back = UIButton(
            pygame.Rect(1176, 13, 84, 28), "MENU", on_click=self._on_back_clicked, variant="secondary", font_size=12
        )

        # --- Toolbar Row Buttons (y=53, h=28) ---
        self.btn_zoom_in = UIButton(pygame.Rect(18, 53, 40, 28), "Z+", self._zoom_in, "secondary", 11)
        self.btn_zoom_out = UIButton(pygame.Rect(62, 53, 40, 28), "Z-", self._zoom_out, "secondary", 11)
        self.btn_fit = UIButton(pygame.Rect(106, 53, 44, 28), "FIT", lambda: self._fit_camera(False), "secondary", 11)
        self.btn_reset_cam = UIButton(pygame.Rect(154, 53, 56, 28), "RESET", lambda: self._fit_camera(True), "secondary", 11)
        self.btn_center = UIButton(pygame.Rect(214, 53, 66, 28), "CENTER", self._center_selected, "secondary", 11)
        self.btn_find_prev = UIButton(pygame.Rect(288, 53, 34, 28), "#-", lambda: self._cycle_neuron(-1), "secondary", 11)
        self.btn_find_next = UIButton(pygame.Rect(326, 53, 34, 28), "#+", lambda: self._cycle_neuron(1), "secondary", 11)
        self.btn_weights = UIButton(pygame.Rect(508, 53, 76, 28), "WEIGHTS", self._toggle_weights, "cyan", 11)
        self.btn_signals = UIButton(pygame.Rect(588, 53, 76, 28), "SIGNALS", self._toggle_signals, "cyan", 11)
        self.btn_labels = UIButton(pygame.Rect(668, 53, 72, 28), "LABELS", self._toggle_labels, "cyan", 11)
        self.btn_detail = UIButton(pygame.Rect(744, 53, 108, 28), "DETAIL: HIGH", self._cycle_detail, "secondary", 11)
        self.btn_backprop_viz = UIButton(pygame.Rect(856, 53, 128, 28), "BACKPROP VIEW", self._toggle_backprop_mode, "secondary", 11)

        # --- Left Panel Tabs (x=18..260, y=92) ---
        self.btn_ltab_builder = UIButton(pygame.Rect(18, 92, 78, 24), "BUILDER", lambda: self._set_left_tab("BUILDER"), "cyan", 11)
        self.btn_ltab_train = UIButton(pygame.Rect(100, 92, 78, 24), "TRAINING", lambda: self._set_left_tab("TRAINING"), "secondary", 11)
        self.btn_ltab_files = UIButton(pygame.Rect(182, 92, 78, 24), "FILES", lambda: self._set_left_tab("FILES"), "secondary", 11)

        # --- Right Panel Tabs (x=1010..1262, y=92) ---
        self.btn_rtab_inspect = UIButton(pygame.Rect(1010, 92, 82, 24), "INSPECT", lambda: self._set_right_tab("INSPECT"), "cyan", 11)
        self.btn_rtab_params = UIButton(pygame.Rect(1096, 92, 82, 24), "PARAMS", lambda: self._set_right_tab("PARAMS"), "secondary", 11)
        self.btn_rtab_stats = UIButton(pygame.Rect(1182, 92, 80, 24), "STATS", lambda: self._set_right_tab("STATS"), "secondary", 11)

        # --- Bottom Computation Timeline Controls (x=20..744, y=596) ---
        self.btn_run_fwd = UIButton(pygame.Rect(20, 597, 118, 26), "FORWARD PASS", self._on_run_forward, "primary", 11)
        self.btn_step_prev = UIButton(pygame.Rect(142, 597, 56, 26), "< PREV", self.stepper.step_prev, "secondary", 11)
        self.btn_step_next = UIButton(pygame.Rect(202, 597, 68, 26), "STEP >", self.stepper.step_next, "cyan", 11)
        self.btn_step_pause = UIButton(pygame.Rect(274, 597, 68, 26), "PAUSE", self.stepper.toggle_pause, "secondary", 11)
        self.btn_replay_pass = UIButton(pygame.Rect(346, 597, 68, 26), "REPLAY", self.stepper.replay, "secondary", 11)
        self.btn_show_all = UIButton(pygame.Rect(418, 597, 74, 26), "ALL", self.stepper.show_complete, "secondary", 11)
        self.btn_spd_half = UIButton(pygame.Rect(528, 597, 46, 26), "0.5x", lambda: self._set_stepper_speed(0.5), "secondary", 10)
        self.btn_spd_1 = UIButton(pygame.Rect(578, 597, 42, 26), "1x", lambda: self._set_stepper_speed(1.0), "primary", 10)
        self.btn_spd_2 = UIButton(pygame.Rect(624, 597, 42, 26), "2x", lambda: self._set_stepper_speed(2.0), "secondary", 10)
        self.btn_spd_4 = UIButton(pygame.Rect(670, 597, 42, 26), "4x", lambda: self._set_stepper_speed(4.0), "secondary", 10)

        self._static_buttons: tuple[UIButton, ...] = (
            self.btn_mode_a,
            self.btn_mode_b,
            self.btn_back,
            self.btn_zoom_in,
            self.btn_zoom_out,
            self.btn_fit,
            self.btn_reset_cam,
            self.btn_center,
            self.btn_find_prev,
            self.btn_find_next,
            self.btn_weights,
            self.btn_signals,
            self.btn_labels,
            self.btn_detail,
            self.btn_backprop_viz,
            self.btn_ltab_builder,
            self.btn_ltab_train,
            self.btn_ltab_files,
            self.btn_rtab_inspect,
            self.btn_rtab_params,
            self.btn_rtab_stats,
            self.btn_run_fwd,
            self.btn_step_prev,
            self.btn_step_next,
            self.btn_step_pause,
            self.btn_replay_pass,
            self.btn_show_all,
            self.btn_spd_half,
            self.btn_spd_1,
            self.btn_spd_2,
            self.btn_spd_4,
        )

    def _set_notice(self, text: str, duration: float = 3.2) -> None:
        self._notice = text
        self._notice_timer = duration

    def _on_switch_to_neat(self) -> None:
        self.dnn_manager.stop_training()
        self.on_switch_neat()

    def _on_back_clicked(self) -> None:
        self.dnn_manager.stop_training()
        self.on_back()

    def _set_left_tab(self, tab: str) -> None:
        self._left_tab = tab

    def _set_right_tab(self, tab: str) -> None:
        self._right_tab = tab

    def _zoom_in(self) -> None:
        self.camera.zoom_at(self.CANVAS_RECT.center, self.CANVAS_RECT, 1.22)

    def _zoom_out(self) -> None:
        self.camera.zoom_at(self.CANVAS_RECT.center, self.CANVAS_RECT, 1.0 / 1.22)

    def _fit_camera(self, immediate: bool = False) -> None:
        layout = self.renderer.get_layout(self.dnn_manager.model.summarize())
        self.camera.fit_to_bounds(layout.bounds, self.CANVAS_RECT, immediate=immediate)

    def _center_selected(self) -> None:
        nid = self.renderer.selected_neuron_id
        layout = self.renderer.get_layout(self.dnn_manager.model.summarize())
        if nid is None:
            if len(layout.positions) > 0:
                self.renderer.selected_neuron_id = 0
                nid = 0
                self._set_notice("Selected Neuron #0 and centered view.", 2.0)
            else:
                self._fit_camera(False)
                return
        if 0 <= nid < len(layout.positions):
            self.camera.center_on((float(layout.positions[nid, 0]), float(layout.positions[nid, 1])))

    def _cycle_neuron(self, step: int) -> None:
        total = self.dnn_manager.model.total_neurons
        if total <= 0:
            return
        cur = 0 if self.renderer.selected_neuron_id is None else self.renderer.selected_neuron_id
        nxt = (cur + step) % total
        self.renderer.selected_neuron_id = nxt
        self.renderer.selected_connection = None
        self._right_tab = "INSPECT"
        self._center_selected()

    def _toggle_weights(self) -> None:
        self.renderer.show_weights = not self.renderer.show_weights
        self.renderer.invalidate_edge_cache()

    def _toggle_signals(self) -> None:
        self.renderer.show_signals = not self.renderer.show_signals

    def _toggle_labels(self) -> None:
        self.renderer.show_labels = not self.renderer.show_labels

    def _cycle_detail(self) -> None:
        order = ("HIGH", "MED", "LOW")
        idx = order.index(self.renderer.detail_level)
        self.renderer.detail_level = order[(idx + 1) % len(order)]
        self.renderer.invalidate_edge_cache()

    def _toggle_backprop_mode(self) -> None:
        self.stepper.backprop_mode = not self.stepper.backprop_mode
        self._set_notice(
            "Backpropagation visualization mode active." if self.stepper.backprop_mode else "Forward pass step mode active.",
            2.5,
        )

    def _set_stepper_speed(self, spd: float) -> None:
        self.stepper.speed = float(spd)

    def _on_run_forward(self) -> None:
        self.stepper.backprop_mode = False
        self._sample_index += 1
        trace = self.dnn_manager.run_sample_forward_pass(sample_index=self._sample_index)
        self._last_trace_step = trace.step_id
        self.stepper.load_trace(trace, auto_play=True, show_all=False)

    def _sync_after_arch_change(self, notice: str | None = None, fit: bool = True) -> None:
        """Immediately synchronize stepper trace, layout, selection, and camera after model rebuild."""
        snap = self.dnn_manager.get_snapshot()
        self.renderer.selected_neuron_id = None
        self.renderer.selected_connection = None
        self.renderer.hovered_neuron_id = None
        self.renderer.hovered_connection = None
        self.renderer.invalidate_edge_cache()
        self._last_dims = snap.summary.dimensions
        self._param_layer_idx = max(0, min(self._param_layer_idx, max(0, len(snap.layer_stats) - 1)))
        self.stepper.load_trace(snap.forward_trace, auto_play=False, show_all=True)
        self._last_trace_step = snap.forward_trace.step_id if snap.forward_trace else -1
        if fit:
            self._fit_camera(immediate=False)
        if notice:
            self._set_notice(notice, 2.5)

    def _select_preset(self, preset_key: str) -> None:
        arch = build_preset_architecture(preset_key)
        self.dnn_manager.set_architecture(arch)
        self._layer_scroll = 0
        self._sync_after_arch_change(f"Loaded preset: {arch.name}", fit=True)

    def _cycle_weight_init(self) -> None:
        arch = self.dnn_manager.architecture.clone()
        idx = SUPPORTED_WEIGHT_INITS.index(arch.weight_init)
        arch.weight_init = SUPPORTED_WEIGHT_INITS[(idx + 1) % len(SUPPORTED_WEIGHT_INITS)]
        self.dnn_manager.set_architecture(arch, rebuild_dataset=False)
        self._sync_after_arch_change(f"Weight init: {arch.weight_init.upper()}", fit=False)

    def _cycle_bias_init(self) -> None:
        arch = self.dnn_manager.architecture.clone()
        idx = SUPPORTED_BIAS_INITS.index(arch.bias_init)
        arch.bias_init = SUPPORTED_BIAS_INITS[(idx + 1) % len(SUPPORTED_BIAS_INITS)]
        self.dnn_manager.set_architecture(arch, rebuild_dataset=False)
        self._sync_after_arch_change(f"Bias init: {arch.bias_init}", fit=False)

    def _add_hidden_layer(self) -> None:
        arch = self.dnn_manager.architecture.clone()
        if len(arch.layers) >= 10:
            self._set_notice("Maximum 9 hidden layers reached.", 2.5)
            return
        arch.add_hidden_layer(neurons=16, activation="relu")
        self.dnn_manager.set_architecture(arch, rebuild_dataset=False)
        self._sync_after_arch_change("Added hidden layer (16 neurons).", fit=True)

    def _remove_hidden_layer(self, dense_idx: int) -> None:
        arch = self.dnn_manager.architecture.clone()
        if arch.remove_hidden_layer(dense_idx):
            self.dnn_manager.set_architecture(arch, rebuild_dataset=False)
            self._sync_after_arch_change("Removed hidden layer.", fit=True)
        else:
            self._set_notice("At least output layer must remain.", 2.0)

    def _resize_layer(self, full_layer_idx: int, delta: int) -> None:
        arch = self.dnn_manager.architecture.clone()
        arch.resize_layer(full_layer_idx, delta, relative=True)
        rebuild_ds = full_layer_idx == 0 or full_layer_idx == len(arch.layers)
        self.dnn_manager.set_architecture(arch, rebuild_dataset=rebuild_ds)
        self._sync_after_arch_change(fit=True)

    def _cycle_layer_act(self, dense_idx: int) -> None:
        arch = self.dnn_manager.architecture.clone()
        if 0 <= dense_idx < len(arch.layers):
            act = arch.cycle_layer_activation(dense_idx, step=1)
            self.dnn_manager.set_architecture(arch, rebuild_dataset=False)
            self._sync_after_arch_change(f"Layer {dense_idx + 1} activation -> {act.upper()}", fit=False)

    def handle_event(self, event: pygame.event.Event, mouse_pos: tuple[int, int]) -> bool:
        try:
            for btn in self._static_buttons:
                if btn.handle_event(event, mouse_pos):
                    return True

            # Dynamic hitboxes inside builder/training/files/inspector panels
            if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                for rect, callback in list(self._dynamic_hitboxes):
                    if rect.collidepoint(mouse_pos):
                        callback()
                        return True
        except Exception as exc:
            self._set_notice(f"Action blocked: {exc}", 4.5)
            return True

        # Mousewheel zoom on center canvas (or layer list scroll on left panel)
        if event.type == pygame.MOUSEWHEEL:
            if self.CANVAS_RECT.collidepoint(mouse_pos):
                factor = 1.15 if event.y > 0 else (1.0 / 1.15)
                self.camera.zoom_at(mouse_pos, self.CANVAS_RECT, factor)
                return True
            if self.LEFT_PANEL_RECT.collidepoint(mouse_pos) and self._left_tab == "BUILDER":
                self._layer_scroll = max(0, self._layer_scroll - event.y)
                return True

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.CANVAS_RECT.collidepoint(mouse_pos):
                self.camera.start_drag(mouse_pos)
                self._drag_start_pos = mouse_pos
                return True

        if event.type == pygame.MOUSEMOTION and self.camera.dragging:
            self.camera.update_drag(mouse_pos)
            return True

        if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            was_dragging = self.camera.dragging
            self.camera.stop_drag()
            if was_dragging and self.CANVAS_RECT.collidepoint(mouse_pos):
                if math.hypot(mouse_pos[0] - self._drag_start_pos[0], mouse_pos[1] - self._drag_start_pos[1]) < 5.0:
                    layout = self.renderer.get_layout(self.dnn_manager.model.summarize())
                    if self.renderer.handle_click(
                        mouse_pos,
                        self.CANVAS_RECT,
                        self.camera,
                        self.dnn_manager.model,
                        layout,
                    ):
                        self._right_tab = "INSPECT"
                return True

        if event.type == pygame.KEYDOWN and not event.repeat:
            if event.key == pygame.K_ESCAPE:
                self._on_back_clicked()
                return True
            if event.key == pygame.K_f:
                self._fit_camera(False)
                return True
            if event.key == pygame.K_SPACE:
                self.stepper.step_next()
                return True
            if event.key == pygame.K_LEFT:
                self._cycle_neuron(-1)
                return True
            if event.key == pygame.K_RIGHT:
                self._cycle_neuron(1)
                return True

        return False

    def update(self, dt: float, mouse_pos: tuple[int, int]) -> None:
        if self._notice_timer > 0.0:
            self._notice_timer = max(0.0, self._notice_timer - dt)

        snap = self.dnn_manager.get_snapshot()

        # Sync forward trace when training or architecture changes produce a fresh pass
        dims_changed = self._last_dims != snap.summary.dimensions
        trace_stale = not self.stepper.trace_matches_dimensions(snap.summary.dimensions)
        if dims_changed or trace_stale:
            self._sync_after_arch_change(fit=dims_changed)
        elif snap.forward_trace is not None and snap.forward_trace.step_id != self._last_trace_step:
            self._last_trace_step = snap.forward_trace.step_id
            # During active training keep view updated continuously without interrupting playback
            if not self.stepper.playing:
                self.stepper.load_trace(snap.forward_trace, auto_play=False, show_all=True)

        # Update dynamic button styles
        self.btn_weights.variant = "cyan" if self.renderer.show_weights else "secondary"
        self.btn_signals.variant = "cyan" if self.renderer.show_signals else "secondary"
        self.btn_labels.variant = "cyan" if self.renderer.show_labels else "secondary"
        self.btn_detail.label = f"DETAIL: {self.renderer.detail_level}"
        self.btn_backprop_viz.variant = "primary" if self.stepper.backprop_mode else "secondary"

        self.btn_ltab_builder.variant = "cyan" if self._left_tab == "BUILDER" else "secondary"
        self.btn_ltab_train.variant = "cyan" if self._left_tab == "TRAINING" else "secondary"
        self.btn_ltab_files.variant = "cyan" if self._left_tab == "FILES" else "secondary"

        self.btn_rtab_inspect.variant = "cyan" if self._right_tab == "INSPECT" else "secondary"
        self.btn_rtab_params.variant = "cyan" if self._right_tab == "PARAMS" else "secondary"
        self.btn_rtab_stats.variant = "cyan" if self._right_tab == "STATS" else "secondary"

        self.btn_step_pause.label = "RESUME" if self.stepper.paused else "PAUSE"
        for btn, spd in ((self.btn_spd_half, 0.5), (self.btn_spd_1, 1.0), (self.btn_spd_2, 2.0), (self.btn_spd_4, 4.0)):
            btn.variant = "primary" if abs(self.stepper.speed - spd) < 1e-6 else "secondary"

        for btn in self._static_buttons:
            btn.update(mouse_pos, dt)

        self.stepper.update(dt)
        self.camera.update(dt, smooth=True)
        self.renderer.update(dt, self.stepper.playing)

        layout = self.renderer.get_layout(snap.summary)
        self.renderer.update_hover(mouse_pos, self.CANVAS_RECT, self.camera, self.dnn_manager.model, layout)

    def draw(self, surface: pygame.Surface, typo: Typography, mouse_pos: tuple[int, int]) -> None:
        self._dynamic_hitboxes = []
        snap = self.dnn_manager.get_snapshot()

        surface.fill(THEME.BG_DEEP_NAVY)
        self._draw_top_bar(surface, typo, snap)
        self._draw_toolbar(surface, typo, snap)
        self._draw_left_panel(surface, typo, snap)
        self._draw_center_canvas(surface, typo, snap, mouse_pos)
        self._draw_right_panel(surface, typo, snap)
        self._draw_bottom_timeline(surface, typo, snap)
        self._draw_bottom_loss(surface, typo, snap)

    def _draw_top_bar(self, surface: pygame.Surface, typo: Typography, snap: DNNTrainingSnapshot) -> None:
        draw_glass_panel(surface, self.TOP_BAR_RECT, alpha=242, radius=10, border_width=1)
        self.btn_mode_a.draw(surface, typo)
        self.btn_mode_b.draw(surface, typo)

        badge = pygame.Rect(260, 14, 246, 26)
        pygame.draw.rect(surface, (28, 22, 54), badge, border_radius=8)
        pygame.draw.rect(surface, THEME.VIOLET_GLOW, badge, 1, border_radius=8)
        typo.draw_text(
            surface,
            "INDEPENDENT DNN EXPLORER (NOT FLAPPY AI)",
            badge.center,
            size=9,
            color=THEME.VIOLET_GLOW,
            bold=True,
            align="center",
        )

        s = snap.summary
        metrics = [
            ("ARCHITECTURE", s.architecture_name[:22], THEME.CYAN_BRIGHT, 520),
            ("LAYERS", str(s.total_layers), THEME.TEXT_PRIMARY, 692),
            ("NEURONS", f"{s.total_neurons:,}", THEME.VIOLET_GLOW, 764),
            ("PARAMS", f"{s.trainable_parameters:,}", THEME.SUCCESS, 846),
        ]
        for lbl, val, col, mx in metrics:
            typo.draw_text(surface, lbl, (mx, 11), size=9, color=THEME.TEXT_MUTED, bold=True)
            typo.draw_text(surface, val, (mx, 23), size=13, color=col, bold=True, mono=(lbl != "ARCHITECTURE"))

        st_col = {
            DNNTrainingState.RUNNING: THEME.SUCCESS,
            DNNTrainingState.PAUSED: THEME.WARNING,
            DNNTrainingState.ERROR: THEME.DANGER,
            DNNTrainingState.COMPLETED: THEME.CYAN_BRIGHT,
        }.get(snap.state, THEME.TEXT_SECONDARY)
        st_rect = pygame.Rect(942, 13, 112, 28)
        pygame.draw.rect(surface, THEME.PANEL_BG_ALT, st_rect, border_radius=8)
        pygame.draw.rect(surface, st_col, st_rect, 1, border_radius=8)
        typo.draw_text(surface, snap.state.value, st_rect.center, size=11, color=st_col, bold=True, align="center")

        typo.draw_text(
            surface,
            f"EP {snap.epoch}/{snap.total_epochs}",
            (1066, self.TOP_BAR_RECT.centery),
            size=11,
            color=THEME.TEXT_SECONDARY,
            mono=True,
            align="midleft",
        )
        self.btn_back.draw(surface, typo)

    def _draw_toolbar(self, surface: pygame.Surface, typo: Typography, snap: DNNTrainingSnapshot) -> None:
        draw_glass_panel(surface, self.TOOLBAR_RECT, alpha=235, radius=8, border_width=1)
        for btn in (
            self.btn_zoom_in,
            self.btn_zoom_out,
            self.btn_fit,
            self.btn_reset_cam,
            self.btn_center,
            self.btn_find_prev,
            self.btn_find_next,
            self.btn_weights,
            self.btn_signals,
            self.btn_labels,
            self.btn_detail,
            self.btn_backprop_viz,
        ):
            btn.draw(surface, typo)

        sel_id = self.renderer.selected_neuron_id
        find_txt = f"FIND #{sel_id}/{snap.summary.total_neurons - 1}" if sel_id is not None else f"FIND #0..{snap.summary.total_neurons - 1}"
        typo.draw_text(surface, find_txt, (366, self.TOOLBAR_RECT.centery), size=11, color=THEME.CYAN_BRIGHT, mono=True, align="midleft")

        msg = self._notice if self._notice_timer > 0.0 else snap.status_message
        if len(msg) > 34:
            msg = msg[:31] + "..."
        typo.draw_text(surface, msg, (1256, self.TOOLBAR_RECT.centery), size=10, color=THEME.TEXT_SECONDARY, align="midright")

    def _add_mini_btn(
        self,
        surface: pygame.Surface,
        typo: Typography,
        rect: pygame.Rect,
        text: str,
        callback: Callable[[], None],
        active: bool = False,
        danger: bool = False,
        font_size: int = 10,
    ) -> None:
        bg = THEME.VIOLET_PRIMARY if active else ((120, 28, 54) if danger else THEME.PANEL_BG_ALT)
        border = THEME.CYAN_BRIGHT if active else (THEME.DANGER if danger else THEME.PANEL_BORDER_BRIGHT)
        pygame.draw.rect(surface, bg, rect, border_radius=6)
        pygame.draw.rect(surface, border, rect, 1, border_radius=6)
        typo.draw_text(surface, text, rect.center, size=font_size, color=THEME.TEXT_PRIMARY, bold=active, align="center")
        self._dynamic_hitboxes.append((rect, callback))

    def _draw_left_panel(self, surface: pygame.Surface, typo: Typography, snap: DNNTrainingSnapshot) -> None:
        rect = self.LEFT_PANEL_RECT
        draw_glass_panel(surface, rect, alpha=238, radius=12, border_width=1)
        self.btn_ltab_builder.draw(surface, typo)
        self.btn_ltab_train.draw(surface, typo)
        self.btn_ltab_files.draw(surface, typo)

        if self._left_tab == "BUILDER":
            self._draw_builder_tab(surface, typo, snap)
        elif self._left_tab == "TRAINING":
            self._draw_training_tab(surface, typo, snap)
        else:
            self._draw_files_tab(surface, typo, snap)

    def _draw_builder_tab(self, surface: pygame.Surface, typo: Typography, snap: DNNTrainingSnapshot) -> None:
        arch = self.dnn_manager.architecture
        x0 = self.LEFT_PANEL_RECT.left + 10
        y = 124
        typo.draw_text(surface, "PRESET ARCHITECTURES", (x0, y), size=10, color=THEME.CYAN_BRIGHT, bold=True)
        y += 16

        preset_labels = (
            ("small", "Small"),
            ("medium", "Medium"),
            ("large", "Large"),
            ("very_deep", "Very Deep"),
            ("custom", "Custom"),
        )
        px = x0
        for i, (pkey, plbl) in enumerate(preset_labels):
            bw = 74 if i < 3 else 113
            ry = y if i < 3 else y + 26
            if i == 3:
                px = x0
            r = pygame.Rect(px, ry, bw, 22)
            self._add_mini_btn(
                surface,
                typo,
                r,
                plbl,
                lambda k=pkey: self._select_preset(k),
                active=(arch.preset_key == pkey),
            )
            px += bw + 6
        y += 54

        # Initialization settings
        self._add_mini_btn(
            surface,
            typo,
            pygame.Rect(x0, y, 114, 22),
            f"W-Init: {arch.weight_init.upper()}",
            self._cycle_weight_init,
            font_size=9,
        )
        self._add_mini_btn(
            surface,
            typo,
            pygame.Rect(x0 + 120, y, 114, 22),
            f"B-Init: {arch.bias_init[:6].upper()}",
            self._cycle_bias_init,
            font_size=9,
        )
        y += 30

        # Layer header + Add button
        typo.draw_text(surface, "LAYER STACK", (x0, y + 4), size=10, color=THEME.VIOLET_GLOW, bold=True)
        self._add_mini_btn(surface, typo, pygame.Rect(x0 + 134, y, 100, 22), "+ ADD LAYER", self._add_hidden_layer, active=True, font_size=10)
        y += 28

        # Compact rows for Input + Dense layers
        all_rows = [("Input", arch.input_size, "linear", 0, False)] + [
            (l.name, l.neurons, l.activation, idx + 1, not l.is_output)
            for idx, l in enumerate(arch.layers)
        ]
        max_visible = 7
        max_scroll = max(0, len(all_rows) - max_visible)
        self._layer_scroll = max(0, min(self._layer_scroll, max_scroll))
        visible = all_rows[self._layer_scroll : self._layer_scroll + max_visible]

        for row_name, neurons, act_name, full_idx, removable in visible:
            row_box = pygame.Rect(x0, y, 234, 26)
            pygame.draw.rect(surface, (16, 22, 40), row_box, border_radius=6)
            pygame.draw.rect(surface, THEME.PANEL_BORDER, row_box, 1, border_radius=6)
            short_n = row_name.replace("Hidden ", "H")
            typo.draw_text(surface, short_n, (x0 + 6, y + 13), size=10, color=THEME.TEXT_PRIMARY, bold=True, align="midleft")
            typo.draw_text(surface, f"{neurons}", (x0 + 54, y + 13), size=11, color=THEME.CYAN_BRIGHT, bold=True, mono=True, align="midleft")

            delta_step = 4 if neurons >= 12 else 1
            self._add_mini_btn(surface, typo, pygame.Rect(x0 + 82, y + 3, 22, 20), "-", lambda fi=full_idx, ds=delta_step: self._resize_layer(fi, -ds), font_size=11)
            self._add_mini_btn(surface, typo, pygame.Rect(x0 + 106, y + 3, 22, 20), "+", lambda fi=full_idx, ds=delta_step: self._resize_layer(fi, ds), font_size=11)

            if full_idx == 0:
                typo.draw_text(surface, "RAW IN", (x0 + 136, y + 13), size=9, color=THEME.TEXT_MUTED, mono=True, align="midleft")
            else:
                dense_i = full_idx - 1
                act_short = {"leaky_relu": "LReLU", "sigmoid": "Sigm", "softmax": "Softm", "linear": "Lin"}.get(act_name, act_name.upper())
                self._add_mini_btn(surface, typo, pygame.Rect(x0 + 132, y + 3, 62, 20), act_short, lambda di=dense_i: self._cycle_layer_act(di), font_size=9)
                if removable:
                    self._add_mini_btn(surface, typo, pygame.Rect(x0 + 198, y + 3, 30, 20), "X", lambda di=dense_i: self._remove_hidden_layer(di), danger=True, font_size=9)
            y += 30

        # Scroll / Dimensions summary footer
        dims_str = "-".join(str(d) for d in snap.summary.dimensions)
        if len(dims_str) > 32:
            dims_str = dims_str[:29] + "..."
        typo.draw_text(surface, f"Dims: {dims_str}", (x0, self.LEFT_PANEL_RECT.bottom - 20), size=10, color=THEME.TEXT_SECONDARY, mono=True)
        if len(all_rows) > max_visible:
            self._add_mini_btn(surface, typo, pygame.Rect(x0 + 186, self.LEFT_PANEL_RECT.bottom - 24, 22, 18), "^", lambda: setattr(self, "_layer_scroll", max(0, self._layer_scroll - 1)), font_size=10)
            self._add_mini_btn(surface, typo, pygame.Rect(x0 + 212, self.LEFT_PANEL_RECT.bottom - 24, 22, 18), "v", lambda: setattr(self, "_layer_scroll", min(max_scroll, self._layer_scroll + 1)), font_size=10)

    def _draw_training_tab(self, surface: pygame.Surface, typo: Typography, snap: DNNTrainingSnapshot) -> None:
        x0 = self.LEFT_PANEL_RECT.left + 10
        y = 124
        cfg = snap.config

        typo.draw_text(surface, "SYNTHETIC DATASET", (x0, y), size=10, color=THEME.CYAN_BRIGHT, bold=True)
        y += 16
        for i, ds in enumerate(SUPPORTED_DATASETS):
            r = pygame.Rect(x0 + i * 79, y, 75, 22)
            self._add_mini_btn(surface, typo, r, ds.upper(), lambda d=ds: self.dnn_manager.update_config(dataset_name=d), active=(cfg.dataset_name == ds), font_size=9)
        y += 30

        typo.draw_text(surface, "LOSS FUNCTION", (x0, y), size=10, color=THEME.CYAN_BRIGHT, bold=True)
        y += 16
        for i, lf in enumerate(SUPPORTED_LOSSES):
            r = pygame.Rect(x0 + i * 79, y, 75, 22)
            self._add_mini_btn(surface, typo, r, lf.upper(), lambda l=lf: self.dnn_manager.update_config(loss_name=l), active=(cfg.loss_name == lf), font_size=10)
        y += 30

        typo.draw_text(surface, "OPTIMIZER", (x0, y), size=10, color=THEME.CYAN_BRIGHT, bold=True)
        y += 16
        opt_lbls = {"adam": "ADAM", "sgd_momentum": "MOMENTUM", "sgd": "SGD"}
        for i, opt in enumerate(SUPPORTED_OPTIMIZERS):
            r = pygame.Rect(x0 + i * 79, y, 75, 22)
            self._add_mini_btn(surface, typo, r, opt_lbls[opt], lambda o=opt: self.dnn_manager.update_config(optimizer_name=o), active=(cfg.optimizer_name == opt), font_size=9)
        y += 32

        # Learning rate & Batch size
        typo.draw_text(surface, f"LR: {cfg.learning_rate:.4f}", (x0, y + 4), size=11, color=THEME.TEXT_PRIMARY, mono=True)
        self._add_mini_btn(surface, typo, pygame.Rect(x0 + 132, y, 48, 22), "LR / 2", lambda: self.dnn_manager.update_config(learning_rate=cfg.learning_rate * 0.5), font_size=9)
        self._add_mini_btn(surface, typo, pygame.Rect(x0 + 184, y, 48, 22), "LR x 2", lambda: self.dnn_manager.update_config(learning_rate=cfg.learning_rate * 2.0), font_size=9)
        y += 28

        typo.draw_text(surface, f"Batch: {cfg.batch_size}  Epochs: {cfg.epochs}", (x0, y + 4), size=10, color=THEME.TEXT_SECONDARY, mono=True)
        self._add_mini_btn(surface, typo, pygame.Rect(x0 + 184, y, 48, 22), "+20 EP", lambda: self.dnn_manager.update_config(epochs=cfg.epochs + 20), font_size=9)
        y += 34

        # Action Controls
        is_run = snap.state == DNNTrainingState.RUNNING
        is_pause = snap.state == DNNTrainingState.PAUSED
        self._add_mini_btn(
            surface,
            typo,
            pygame.Rect(x0, y, 114, 28),
            "PAUSE" if is_run else ("RESUME" if is_pause else "TRAIN"),
            self.dnn_manager.pause_training if is_run else (self.dnn_manager.resume_training if is_pause else self.dnn_manager.start_training),
            active=True,
            font_size=11,
        )
        self._add_mini_btn(surface, typo, pygame.Rect(x0 + 120, y, 114, 28), "STOP", self.dnn_manager.stop_training, danger=True, font_size=11)
        y += 34

        self._add_mini_btn(surface, typo, pygame.Rect(x0, y, 114, 26), "STEP BATCH", self.dnn_manager.step_one_batch, font_size=10)
        self._add_mini_btn(surface, typo, pygame.Rect(x0 + 120, y, 114, 26), "STEP EPOCH", self.dnn_manager.step_one_epoch, font_size=10)
        y += 36

        # Live Metrics Box
        box = pygame.Rect(x0, y, 234, 112)
        pygame.draw.rect(surface, (14, 19, 36), box, border_radius=8)
        pygame.draw.rect(surface, THEME.PANEL_BORDER, box, 1, border_radius=8)
        tr_l = f"{snap.train_loss:.4f}" if snap.train_loss is not None else "-"
        va_l = f"{snap.val_loss:.4f}" if snap.val_loss is not None else "-"
        tr_a = f"{snap.train_acc * 100:.1f}%" if snap.train_acc is not None else "N/A"
        va_a = f"{snap.val_acc * 100:.1f}%" if snap.val_acc is not None else "N/A"
        lines = (
            ("EPOCH", f"{snap.epoch} / {snap.total_epochs}", THEME.VIOLET_GLOW),
            ("TRAIN LOSS", tr_l, THEME.CYAN_BRIGHT),
            ("VAL LOSS", va_l, THEME.WARNING),
            ("TRAIN / VAL ACC", f"{tr_a} / {va_a}", THEME.SUCCESS),
            ("OPTIM STEPS", f"{snap.step_count}", THEME.TEXT_PRIMARY),
        )
        for idx, (k, v, col) in enumerate(lines):
            ly = box.top + 8 + idx * 20
            typo.draw_text(surface, k, (box.left + 8, ly), size=10, color=THEME.TEXT_MUTED, bold=True)
            typo.draw_text(surface, v, (box.right - 8, ly), size=10, color=col, bold=True, mono=True, align="topright")

    def _draw_files_tab(self, surface: pygame.Surface, typo: Typography, snap: DNNTrainingSnapshot) -> None:
        x0 = self.LEFT_PANEL_RECT.left + 10
        y = 124
        typo.draw_text(surface, "SAVE & REPRODUCIBILITY", (x0, y), size=10, color=THEME.CYAN_BRIGHT, bold=True)
        y += 18

        def _do_save() -> None:
            p = self.storage.save_model(self.dnn_manager)
            self._set_notice(f"Saved model: {p.name}", 3.5)

        def _do_load_latest() -> None:
            try:
                info = self.storage.load_model(self.dnn_manager)
                self.renderer.selected_neuron_id = None
                self.renderer.selected_connection = None
                self.renderer.invalidate_edge_cache()
                self._fit_camera(False)
                self._set_notice(f"Loaded {info.name} ({info.epochs_trained} ep)", 3.5)
            except Exception as exc:
                self._set_notice(f"Load error: {exc}", 4.0)

        def _do_export() -> None:
            p = self.storage.export_architecture_summary(self.dnn_manager)
            self._set_notice(f"Exported summary: {p.name}", 3.5)

        self._add_mini_btn(
            surface,
            typo,
            pygame.Rect(x0, y, 234, 28),
            "SAVE ARCHITECTURE + WEIGHTS",
            self._safe_action(_do_save),
            active=True,
            font_size=10,
        )
        y += 34
        self._add_mini_btn(surface, typo, pygame.Rect(x0, y, 114, 26), "LOAD LATEST", self._safe_action(_do_load_latest), font_size=10)
        self._add_mini_btn(surface, typo, pygame.Rect(x0 + 120, y, 114, 26), "EXPORT .MD", self._safe_action(_do_export), font_size=10)
        y += 36

        typo.draw_text(surface, "SAVED MODELS (CLICK TO LOAD)", (x0, y), size=9, color=THEME.TEXT_MUTED, bold=True)
        y += 16
        saved = self.storage.list_saved_models()[:8]
        if not saved:
            typo.draw_text(surface, "No saved DNN models yet.", (x0, y + 12), size=10, color=THEME.TEXT_MUTED)
            return
        for info in saved:
            dims_s = "-".join(str(d) for d in info.dimensions)
            if len(dims_s) > 18:
                dims_s = dims_s[:15] + "..."
            lbl = f"{info.name[:12]} [{dims_s}] ({info.epochs_trained}ep)"
            self._add_mini_btn(
                surface,
                typo,
                pygame.Rect(x0, y, 234, 24),
                lbl,
                self._safe_action(lambda p=info.path, n=info.name: self._load_model_path(p, n)),
                font_size=9,
            )
            y += 28

    def _safe_action(self, fn: Callable[[], None]) -> Callable[[], None]:
        def _wrapped() -> None:
            try:
                fn()
            except Exception as exc:
                self._set_notice(f"Error: {exc}", 4.5)
        return _wrapped

    def _load_model_path(self, path, name: str) -> None:
        info = self.storage.load_model(self.dnn_manager, path)
        self._layer_scroll = 0
        self._sync_after_arch_change(f"Loaded {info.name} ({info.epochs_trained} ep)", fit=True)

    def _draw_center_canvas(
        self,
        surface: pygame.Surface,
        typo: Typography,
        snap: DNNTrainingSnapshot,
        mouse_pos: tuple[int, int],
    ) -> None:
        self.renderer.render(
            surface=surface,
            viewport_rect=self.CANVAS_RECT,
            camera=self.camera,
            model=self.dnn_manager.model,
            trace=snap.forward_trace,
            stepper=self.stepper,
            typo=typo,
            mouse_pos=mouse_pos,
            epoch_step_token=snap.step_count + snap.epoch * 10000,
        )

        # Active stepper / backprop stage badge in bottom-left of center canvas
        st = self.stepper.active_stage
        if self.stepper.backprop_mode:
            title, formula = self.stepper.BACKPROP_STAGES[self.stepper.backprop_stage_index]
            badge_txt = f"BACKPROP STAGE {self.stepper.backprop_stage_index + 1}/8: {title}  |  {formula}"
            b_col = (244, 114, 182)
        elif st is not None:
            badge_txt = f"STEP {st.stage_index + 1}/{len(self.stepper.stages)}: {st.title}  |  {st.formula}"
            b_col = THEME.CYAN_BRIGHT
        else:
            badge_txt = "READY"
            b_col = THEME.TEXT_SECONDARY

        pill = pygame.Rect(self.CANVAS_RECT.left + 12, self.CANVAS_RECT.bottom - 34, min(680, len(badge_txt) * 7 + 24), 24)
        ps = pygame.Surface(pill.size, pygame.SRCALPHA)
        pygame.draw.rect(ps, (12, 18, 36, 220), ps.get_rect(), border_radius=7)
        pygame.draw.rect(ps, (*b_col, 210), ps.get_rect(), 1, border_radius=7)
        surface.blit(ps, pill.topleft)
        typo.draw_text(surface, badge_txt, (pill.left + 10, pill.centery), size=10, color=b_col, mono=True, bold=True, align="midleft")

    def _draw_right_panel(self, surface: pygame.Surface, typo: Typography, snap: DNNTrainingSnapshot) -> None:
        rect = self.RIGHT_PANEL_RECT
        draw_glass_panel(surface, rect, alpha=238, radius=12, border_width=1)
        self.btn_rtab_inspect.draw(surface, typo)
        self.btn_rtab_params.draw(surface, typo)
        self.btn_rtab_stats.draw(surface, typo)

        if self._right_tab == "INSPECT":
            self._draw_inspect_tab(surface, typo, snap)
        elif self._right_tab == "PARAMS":
            self._draw_params_tab(surface, typo, snap)
        else:
            self._draw_stats_tab(surface, typo, snap)

    def _draw_inspect_tab(self, surface: pygame.Surface, typo: Typography, snap: DNNTrainingSnapshot) -> None:
        x0 = self.RIGHT_PANEL_RECT.left + 10
        y = 124
        model = self.dnn_manager.model
        trace = snap.forward_trace

        if self.renderer.selected_neuron_id is not None and 0 <= self.renderer.selected_neuron_id < model.total_neurons:
            nid = self.renderer.selected_neuron_id
            l_idx, local_i = model.locate_neuron(nid)
            layer_id_lbl = "Input" if l_idx == 0 else ("Output" if l_idx == len(model.layers) else f"Hidden {l_idx}")

            typo.draw_text(surface, f"NEURON #{nid}", (x0, y), size=14, color=VIZ_THEME.SELECTION_GOLD, bold=True)
            typo.draw_text(surface, f"{layer_id_lbl} [idx {local_i}]", (self.RIGHT_PANEL_RECT.right - 12, y + 2), size=10, color=THEME.CYAN_BRIGHT, mono=True, align="topright")
            y += 22

            vals = self.stepper.neuron_values_for_full_layer(l_idx)
            a_str = f"{vals[local_i]:+.5f}" if (vals is not None and local_i < len(vals)) else "PENDING"
            if l_idx == 0:
                bias_str = "N/A (Input)"
                z_str = a_str
                act_fn = "identity"
                in_c = 0
                out_c = model.layers[0].out_dim
            else:
                dense = model.layers[l_idx - 1]
                bias_str = f"{dense.b[local_i]:+.5f}"
                z_arr = self.stepper.weighted_sums_for_dense_layer(l_idx - 1)
                z_str = f"{z_arr[local_i]:+.5f}" if (z_arr is not None and local_i < len(z_arr)) else "PENDING"
                act_fn = dense.activation_name.upper()
                in_c = dense.in_dim
                out_c = model.layers[l_idx].out_dim if l_idx < len(model.layers) else 0

            rows = (
                ("Layer ID", layer_id_lbl),
                ("Neuron Index", str(local_i)),
                ("Bias (b)", bias_str),
                ("Weighted In (z)", z_str),
                ("Activation", act_fn),
                ("Output (a=f(z))", a_str),
                ("Incoming Edges", str(in_c)),
                ("Outgoing Edges", str(out_c)),
            )
            for k, v in rows:
                typo.draw_text(surface, k, (x0, y), size=10, color=THEME.TEXT_MUTED)
                typo.draw_text(surface, v, (self.RIGHT_PANEL_RECT.right - 12, y), size=10, color=THEME.TEXT_PRIMARY, mono=True, align="topright")
                y += 18

            y += 6
            pygame.draw.line(surface, THEME.PANEL_BORDER, (x0, y), (self.RIGHT_PANEL_RECT.right - 12, y), 1)
            y += 8

            if l_idx > 0:
                dense = model.layers[l_idx - 1]
                prev_vals = trace.input_values if (trace is not None and l_idx == 1) else (
                    trace.layer_traces[l_idx - 2].activations if trace is not None else None
                )
                w_row = dense.W[local_i]
                typo.draw_text(surface, f"INCOMING WEIGHTS (TOP 9/{dense.in_dim})", (x0, y), size=9, color=THEME.CYAN_BRIGHT, bold=True)
                y += 16
                # Sort by |weight| descending so largest real drivers show cleanly without clutter
                order = np.argsort(-np.abs(w_row))[:9]
                s_src = model.layer_offsets[l_idx - 1]
                for src_local in order:
                    w = float(w_row[src_local])
                    has_prev = prev_vals is not None and int(src_local) < len(prev_vals)
                    c_str = f"{w * prev_vals[src_local]:+.3f}" if has_prev else "-"
                    col = VIZ_THEME.POS_CYAN if w >= 0 else VIZ_THEME.NEG_PINK
                    txt = f"#{s_src + int(src_local):<3} w={w:+.3f}  c={c_str}"
                    rect_item = pygame.Rect(x0, y - 1, 242, 16)
                    typo.draw_text(surface, txt, (x0 + 2, y), size=10, color=col, mono=True)
                    self._dynamic_hitboxes.append(
                        (rect_item, lambda sg=s_src + int(src_local), dg=nid: self._select_edge(sg, dg))
                    )
                    y += 17
            else:
                typo.draw_text(surface, "Input layer receives raw features.", (x0, y), size=10, color=THEME.TEXT_MUTED)
            return

        if self.renderer.selected_connection is not None:
            src_gid, dst_gid = self.renderer.selected_connection
            if 0 <= src_gid < model.total_neurons and 0 <= dst_gid < model.total_neurons:
                s_l, s_i = model.locate_neuron(src_gid)
                d_l, d_i = model.locate_neuron(dst_gid)
            else:
                self.renderer.selected_connection = None
                s_l, d_l, s_i, d_i = 0, -1, 0, 0
            if d_l == s_l + 1 and s_l < len(model.layers):
                dense = model.layers[s_l]
                w = float(dense.W[d_i, s_i])
                prev_vals = self.stepper.neuron_values_for_full_layer(s_l)
                src_a = float(prev_vals[s_i]) if (prev_vals is not None and s_i < len(prev_vals)) else None
                contrib = (w * src_a) if src_a is not None else None

                typo.draw_text(surface, f"EDGE #{src_gid} -> #{dst_gid}", (x0, y), size=13, color=VIZ_THEME.SELECTION_GOLD, bold=True)
                y += 22
                rows = (
                    ("Source Layer", f"L{s_l} [idx {s_i}]"),
                    ("Target Layer", f"L{d_l} ({dense.spec.name}) [idx {d_i}]"),
                    ("Current Weight", f"{w:+.6f}"),
                    ("Source Act (a)", f"{src_a:+.5f}" if src_a is not None else "PENDING"),
                    ("Contrib (w*a)", f"{contrib:+.5f}" if contrib is not None else "PENDING"),
                    ("Direction", f"L{s_l} -> L{d_l}"),
                    ("Status", "ENABLED"),
                )
                for k, v in rows:
                    typo.draw_text(surface, k, (x0, y), size=10, color=THEME.TEXT_MUTED)
                    typo.draw_text(surface, v, (self.RIGHT_PANEL_RECT.right - 12, y), size=10, color=THEME.TEXT_PRIMARY, mono=True, align="topright")
                    y += 18

                y += 8
                pygame.draw.line(surface, THEME.PANEL_BORDER, (x0, y), (self.RIGHT_PANEL_RECT.right - 12, y), 1)
                y += 10
                typo.draw_text(surface, "BACKPROP PARAMETER UPDATE", (x0, y), size=10, color=(244, 114, 182), bold=True)
                y += 18
                upd = snap.last_updates[s_l] if s_l < len(snap.last_updates) else None
                if upd is not None and upd.prev_W.shape == dense.W.shape:
                    pw = float(upd.prev_W[d_i, s_i])
                    gw = float(upd.grad_W[d_i, s_i])
                    uw = float(upd.updated_W[d_i, s_i])
                    urows = (
                        ("Prev Weight", f"{pw:+.6f}"),
                        ("Gradient dL/dw", f"{gw:+.6f}"),
                        ("Learning Rate", f"{upd.learning_rate:.5f}"),
                        ("Updated Weight", f"{uw:+.6f}"),
                        ("Actual Delta", f"{uw - pw:+.6f}"),
                    )
                    for k, v in urows:
                        typo.draw_text(surface, k, (x0, y), size=10, color=THEME.TEXT_MUTED)
                        typo.draw_text(surface, v, (self.RIGHT_PANEL_RECT.right - 12, y), size=10, color=THEME.CYAN_BRIGHT, mono=True, align="topright")
                        y += 18
                else:
                    typo.draw_text(surface, "Run STEP BATCH or TRAIN to see", (x0, y), size=10, color=THEME.TEXT_MUTED)
                    typo.draw_text(surface, "real gradient updates here.", (x0, y + 16), size=10, color=THEME.TEXT_MUTED)
                return

        typo.draw_text(surface, "NEURON & EDGE INSPECTOR", (x0, y), size=11, color=THEME.CYAN_BRIGHT, bold=True)
        typo.draw_text(surface, "Click any neuron or connection", (x0, y + 26), size=10, color=THEME.TEXT_SECONDARY)
        typo.draw_text(surface, "to inspect z = Wx + b, bias,", (x0, y + 44), size=10, color=THEME.TEXT_SECONDARY)
        typo.draw_text(surface, "activation, weights, and real", (x0, y + 62), size=10, color=THEME.TEXT_SECONDARY)
        typo.draw_text(surface, "gradient updates.", (x0, y + 80), size=10, color=THEME.TEXT_SECONDARY)

    def _select_edge(self, src_gid: int, dst_gid: int) -> None:
        self.renderer.selected_connection = (src_gid, dst_gid)
        self.renderer.selected_neuron_id = None

    def _draw_params_tab(self, surface: pygame.Surface, typo: Typography, snap: DNNTrainingSnapshot) -> None:
        x0 = self.RIGHT_PANEL_RECT.left + 10
        y = 124
        stats = snap.layer_stats
        if not stats:
            return
        self._param_layer_idx = max(0, min(self._param_layer_idx, len(stats) - 1))
        ls = stats[self._param_layer_idx]

        typo.draw_text(surface, f"LAYER {ls.layer_index + 1}/{len(stats)}: {ls.name}", (x0, y + 4), size=11, color=THEME.CYAN_BRIGHT, bold=True)
        self._add_mini_btn(surface, typo, pygame.Rect(x0 + 186, y, 24, 20), "<", lambda: setattr(self, "_param_layer_idx", (self._param_layer_idx - 1) % len(stats)), font_size=11)
        self._add_mini_btn(surface, typo, pygame.Rect(x0 + 214, y, 24, 20), ">", lambda: setattr(self, "_param_layer_idx", (self._param_layer_idx + 1) % len(stats)), font_size=11)
        y += 28

        rows = (
            ("Activation", ls.activation.upper()),
            ("Weight Matrix W", f"{ls.weight_shape}"),
            ("Bias Vector b", f"{ls.bias_shape}"),
            ("Min Weight", f"{ls.weight_min:+.5f}"),
            ("Max Weight", f"{ls.weight_max:+.5f}"),
            ("Mean Weight", f"{ls.weight_mean:+.5f}"),
            ("Std Dev", f"{ls.weight_std:.5f}"),
            ("Layer Params", f"{ls.param_count:,}"),
        )
        for k, v in rows:
            typo.draw_text(surface, k, (x0, y), size=10, color=THEME.TEXT_MUTED)
            typo.draw_text(surface, v, (self.RIGHT_PANEL_RECT.right - 12, y), size=10, color=THEME.TEXT_PRIMARY, mono=True, align="topright")
            y += 20

        y += 8
        pygame.draw.line(surface, THEME.PANEL_BORDER, (x0, y), (self.RIGHT_PANEL_RECT.right - 12, y), 1)
        y += 10
        layer = self.dnn_manager.model.layers[self._param_layer_idx]
        typo.draw_text(surface, "SAMPLE BIASES b[0..4]:", (x0, y), size=9, color=THEME.VIOLET_GLOW, bold=True)
        y += 15
        b_preview = ", ".join(f"{float(v):+.3f}" for v in layer.b[:5])
        typo.draw_text(surface, b_preview, (x0, y), size=9, color=THEME.TEXT_SECONDARY, mono=True)
        y += 20
        typo.draw_text(surface, "SAMPLE WEIGHTS W[0, 0..4]:", (x0, y), size=9, color=THEME.VIOLET_GLOW, bold=True)
        y += 15
        w_preview = ", ".join(f"{float(v):+.3f}" for v in layer.W[0, :5])
        typo.draw_text(surface, w_preview, (x0, y), size=9, color=THEME.TEXT_SECONDARY, mono=True)

    def _draw_stats_tab(self, surface: pygame.Surface, typo: Typography, snap: DNNTrainingSnapshot) -> None:
        x0 = self.RIGHT_PANEL_RECT.left + 10
        y = 124
        s = snap.summary
        dur_str = f"{snap.forward_trace.duration_ms:.3f} ms" if snap.forward_trace else "-"
        loss_str = f"{snap.train_loss:.5f}" if snap.train_loss is not None else "N/A (Untrained)"
        val_str = f"{snap.val_loss:.5f}" if snap.val_loss is not None else "N/A"
        mem_kb = s.estimated_memory_bytes / 1024.0
        mem_str = f"{mem_kb:.2f} KB" if mem_kb < 1024.0 else f"{mem_kb / 1024.0:.2f} MB"

        typo.draw_text(surface, "ARCHITECTURE STATISTICS", (x0, y), size=11, color=THEME.CYAN_BRIGHT, bold=True)
        y += 22
        rows = (
            ("Total Layers", str(s.total_layers)),
            ("Hidden Layers", str(s.hidden_layer_count)),
            ("Total Neurons", f"{s.total_neurons:,}"),
            ("Total Connections", f"{s.total_connections:,}"),
            ("Weight Count", f"{s.weight_count:,}"),
            ("Bias Count", f"{s.bias_count:,}"),
            ("Trainable Params", f"{s.trainable_parameters:,}"),
            ("Input Dim", str(s.input_dim)),
            ("Output Dim", str(s.output_dim)),
            ("Param Memory", mem_str),
            ("Fwd Pass Time", dur_str),
            ("Training Epoch", f"{snap.epoch} / {snap.total_epochs}"),
            ("Train Loss", loss_str),
            ("Val Loss", val_str),
        )
        for k, v in rows:
            typo.draw_text(surface, k, (x0, y), size=10, color=THEME.TEXT_MUTED)
            typo.draw_text(surface, v, (self.RIGHT_PANEL_RECT.right - 12, y), size=10, color=THEME.TEXT_PRIMARY, mono=True, align="topright")
            y += 22

    def _draw_bottom_timeline(self, surface: pygame.Surface, typo: Typography, snap: DNNTrainingSnapshot) -> None:
        rect = self.BOTTOM_TIMELINE_RECT
        draw_glass_panel(surface, rect, alpha=238, radius=12, border_width=1)
        for btn in (
            self.btn_run_fwd,
            self.btn_step_prev,
            self.btn_step_next,
            self.btn_step_pause,
            self.btn_replay_pass,
            self.btn_show_all,
            self.btn_spd_half,
            self.btn_spd_1,
            self.btn_spd_2,
            self.btn_spd_4,
        ):
            btn.draw(surface, typo)

        # Stage timeline nodes (Forward Pass or Backpropagation visual pipeline)
        strip_y = rect.top + 42
        if self.stepper.backprop_mode:
            short_bp = ("IN", "FWD", "PRED", "LOSS", "GRAD", "BWD", "UPD", "NEXT")
            items = [(i, short_bp[i], i == self.stepper.backprop_stage_index, i < self.stepper.backprop_stage_index) for i in range(len(self.stepper.BACKPROP_STAGES))]
            n = len(items)
            col_active = (244, 114, 182)
        else:
            stages = self.stepper.stages
            n = max(1, len(stages))
            items = [
                (
                    s.stage_index,
                    "IN" if s.phase == "INPUT" else ("OUT" if s.phase == "OUTPUT" else (f"Z{s.dense_layer_index + 1}" if s.phase == "WEIGHTED_SUM" else f"A{s.dense_layer_index + 1}")),
                    s.stage_index == self.stepper.current_stage,
                    s.stage_index < self.stepper.current_stage,
                )
                for s in stages
            ]
            col_active = THEME.CYAN_BRIGHT

        avail_w = rect.width - 28
        step_w = min(84, avail_w // max(1, len(items)))
        bx = rect.left + 14
        for idx, lbl, is_cur, is_done in items:
            node_r = pygame.Rect(bx, strip_y, max(24, step_w - 4), 24)
            bg = THEME.VIOLET_PRIMARY if is_cur else ((18, 48, 68) if is_done else (18, 24, 44))
            border = col_active if is_cur else (THEME.CYAN_ACCENT if is_done else THEME.PANEL_BORDER)
            pygame.draw.rect(surface, bg, node_r, border_radius=5)
            pygame.draw.rect(surface, border, node_r, 1, border_radius=5)
            typo.draw_text(surface, lbl[:5], node_r.center, size=9, color=THEME.TEXT_PRIMARY, bold=is_cur, mono=True, align="center")
            if not self.stepper.backprop_mode:
                self._dynamic_hitboxes.append((node_r, lambda si=idx: self._jump_to_stage(si)))
            else:
                self._dynamic_hitboxes.append((node_r, lambda si=idx: setattr(self.stepper, "backprop_stage_index", si)))
            bx += step_w

        # Output prediction vs target summary at bottom of timeline
        if snap.forward_trace is not None:
            out_vec = snap.forward_trace.final_output
            out_s = "[" + ", ".join(f"{float(v):.2f}" for v in out_vec[:6]) + (", ..." if len(out_vec) > 6 else "") + "]"
            tgt_s = ""
            if snap.last_target is not None:
                tgt_s = "  |  Target: [" + ", ".join(f"{float(v):.2f}" for v in snap.last_target[:6]) + "]"
            typo.draw_text(
                surface,
                f"Output y_hat: {out_s}{tgt_s}",
                (rect.left + 14, rect.bottom - 20),
                size=10,
                color=THEME.CYAN_BRIGHT,
                mono=True,
                align="midleft",
            )

    def _jump_to_stage(self, stage_idx: int) -> None:
        self.stepper.playing = False
        self.stepper.paused = False
        self.stepper.current_stage = max(0, min(len(self.stepper.stages) - 1, stage_idx))
        self.stepper.stage_progress = 1.0

    def _draw_bottom_loss(self, surface: pygame.Surface, typo: Typography, snap: DNNTrainingSnapshot) -> None:
        rect = self.BOTTOM_LOSS_RECT
        draw_glass_panel(surface, rect, alpha=238, radius=12, border_width=1)
        typo.draw_text(surface, "TRAINING & VALIDATION LOSS CURVE", (rect.left + 12, rect.top + 8), size=11, color=THEME.CYAN_BRIGHT, bold=True)

        hist = snap.loss_history
        if hist:
            typo.draw_text(
                surface,
                f"Train {hist[-1].train_loss:.4f}  |  Val {hist[-1].val_loss:.4f}",
                (rect.right - 12, rect.top + 9),
                size=10,
                color=THEME.TEXT_SECONDARY,
                mono=True,
                align="topright",
            )

        plot = pygame.Rect(rect.left + 44, rect.top + 28, rect.width - 58, rect.height - 40)
        pygame.draw.rect(surface, (14, 19, 36), plot, border_radius=8)
        pygame.draw.rect(surface, THEME.PANEL_BORDER, plot, 1, border_radius=8)

        if not hist:
            typo.draw_text(
                surface,
                "Switch to TRAINING tab and press TRAIN or STEP EPOCH to log loss.",
                plot.center,
                size=10,
                color=THEME.TEXT_MUTED,
                align="center",
            )
            return

        tr = [p.train_loss for p in hist]
        va = [p.val_loss for p in hist]
        y_max = max(0.05, max(tr), max(va)) * 1.1
        y_min = 0.0

        for frac in (0.5, 1.0):
            gy = int(plot.bottom - frac * plot.height)
            pygame.draw.line(surface, (28, 36, 62), (plot.left + 1, gy), (plot.right - 1, gy), 1)
            typo.draw_text(surface, f"{(y_min + frac * y_max):.2f}", (plot.left - 4, gy), size=9, color=THEME.TEXT_MUTED, mono=True, align="midright")

        def _pts(vals: list[float]) -> list[tuple[int, int]]:
            n = len(vals)
            pts: list[tuple[int, int]] = []
            span = max(1e-6, y_max - y_min)
            for i, v in enumerate(vals):
                px = plot.left + 8 if n == 1 else int(plot.left + 8 + (i / (n - 1)) * (plot.width - 16))
                py = int(plot.bottom - 5 - ((v - y_min) / span) * (plot.height - 10))
                pts.append((px, max(plot.top + 3, min(plot.bottom - 3, py))))
            return pts

        for vals, col in ((tr, THEME.CYAN_BRIGHT), (va, THEME.VIOLET_HOVER)):
            pts = _pts(vals)
            if len(pts) >= 2:
                pygame.draw.lines(surface, col, False, pts, 2)
            elif len(pts) == 1:
                pygame.draw.circle(surface, col, pts[0], 3)
