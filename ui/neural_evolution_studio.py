"""NEURAL EVOLUTION STUDIO — Full-screen real-time Deep Neural Network Evolution Studio."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable

import pygame

from ai.training_statistics import TrainingState
from controllers.base_controller import Action
from dnn.model import DeepNeuralNetwork, ForwardTrace
from dnn.neuroevolution import (
    DNN_EVO_PRESETS,
    DeepNeuroEvolutionManager,
    DnnEvoSnapshot,
)
from game.environment import FlappyEnvironment
from storage.settings_manager import SimulationConfig
from ui.buttons import UIButton, draw_glass_panel
from ui.theme import THEME
from ui.typography import Typography
from visualization.camera import Camera2D
from visualization.dnn_renderer import DeepNetworkCanvasRenderer
from visualization.dnn_stepper import ComputationStepper
from visualization.visualization_theme import VIZ_THEME


@dataclass
class _IsolatedDnnReplaySession:
    """Independent replay FlappyEnvironment driven by a cloned DeepNeuralNetwork."""

    genome_id: int
    generation: int | None
    source_label: str
    model: DeepNeuralNetwork
    env: FlappyEnvironment
    jump_threshold: float
    last_trace: ForwardTrace | None = None
    last_output: float = 0.0
    last_decision: str = "DO NOTHING"
    steps: int = 0
    finished: bool = False
    _accumulator: float = 0.0

    def step_fixed(self) -> None:
        if self.finished or not self.env.is_alive():
            self.finished = True
            return
        obs = self.env.get_observation()
        trace = self.model.forward_pass(obs)
        out_val = float(trace.final_output[0])
        action = Action.JUMP if out_val >= self.jump_threshold else Action.IDLE
        self.env.step(action)
        self.last_trace = trace
        self.last_output = out_val
        self.last_decision = "JUMP" if action == Action.JUMP else "DO NOTHING"
        self.steps += 1
        if not self.env.is_alive():
            self.finished = True

    def update(self, dt: float, speed_multiplier: float) -> None:
        if self.finished:
            return
        fixed_dt = self.env.config.fixed_dt
        mult = 12.0 if speed_multiplier <= 0.0 else speed_multiplier
        self._accumulator += min(0.05, dt) * mult
        max_steps = 16
        done = 0
        while self._accumulator >= fixed_dt and not self.finished and done < max_steps:
            self.step_fixed()
            self._accumulator -= fixed_dt
            done += 1


class NeuralEvolutionStudioScreen:
    """Real-time Deep Neural Network Neuroevolution Studio combining Flappy Bird, Population & DNN."""

    WORLD_WIDTH = 1280
    WORLD_HEIGHT = 720

    SPEED_OPTIONS: tuple[tuple[str, float], ...] = (
        ("1x", 1.0),
        ("2x", 2.0),
        ("5x", 5.0),
        ("10x", 10.0),
        ("MAX", 0.0),
    )

    PRESET_CYCLE: tuple[str, ...] = ("compact", "standard", "wide")

    def __init__(
        self,
        dnn_evo_manager: DeepNeuroEvolutionManager,
        sim_config_provider: Callable[[], SimulationConfig],
        on_back: Callable[[], None],
    ) -> None:
        self.evo_manager = dnn_evo_manager
        self._sim_config_provider = sim_config_provider
        self.on_back = on_back

        # Layout rects (1280x720)
        self.top_bar_rect = pygame.Rect(12, 6, 1256, 42)
        self.game_panel_rect = pygame.Rect(12, 54, 622, 416)
        self.game_viewport_rect = pygame.Rect(23, 88, 600, 338)  # 16:9 scaled view
        self.pop_strip_rect = pygame.Rect(23, 434, 600, 30)

        self.net_panel_rect = pygame.Rect(644, 54, 624, 416)
        self.net_viewport_rect = pygame.Rect(652, 88, 608, 308)
        self.net_io_strip_rect = pygame.Rect(652, 400, 608, 64)

        self.graph_panel_rect = pygame.Rect(12, 476, 412, 192)
        self.learning_panel_rect = pygame.Rect(434, 476, 412, 192)
        self.evolution_panel_rect = pygame.Rect(856, 476, 412, 192)
        self.bottom_bar_rect = pygame.Rect(12, 674, 1256, 40)

        # Shared procedural world surface rendered once per frame and smoothscaled
        from game.game_renderer import GameRenderer

        self._game_renderer = GameRenderer()
        self._world_surface = pygame.Surface((self.WORLD_WIDTH, self.WORLD_HEIGHT)).convert()
        self._scaled_game_surface = pygame.Surface(self.game_viewport_rect.size).convert()
        self._idle_env = FlappyEnvironment(config=self._sim_config_provider(), seed=1)

        # Deep Neural Network canvas renderer + camera + trace stepper
        self.net_renderer = DeepNetworkCanvasRenderer()
        self.net_renderer.show_labels = False  # Keep dense multi-layer DNN crisp at overview zoom
        self.net_renderer.detail_level = "HIGH"
        self.camera = Camera2D(min_zoom=0.25, max_zoom=3.5)
        self.stepper = ComputationStepper()

        self._displayed_model: DeepNeuralNetwork | None = None
        self._displayed_model_key: tuple[int, int, str] | None = None
        self._displayed_trace: ForwardTrace | None = None
        self._displayed_is_live: bool = False
        self._last_dims: tuple[int, ...] | None = None

        # Operational state
        self._view_mode: str = "AUTO"  # "AUTO" | "GEN_BEST" | "CHAMP" | "MANUAL"
        self._middle_tab: str = "FAILURES"  # "FAILURES" | "HISTORY" | "SPECIES"
        self._evo_tab: str = "EVENTS"  # "EVENTS" | "MUTATIONS"
        self._replay: _IsolatedDnnReplaySession | None = None
        self._replay_paused: bool = False
        self._replay_speed: float = 1.0
        self._replay_seed_counter: int = 1001

        self._last_seen_gens_completed: int = 0
        self._transition_timer: float = 0.0
        self._transition_info: dict[str, Any] | None = None
        self._local_notice: str = ""
        self._local_notice_timer: float = 0.0
        self._pop_hitboxes: list[tuple[pygame.Rect, int]] = []
        self._drag_start_pos: tuple[int, int] = (0, 0)

        # Speed buttons in top bar
        self._speed_buttons: list[tuple[float, UIButton]] = []
        bx = 1016
        for lbl, spd in self.SPEED_OPTIONS:
            btn = UIButton(
                pygame.Rect(bx, 13, 45, 28),
                lbl,
                on_click=lambda s=spd: self._on_speed_change(s),
                variant="secondary",
                font_size=11,
            )
            self._speed_buttons.append((spd, btn))
            bx += 49

        # Game panel header controls
        self.btn_auto = UIButton(pygame.Rect(366, 59, 52, 24), "AUTO", on_click=self._select_auto_mode, variant="cyan", font_size=11)
        self.btn_gen_best = UIButton(pygame.Rect(422, 59, 68, 24), "GEN BEST", on_click=self._select_gen_best, variant="secondary", font_size=11)
        self.btn_champ = UIButton(pygame.Rect(494, 59, 56, 24), "CHAMP", on_click=self._select_champion_view, variant="secondary", font_size=11)
        self.btn_prev = UIButton(pygame.Rect(554, 59, 32, 24), "<", on_click=lambda: self._cycle_genome(-1), variant="secondary", font_size=12)
        self.btn_next = UIButton(pygame.Rect(590, 59, 32, 24), ">", on_click=lambda: self._cycle_genome(1), variant="secondary", font_size=12)

        # Network panel header controls: DNN preset selector + FIT + RESET
        self.btn_arch_cycle = UIButton(pygame.Rect(928, 59, 114, 24), "ARCH: 4-LAYER", on_click=self._cycle_dnn_preset, variant="primary", font_size=10)
        self.btn_fit_net = UIButton(pygame.Rect(1148, 59, 50, 24), "FIT", on_click=lambda: self._fit_camera(False), variant="secondary", font_size=11)
        self.btn_reset_net = UIButton(pygame.Rect(1202, 59, 56, 24), "RESET", on_click=lambda: self._fit_camera(True), variant="secondary", font_size=11)

        # Bottom panel tabs
        self.btn_tab_failures = UIButton(pygame.Rect(654, 480, 62, 20), "FAILURES", on_click=lambda: self._set_middle_tab("FAILURES"), variant="cyan", font_size=10)
        self.btn_tab_history = UIButton(pygame.Rect(720, 480, 58, 20), "HISTORY", on_click=lambda: self._set_middle_tab("HISTORY"), variant="secondary", font_size=10)
        self.btn_tab_species = UIButton(pygame.Rect(782, 480, 58, 20), "CLUSTERS", on_click=lambda: self._set_middle_tab("SPECIES"), variant="secondary", font_size=10)

        self.btn_tab_events = UIButton(pygame.Rect(1126, 480, 62, 20), "EVENTS", on_click=lambda: self._set_evo_tab("EVENTS"), variant="cyan", font_size=10)
        self.btn_tab_mutations = UIButton(pygame.Rect(1192, 480, 68, 20), "MUTATIONS", on_click=lambda: self._set_evo_tab("MUTATIONS"), variant="secondary", font_size=10)

        # Bottom controls bar
        self.btn_fresh = UIButton(pygame.Rect(20, 679, 120, 30), "FRESH EXP", on_click=self._on_fresh_experiment, variant="primary", font_size=13)
        self.btn_continue = UIButton(pygame.Rect(146, 679, 122, 30), "CONTINUE EXP", on_click=self._on_continue_experiment, variant="cyan", font_size=13)
        self.btn_pause = UIButton(pygame.Rect(274, 679, 88, 30), "PAUSE", on_click=self._on_pause_resume, variant="secondary", font_size=13)
        self.btn_stop = UIButton(pygame.Rect(368, 679, 72, 30), "STOP", on_click=self._on_stop, variant="danger", font_size=13)
        self.btn_save = UIButton(pygame.Rect(446, 679, 72, 30), "SAVE", on_click=self._on_save, variant="secondary", font_size=13)
        self.btn_load = UIButton(pygame.Rect(524, 679, 72, 30), "LOAD", on_click=self._on_load, variant="secondary", font_size=13)
        self.btn_replay = UIButton(pygame.Rect(602, 679, 114, 30), "REPLAY", on_click=self._on_toggle_replay, variant="cyan", font_size=13)
        self.btn_menu = UIButton(pygame.Rect(1176, 679, 82, 30), "MENU", on_click=self._on_menu, variant="secondary", font_size=13)

        self._all_buttons: tuple[UIButton, ...] = (
            self.btn_auto,
            self.btn_gen_best,
            self.btn_champ,
            self.btn_prev,
            self.btn_next,
            self.btn_arch_cycle,
            self.btn_fit_net,
            self.btn_reset_net,
            self.btn_tab_failures,
            self.btn_tab_history,
            self.btn_tab_species,
            self.btn_tab_events,
            self.btn_tab_mutations,
            self.btn_fresh,
            self.btn_continue,
            self.btn_pause,
            self.btn_stop,
            self.btn_save,
            self.btn_load,
            self.btn_replay,
            self.btn_menu,
            *(btn for _, btn in self._speed_buttons),
        )

    def on_enter(self, auto_start_fresh: bool = False) -> None:
        """Reset transient visual state upon entering NEURAL EVOLUTION STUDIO."""
        snap = self.evo_manager.get_snapshot()
        self._last_seen_gens_completed = snap.generations_completed
        self._transition_timer = 0.0
        self._transition_info = None
        self._sync_speed_widget()
        if auto_start_fresh:
            self._on_fresh_experiment()

    def _sync_speed_widget(self) -> None:
        cur = self.evo_manager.config.training_speed
        self._replay_speed = cur if cur > 0.0 else 0.0
        for spd, btn in self._speed_buttons:
            btn.variant = "primary" if abs(spd - cur) < 1e-6 else "secondary"

    def _set_notice(self, text: str, duration: float = 3.5) -> None:
        self._local_notice = text
        self._local_notice_timer = duration

    def _on_speed_change(self, speed: float) -> None:
        self.evo_manager.set_speed(speed)
        self._sync_speed_widget()
        label = "MAX" if speed <= 0.0 else f"{int(speed)}x"
        self._set_notice(f"Simulation speed set to {label}", 2.0)

    def _cycle_dnn_preset(self) -> None:
        cur = self.evo_manager.config.preset_key
        idx = self.PRESET_CYCLE.index(cur) if cur in self.PRESET_CYCLE else 1
        nxt = self.PRESET_CYCLE[(idx + 1) % len(self.PRESET_CYCLE)]
        self._replay = None
        self._replay_paused = False
        self._view_mode = "AUTO"
        self._displayed_model_key = None
        self.net_renderer.selected_neuron_id = None
        self.net_renderer.selected_connection = None
        self.evo_manager.start_fresh_experiment(preset_key=nxt)
        self._fit_camera(immediate=False)
        self._set_notice(f"Switched DNN architecture to {DNN_EVO_PRESETS[nxt][0]} (Gen 1).", 3.5)

    def _on_fresh_experiment(self) -> None:
        self._replay = None
        self._replay_paused = False
        self._view_mode = "AUTO"
        self._transition_timer = 0.0
        self._last_seen_gens_completed = 0
        self._displayed_model_key = None
        self.evo_manager.start_fresh_experiment()
        self._fit_camera(immediate=True)
        self._set_notice("Fresh DNN experiment started from Gen 1 (untrained deep networks).", 3.5)

    def _on_continue_experiment(self) -> None:
        self._replay = None
        self._replay_paused = False
        self._displayed_model_key = None
        try:
            info = self.evo_manager.continue_experiment()
            self._last_seen_gens_completed = self.evo_manager.get_snapshot().generations_completed
            self._fit_camera(immediate=True)
            self._set_notice(f"Resumed DNN checkpoint from Gen {info['generation'] + 1}.", 3.5)
        except FileNotFoundError:
            self._set_notice("No DNN checkpoint found. Press FRESH EXP to begin.", 4.0)
        except Exception as exc:
            self._set_notice(f"Continue failed: {exc}", 4.5)

    def _on_pause_resume(self) -> None:
        if self._replay is not None:
            self._replay_paused = not self._replay_paused
            self._set_notice("Replay paused." if self._replay_paused else "Replay resumed.", 2.0)
            return

        snap = self.evo_manager.get_snapshot()
        if snap.training_state == TrainingState.RUNNING:
            self.evo_manager.pause()
        elif snap.training_state == TrainingState.PAUSED:
            self.evo_manager.resume()
        elif snap.training_state in (TrainingState.IDLE, TrainingState.STOPPED, TrainingState.COMPLETED):
            self.evo_manager.start()

    def _on_stop(self) -> None:
        if self._replay is not None:
            self._replay = None
            self._replay_paused = False
            self._displayed_model_key = None
            self._set_notice("Exited replay mode.", 2.0)
            return
        self.evo_manager.stop()

    def _on_save(self) -> None:
        try:
            path = self.evo_manager.save_checkpoint()
            self._set_notice(f"Saved DNN checkpoint: {path.name}", 3.0)
        except Exception as exc:
            self._set_notice(f"Save failed: {exc}", 4.0)

    def _on_load(self) -> None:
        self._replay = None
        self._replay_paused = False
        self._displayed_model_key = None
        try:
            info = self.evo_manager.load_checkpoint()
            self._last_seen_gens_completed = self.evo_manager.get_snapshot().generations_completed
            self._fit_camera(immediate=True)
            self._set_notice(f"Loaded '{info['path'].name}' (Gen {info['generation'] + 1}). Press START.", 4.0)
        except FileNotFoundError:
            self._set_notice("No saved DNN checkpoint in data/dnn_evo/.", 4.0)
        except Exception as exc:
            self._set_notice(f"Load failed: {exc}", 4.5)

    def _on_menu(self) -> None:
        self._replay = None
        self.on_back()

    def _select_auto_mode(self) -> None:
        self._replay = None
        self._view_mode = "AUTO"
        self.evo_manager.select_genome(None)

    def _select_gen_best(self) -> None:
        self._replay = None
        snap = self.evo_manager.get_snapshot()
        target_id = snap.gen_best_genome_id
        if target_id is None and snap.genome_roster:
            target_id = max(snap.genome_roster, key=lambda g: g.fitness).genome_id
        if target_id is not None:
            self._view_mode = "GEN_BEST"
            self.evo_manager.select_genome(target_id)

    def _select_champion_view(self) -> None:
        self._replay = None
        snap = self.evo_manager.get_snapshot()
        if snap.champion_id is not None:
            self._view_mode = "CHAMP"
            self.evo_manager.select_genome(snap.champion_id)
        else:
            self._set_notice("No recorded champion yet — complete Generation 1 first.", 3.0)

    def _cycle_genome(self, step: int) -> None:
        self._replay = None
        self._view_mode = "MANUAL"
        self.evo_manager.cycle_selected_genome(step)

    def _set_middle_tab(self, tab: str) -> None:
        self._middle_tab = tab

    def _set_evo_tab(self, tab: str) -> None:
        self._evo_tab = tab

    def _fit_camera(self, immediate: bool = False) -> None:
        model = self._displayed_model or (
            self.evo_manager.engine.population[0][1] if self.evo_manager.engine.population else None
        )
        if model is None:
            return
        layout = self.net_renderer.get_layout(model.summarize())
        self.camera.fit_to_bounds(layout.bounds, self.net_viewport_rect, immediate=immediate)

    def _resolve_target_genome(self, snap: DnnEvoSnapshot) -> tuple[int, int | None, DeepNeuralNetwork, str] | None:
        engine = self.evo_manager.engine
        if self._view_mode == "CHAMP" and engine.champion_id is not None:
            m = engine.get_genome_model(engine.champion_id)
            if m is not None:
                return (engine.champion_id, engine.champion_generation, m, "CHAMPION")

        target_id = snap.selected_genome_id
        if target_id is None and snap.selected_genome is not None:
            target_id = snap.selected_genome.genome_id
        if target_id is not None:
            m = engine.get_genome_model(target_id)
            if m is not None:
                return (int(target_id), snap.generation, m, f"GEN {snap.generation + 1} #{target_id}")

        if engine.champion_id is not None:
            m = engine.get_genome_model(engine.champion_id)
            if m is not None:
                return (engine.champion_id, engine.champion_generation, m, "CHAMPION")

        if engine.population:
            gid, model = engine.population[0]
            return (gid, snap.generation, engine._clone_model(model), f"GEN {snap.generation + 1} #{gid}")
        return None

    def _on_toggle_replay(self) -> None:
        snap = self.evo_manager.get_snapshot()
        resolved = self._resolve_target_genome(snap)
        if resolved is None:
            self._set_notice("No DNN genome available to replay yet.", 3.0)
            return

        gid, gen, model, label = resolved
        replay_seed = self._replay_seed_counter
        self._replay_seed_counter += 1
        env = FlappyEnvironment(config=self._sim_config_provider(), seed=replay_seed)
        env.reset(seed=replay_seed)

        session = _IsolatedDnnReplaySession(
            genome_id=gid,
            generation=gen,
            source_label=f"REPLAY // {label}",
            model=model,
            env=env,
            jump_threshold=self.evo_manager.config.jump_threshold,
        )
        session.step_fixed()
        self._replay = session
        self._replay_paused = False
        self._displayed_model = model
        self._displayed_model_key = (gid, gen if gen is not None else -1, "REPLAY")
        self.net_renderer.invalidate_edge_cache()
        self._set_notice(f"Isolated DNN replay active for Genome #{gid} (training untouched).", 3.5)

    def _sync_displayed_dnn(self, snap: DnnEvoSnapshot) -> None:
        """Keep right-side DeepNeuralNetwork & ForwardTrace synchronized 1:1 with the viewed bird."""
        # 1. Replay mode takes priority
        if self._replay is not None:
            self._displayed_model = self._replay.model
            self._displayed_trace = self._replay.last_trace
            self._displayed_is_live = not self._replay.finished
        # 2. Explicit historical Champion view (offline unless Champion is live preview)
        elif (
            self._view_mode == "CHAMP"
            and self.evo_manager.engine.champion_id is not None
            and (snap.selected_genome is None or snap.selected_genome.genome_id != self.evo_manager.engine.champion_id)
        ):
            cid = self.evo_manager.engine.champion_id
            key = (cid, self.evo_manager.engine.champion_generation, "CHAMP")
            if self._displayed_model is None or self._displayed_model_key != key:
                cm = self.evo_manager.engine.get_genome_model(cid)
                if cm is not None:
                    self._displayed_model = cm
                    self._displayed_model_key = key
                    self.net_renderer.invalidate_edge_cache()
            self._displayed_trace = None
            self._displayed_is_live = False
        else:
            # Active or selected genome from live snapshot
            sg = snap.selected_genome
            gid = sg.genome_id if sg is not None else (
                self.evo_manager.engine.population[0][0] if self.evo_manager.engine.population else -1
            )
            gen = snap.generation
            key = (gid, gen, snap.preset_key)
            if self._displayed_model is None or self._displayed_model_key != key:
                m = self.evo_manager.engine.get_genome_model(gid)
                if m is not None:
                    self._displayed_model = m
                    self._displayed_model_key = key
                    self.net_renderer.invalidate_edge_cache()

            self._displayed_is_live = bool(sg.is_live_activation) if sg is not None else False
            self._displayed_trace = snap.preview_trace if self._displayed_is_live else None

        # Sync layout, camera & stepper safely
        if self._displayed_model is not None:
            dims = self._displayed_model.summarize().dimensions
            if self._last_dims != dims:
                self._last_dims = dims
                self.net_renderer.selected_neuron_id = None
                self.net_renderer.selected_connection = None
                self.net_renderer.invalidate_edge_cache()
                self._fit_camera(immediate=False)
            self.stepper.load_trace(self._displayed_trace, auto_play=False, show_all=True)

    def handle_event(self, event: pygame.event.Event, mouse_pos: tuple[int, int]) -> bool:
        try:
            for btn in self._all_buttons:
                if btn.handle_event(event, mouse_pos):
                    return True

            if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                if self.pop_strip_rect.collidepoint(mouse_pos):
                    for rect, gid in self._pop_hitboxes:
                        if rect.collidepoint(mouse_pos):
                            self._replay = None
                            self._view_mode = "MANUAL"
                            self.evo_manager.select_genome(gid)
                            return True

            if event.type == pygame.MOUSEWHEEL and self.net_viewport_rect.collidepoint(mouse_pos):
                factor = 1.14 if event.y > 0 else (1.0 / 1.14)
                self.camera.zoom_at(mouse_pos, self.net_viewport_rect, factor)
                return True

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if self.net_viewport_rect.collidepoint(mouse_pos):
                    self.camera.start_drag(mouse_pos)
                    self._drag_start_pos = mouse_pos
                    return True

            if event.type == pygame.MOUSEMOTION and self.camera.dragging:
                self.camera.update_drag(mouse_pos)
                return True

            if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                was_dragging = self.camera.dragging
                self.camera.stop_drag()
                if was_dragging and self.net_viewport_rect.collidepoint(mouse_pos):
                    if math.hypot(mouse_pos[0] - self._drag_start_pos[0], mouse_pos[1] - self._drag_start_pos[1]) < 5.0:
                        if self._displayed_model is not None:
                            layout = self.net_renderer.get_layout(self._displayed_model.summarize())
                            self.net_renderer.handle_click(
                                mouse_pos,
                                self.net_viewport_rect,
                                self.camera,
                                self._displayed_model,
                                layout,
                            )
                    return True

            if event.type == pygame.KEYDOWN and not event.repeat:
                if event.key == pygame.K_ESCAPE:
                    if self._replay is not None:
                        self._replay = None
                        return True
                    self.on_back()
                    return True
                if event.key == pygame.K_p:
                    self._on_pause_resume()
                    return True
                if event.key == pygame.K_f:
                    self._fit_camera(False)
                    return True
                if event.key == pygame.K_LEFT:
                    self._cycle_genome(-1)
                    return True
                if event.key == pygame.K_RIGHT:
                    self._cycle_genome(1)
                    return True
        except Exception as exc:
            self._set_notice(f"Action error: {exc}", 4.0)
            return True

        return False

    def update(self, dt: float, mouse_pos: tuple[int, int]) -> None:
        if self._local_notice_timer > 0.0:
            self._local_notice_timer = max(0.0, self._local_notice_timer - dt)

        snap = self.evo_manager.get_snapshot()

        if snap.generations_completed > self._last_seen_gens_completed:
            self._last_seen_gens_completed = snap.generations_completed
            if snap.last_completed_gen_stats is not None:
                self._transition_info = dict(snap.last_completed_gen_stats)
                self._transition_timer = 2.2
        elif snap.generations_completed < self._last_seen_gens_completed:
            self._last_seen_gens_completed = snap.generations_completed
            self._transition_timer = 0.0
            self._transition_info = None

        if self._transition_timer > 0.0:
            self._transition_timer = max(0.0, self._transition_timer - dt)

        # Update dynamic button labels
        if self._replay is not None:
            self.btn_pause.label = "RESUME" if self._replay_paused else "PAUSE"
            self.btn_replay.label = "RESTART"
            self.btn_stop.label = "END RPL"
        else:
            self.btn_replay.label = "REPLAY"
            self.btn_stop.label = "STOP"
            if snap.training_state == TrainingState.RUNNING:
                self.btn_pause.label = "PAUSE"
            elif snap.training_state == TrainingState.PAUSED:
                self.btn_pause.label = "RESUME"
            else:
                self.btn_pause.label = "START"

        preset_lbls = {"compact": "ARCH: COMPACT", "standard": "ARCH: DEEP 4L", "wide": "ARCH: DEEP 5L"}
        self.btn_arch_cycle.label = preset_lbls.get(snap.preset_key, "ARCH: DNN")

        self.btn_auto.variant = "cyan" if self._view_mode == "AUTO" and self._replay is None else "secondary"
        self.btn_gen_best.variant = "cyan" if self._view_mode == "GEN_BEST" and self._replay is None else "secondary"
        self.btn_champ.variant = "cyan" if self._view_mode == "CHAMP" and self._replay is None else "secondary"

        self.btn_tab_failures.variant = "cyan" if self._middle_tab == "FAILURES" else "secondary"
        self.btn_tab_history.variant = "cyan" if self._middle_tab == "HISTORY" else "secondary"
        self.btn_tab_species.variant = "cyan" if self._middle_tab == "SPECIES" else "secondary"
        self.btn_tab_events.variant = "cyan" if self._evo_tab == "EVENTS" else "secondary"
        self.btn_tab_mutations.variant = "cyan" if self._evo_tab == "MUTATIONS" else "secondary"

        for btn in self._all_buttons:
            btn.update(mouse_pos, dt)

        if self._replay is not None and not self._replay_paused:
            self._replay.update(dt, self._replay_speed)

        self._game_renderer.update_effects(dt)
        self._sync_displayed_dnn(snap)
        self.camera.update(dt, smooth=True)
        self.net_renderer.update(dt, self._displayed_is_live)
        if self._displayed_model is not None:
            layout = self.net_renderer.get_layout(self._displayed_model.summarize())
            self.net_renderer.update_hover(mouse_pos, self.net_viewport_rect, self.camera, self._displayed_model, layout)

    def draw(self, surface: pygame.Surface, typo: Typography, mouse_pos: tuple[int, int]) -> None:
        snap = self.evo_manager.get_snapshot()
        self._draw_background_grid(surface)

        self._draw_top_bar(surface, typo, snap)
        self._draw_main_game_panel(surface, typo, snap)
        self._draw_main_network_panel(surface, typo, snap, mouse_pos)
        self._draw_fitness_graph_panel(surface, typo, snap)
        self._draw_learning_panel(surface, typo, snap)
        self._draw_evolution_engine_panel(surface, typo, snap)
        self._draw_bottom_bar(surface, typo, snap)

    def _draw_background_grid(self, surface: pygame.Surface) -> None:
        surface.fill(THEME.BG_DEEP_NAVY)
        grid_col = (18, 25, 44)
        for gx in range(0, self.WORLD_WIDTH, 40):
            pygame.draw.line(surface, grid_col, (gx, 0), (gx, self.WORLD_HEIGHT), 1)
        for gy in range(0, self.WORLD_HEIGHT, 40):
            pygame.draw.line(surface, grid_col, (0, gy), (self.WORLD_WIDTH, gy), 1)

    def _draw_top_bar(self, surface: pygame.Surface, typo: Typography, snap: DnnEvoSnapshot) -> None:
        draw_glass_panel(surface, self.top_bar_rect, alpha=242, radius=10, border_width=1)
        typo.draw_text(
            surface,
            "NEURAL EVOLUTION STUDIO",
            (24, self.top_bar_rect.centery - 7),
            size=14,
            color=THEME.CYAN_BRIGHT,
            bold=True,
        )
        typo.draw_text(
            surface,
            "DEEP NEURAL NETWORK EVOLUTION",
            (24, self.top_bar_rect.centery + 8),
            size=9,
            color=THEME.VIOLET_GLOW,
            bold=True,
        )

        best_disp = max(snap.best_fitness, snap.champion_fitness)
        metrics = [
            ("GENERATION", f"{snap.generation + 1}", THEME.VIOLET_GLOW, 244),
            ("POPULATION", f"{snap.living_agents}/{snap.population_size}", THEME.CYAN_BRIGHT, 356),
            ("BEST FIT", f"{best_disp:.2f}", THEME.SUCCESS, 478),
            ("AVG FIT", f"{snap.avg_fitness:.2f}", THEME.TEXT_PRIMARY, 594),
        ]
        for label, val, col, x in metrics:
            typo.draw_text(surface, label, (x, 12), size=9, color=THEME.TEXT_MUTED, bold=True)
            typo.draw_text(surface, val, (x, 23), size=14, color=col, bold=True, mono=True)

        if self._replay is not None:
            st_text = "REPLAY PAUSED" if self._replay_paused else "REPLAY LIVE"
            st_col = THEME.WARNING if self._replay_paused else THEME.SUCCESS
        else:
            st_text = snap.training_state.value
            st_col = {
                TrainingState.RUNNING: THEME.SUCCESS,
                TrainingState.PAUSED: THEME.WARNING,
                TrainingState.ERROR: THEME.DANGER,
                TrainingState.COMPLETED: THEME.CYAN_BRIGHT,
            }.get(snap.training_state, THEME.TEXT_SECONDARY)

        badge_rect = pygame.Rect(706, 13, 128, 28)
        pygame.draw.rect(surface, THEME.PANEL_BG_ALT, badge_rect, border_radius=8)
        pygame.draw.rect(surface, st_col, badge_rect, 1, border_radius=8)
        typo.draw_text(surface, st_text, badge_rect.center, size=11, color=st_col, bold=True, align="center")

        typo.draw_text(
            surface,
            f"EVAL {snap.evaluated_genomes}/{snap.population_size}  |  {snap.evaluations_per_sec:.0f}/s",
            (844, self.top_bar_rect.centery),
            size=11,
            color=THEME.TEXT_SECONDARY,
            mono=True,
            align="midleft",
        )
        cur_spd = self.evo_manager.config.training_speed
        for spd, btn in self._speed_buttons:
            btn.variant = "primary" if abs(spd - cur_spd) < 1e-6 else "secondary"
            btn.draw(surface, typo)

    def _draw_main_game_panel(
        self,
        surface: pygame.Surface,
        typo: Typography,
        snap: DnnEvoSnapshot,
    ) -> None:
        draw_glass_panel(surface, self.game_panel_rect, alpha=238, radius=12, border_width=1)

        if self._replay is not None:
            hdr_title = f"REPLAY DNN #{self._replay.genome_id}"
            score_txt = f"SCORE {self._replay.env.get_score()}  |  TIME {self._replay.env.scoring.survival_time:.1f}s"
            hdr_col = THEME.SUCCESS
        elif snap.selected_genome is not None:
            sg = snap.selected_genome
            hdr_title = f"DNN GENOME #{sg.genome_id} (Gen {sg.generation + 1})"
            score_txt = f"PIPES {sg.pipes_passed}  |  FIT {sg.fitness:.2f}  |  {sg.status}"
            hdr_col = THEME.CYAN_BRIGHT if sg.alive else THEME.WARNING
        else:
            hdr_title = "FLAPPY SIMULATION PREVIEW"
            score_txt = "PRESS FRESH EXP TO START"
            hdr_col = THEME.TEXT_SECONDARY

        typo.draw_text(surface, hdr_title, (24, 60), size=12, color=hdr_col, bold=True)
        typo.draw_text(surface, score_txt, (24, 73), size=10, color=THEME.TEXT_SECONDARY, mono=True)

        self.btn_auto.draw(surface, typo)
        self.btn_gen_best.draw(surface, typo)
        self.btn_champ.draw(surface, typo)
        self.btn_prev.draw(surface, typo)
        self.btn_next.draw(surface, typo)

        if self._replay is not None:
            self._game_renderer.render_world(self._world_surface, self._replay.env, show_bird=True)
        elif snap.preview_state is not None:
            self._game_renderer.render_from_state_dict(self._world_surface, snap.preview_state)
        else:
            self._game_renderer.render_world(self._world_surface, self._idle_env, show_bird=True)

        pygame.transform.smoothscale(
            self._world_surface,
            self.game_viewport_rect.size,
            self._scaled_game_surface,
        )
        surface.blit(self._scaled_game_surface, self.game_viewport_rect.topleft)
        pygame.draw.rect(surface, THEME.PANEL_BORDER_BRIGHT, self.game_viewport_rect, 1)

        self._draw_game_overlays(surface, typo, snap)
        self._draw_population_strip(surface, typo, snap)

    def _draw_game_overlays(
        self,
        surface: pygame.Surface,
        typo: Typography,
        snap: DnnEvoSnapshot,
    ) -> None:
        vp = self.game_viewport_rect
        if self._replay is not None:
            dec = self._replay.last_decision if not self._replay.finished else "ENDED"
            out_v = self._replay.last_output
            pipes = self._replay.env.get_score()
            fit_str = f"T {self._replay.env.scoring.survival_time:.1f}s"
            is_jump = dec == "JUMP"
        elif snap.selected_genome is not None:
            dec = snap.selected_genome.last_decision if snap.selected_genome.alive else snap.selected_genome.status
            out_v = snap.selected_genome.last_output
            pipes = snap.selected_genome.pipes_passed
            fit_str = f"FIT {snap.selected_genome.fitness:.2f}"
            is_jump = snap.selected_genome.alive and dec == "JUMP"
        else:
            dec, out_v, pipes, fit_str, is_jump = "IDLE", 0.0, 0, "UNTRAINED", False

        pill = pygame.Rect(vp.right - 208, vp.top + 8, 200, 42)
        panel_s = pygame.Surface(pill.size, pygame.SRCALPHA)
        pygame.draw.rect(panel_s, (10, 15, 30, 205), panel_s.get_rect(), border_radius=8)
        border_c = THEME.CYAN_BRIGHT if is_jump else THEME.PANEL_BORDER_BRIGHT
        pygame.draw.rect(panel_s, (*border_c, 220), panel_s.get_rect(), 1, border_radius=8)
        surface.blit(panel_s, pill.topleft)

        typo.draw_text(surface, f"OUT {out_v:.3f}  |  PIPES {pipes}", (pill.left + 10, pill.top + 6), size=10, color=THEME.TEXT_SECONDARY, mono=True)
        typo.draw_text(surface, f"ACTION: {dec}", (pill.left + 10, pill.top + 22), size=11, color=THEME.CYAN_BRIGHT if is_jump else THEME.TEXT_PRIMARY, bold=True, mono=True)
        typo.draw_text(surface, fit_str, (pill.right - 10, pill.top + 22), size=10, color=THEME.VIOLET_GLOW, mono=True, align="topright")

        if self._replay is not None and self._replay.finished:
            end_box = pygame.Rect(vp.centerx - 165, vp.centery - 46, 330, 92)
            draw_glass_panel(surface, end_box, alpha=230, radius=10, border_color=THEME.WARNING)
            typo.draw_text(surface, f"REPLAY FINISHED — DNN #{self._replay.genome_id}", (end_box.centerx, end_box.top + 16), size=12, color=THEME.WARNING, bold=True, align="center")
            typo.draw_text(
                surface,
                f"Pipes: {self._replay.env.get_score()}  |  Time: {self._replay.env.scoring.survival_time:.2f}s  |  {self._replay.env.last_collision.source.value}",
                (end_box.centerx, end_box.top + 40),
                size=11,
                color=THEME.TEXT_PRIMARY,
                mono=True,
                align="center",
            )
            typo.draw_text(surface, "Press RESTART to replay again, or END RPL", (end_box.centerx, end_box.top + 64), size=10, color=THEME.TEXT_SECONDARY, align="center")

        if self._transition_timer > 0.0 and self._transition_info is not None and self._replay is None:
            ti = self._transition_info
            gen_done = int(ti.get("generation", 0)) + 1
            alpha = min(228, int(228 * min(1.0, self._transition_timer / 0.6)))
            banner = pygame.Rect(vp.left + 28, vp.top + 8, 294, 56)
            bs = pygame.Surface(banner.size, pygame.SRCALPHA)
            pygame.draw.rect(bs, (16, 23, 46, alpha), bs.get_rect(), border_radius=8)
            pygame.draw.rect(bs, (*THEME.VIOLET_GLOW, alpha), bs.get_rect(), 1, border_radius=8)
            surface.blit(bs, banner.topleft)
            phase = "EVOLVING NEXT GENERATION..." if self._transition_timer < 1.1 else f"GENERATION {gen_done:02d} COMPLETE"
            typo.draw_text(surface, phase, (banner.left + 10, banner.top + 7), size=11, color=THEME.CYAN_BRIGHT, bold=True)
            typo.draw_text(
                surface,
                f"Eval: {ti.get('evaluated_count', 0)}  |  Best: {float(ti.get('best_fitness', 0.0)):.2f}  |  Avg: {float(ti.get('avg_fitness', 0.0)):.2f}",
                (banner.left + 10, banner.top + 24),
                size=10,
                color=THEME.TEXT_PRIMARY,
                mono=True,
            )
            typo.draw_text(
                surface,
                f"Gen Best: #{ti.get('champion_genome_id', '-')}  |  Best Pipes: {ti.get('best_pipes_passed', 0)}",
                (banner.left + 10, banner.top + 39),
                size=10,
                color=THEME.VIOLET_GLOW,
                mono=True,
            )

    def _draw_population_strip(
        self,
        surface: pygame.Surface,
        typo: Typography,
        snap: DnnEvoSnapshot,
    ) -> None:
        self._pop_hitboxes = []
        strip = self.pop_strip_rect
        roster = snap.genome_roster
        if not roster:
            typo.draw_text(surface, f"DNN POPULATION ({snap.population_size}): Initializing...", (strip.left, strip.centery), size=10, color=THEME.TEXT_MUTED, align="midleft")
            return

        by_id = sorted(roster, key=lambda g: g.genome_id)
        cols = 40
        cell_w, cell_h, gap = 13, 9, 2
        sel_id = self._replay.genome_id if self._replay is not None else snap.selected_genome_id
        if sel_id is None and snap.selected_genome is not None:
            sel_id = snap.selected_genome.genome_id

        for idx, g in enumerate(by_id[:80]):
            r = idx // cols
            c = idx % cols
            rect = pygame.Rect(strip.left + c * (cell_w + gap), strip.top + r * (cell_h + gap), cell_w, cell_h)
            self._pop_hitboxes.append((rect, g.genome_id))

            if g.genome_id == sel_id:
                col = THEME.CYAN_BRIGHT
            elif g.alive:
                col = THEME.SUCCESS
            elif g.status == "CAP_REACHED":
                col = THEME.VIOLET_GLOW
            else:
                col = (52, 62, 90)
            pygame.draw.rect(surface, col, rect, border_radius=2)
            if snap.champion_id is not None and g.genome_id == snap.champion_id:
                pygame.draw.rect(surface, THEME.WARNING, rect, 1, border_radius=2)
            elif g.genome_id == sel_id:
                pygame.draw.rect(surface, (255, 255, 255), rect, 1, border_radius=2)

        typo.draw_text(
            surface,
            "Cyan=Viewed  Green=Alive  Slate=Ended  Gold=Champ (click any DNN genome)",
            (strip.left, strip.bottom - 3),
            size=9,
            color=THEME.TEXT_MUTED,
            align="midleft",
        )

    def _draw_main_network_panel(
        self,
        surface: pygame.Surface,
        typo: Typography,
        snap: DnnEvoSnapshot,
        mouse_pos: tuple[int, int],
    ) -> None:
        draw_glass_panel(surface, self.net_panel_rect, alpha=238, radius=12, border_width=1)
        model = self._displayed_model
        gid = self._replay.genome_id if self._replay is not None else (
            snap.selected_genome.genome_id if snap.selected_genome is not None else snap.champion_id
        )
        dims_str = "-".join(str(d) for d in snap.dimensions)

        if model is not None:
            s = model.summarize()
            title = f"DEEP NEURAL NETWORK — GENOME #{gid if gid is not None else '-'}"
            sub = f"[{dims_str}] | {s.total_neurons}N | {s.trainable_parameters:,}P"
            status_txt = "LIVE SYNC" if self._displayed_is_live else "INACTIVE"
            status_col = THEME.CYAN_BRIGHT if self._displayed_is_live else THEME.WARNING
        else:
            title = "DEEP NEURAL NETWORK"
            sub = "No network loaded"
            status_txt = "EMPTY"
            status_col = THEME.TEXT_MUTED

        typo.draw_text(surface, title, (654, 60), size=12, color=THEME.VIOLET_GLOW, bold=True)
        typo.draw_text(surface, sub, (654, 73), size=10, color=THEME.TEXT_SECONDARY, mono=True)

        self.btn_arch_cycle.draw(surface, typo)

        pill = pygame.Rect(1046, 59, 96, 24)
        pygame.draw.rect(surface, THEME.PANEL_BG_ALT, pill, border_radius=6)
        pygame.draw.rect(surface, status_col, pill, 1, border_radius=6)
        typo.draw_text(surface, status_txt, pill.center, size=10, color=status_col, bold=True, align="center")

        self.btn_fit_net.draw(surface, typo)
        self.btn_reset_net.draw(surface, typo)

        if model is not None:
            token = (gid or 0) + snap.generations_completed * 10000
            self.net_renderer.render(
                surface=surface,
                viewport_rect=self.net_viewport_rect,
                camera=self.camera,
                model=model,
                trace=self._displayed_trace if self._displayed_is_live else None,
                stepper=self.stepper,
                typo=typo,
                mouse_pos=mouse_pos,
                epoch_step_token=token,
            )

        self._draw_net_io_strip(surface, typo, model)

    def _draw_net_io_strip(
        self,
        surface: pygame.Surface,
        typo: Typography,
        model: DeepNeuralNetwork | None,
    ) -> None:
        strip = self.net_io_strip_rect
        pygame.draw.rect(surface, THEME.PANEL_BG_ALT, strip, border_radius=8)
        pygame.draw.rect(surface, THEME.PANEL_BORDER, strip, 1, border_radius=8)
        if model is None:
            return

        trace = self._displayed_trace if self._displayed_is_live else None
        short_names = ("Y Pos", "Y Vel", "Pipe DX", "Top Gap", "Bot Gap")
        for idx, lbl in enumerate(short_names):
            row_y = strip.top + 4 + idx * 11
            val = float(trace.input_values[idx]) if (trace is not None and idx < len(trace.input_values)) else None
            typo.draw_text(surface, lbl, (strip.left + 8, row_y), size=9, color=THEME.TEXT_SECONDARY, mono=True)
            bar_x, bar_w = strip.left + 60, 88
            pygame.draw.rect(surface, (16, 22, 40), pygame.Rect(bar_x, row_y + 2, bar_w, 6), border_radius=3)
            if val is not None:
                norm = max(-1.0, min(1.0, val))
                mid = bar_x + bar_w // 2
                fill_w = int(abs(norm) * (bar_w // 2))
                fill_x = mid if norm >= 0 else mid - fill_w
                col = THEME.CYAN_BRIGHT if norm >= 0 else (244, 114, 182)
                pygame.draw.rect(surface, col, pygame.Rect(fill_x, row_y + 2, max(2, fill_w), 6), border_radius=3)
                typo.draw_text(surface, f"{val:+.2f}", (bar_x + bar_w + 6, row_y), size=9, color=THEME.TEXT_PRIMARY, mono=True)
            else:
                typo.draw_text(surface, "N/A", (bar_x + bar_w + 6, row_y), size=9, color=THEME.TEXT_MUTED, mono=True)

        mid_x = strip.left + 216
        pygame.draw.line(surface, THEME.PANEL_BORDER, (mid_x - 8, strip.top + 6), (mid_x - 8, strip.bottom - 6), 1)
        nid = self.net_renderer.selected_neuron_id
        edge = self.net_renderer.selected_connection

        if nid is not None and 0 <= nid < model.total_neurons:
            l_idx, local_i = model.locate_neuron(nid)
            role = "INPUT" if l_idx == 0 else ("OUTPUT" if l_idx == len(model.layers) else f"HIDDEN {l_idx}")
            vals = self.stepper.neuron_values_for_full_layer(l_idx) if self._displayed_is_live else None
            a_str = f"{vals[local_i]:+.4f}" if (vals is not None and local_i < len(vals)) else "INACTIVE"
            if l_idx == 0:
                info_l2 = f"Act: {a_str} (raw input)"
                info_l3 = f"Outgoing Weights: {model.layers[0].out_dim}"
            else:
                dense = model.layers[l_idx - 1]
                z_arr = self.stepper.weighted_sums_for_dense_layer(l_idx - 1) if self._displayed_is_live else None
                z_str = f"{z_arr[local_i]:+.3f}" if (z_arr is not None and local_i < len(z_arr)) else "N/A"
                info_l2 = f"z={z_str}  a={a_str} ({dense.activation_name})"
                info_l3 = f"Bias: {dense.b[local_i]:+.3f}  |  In:{dense.in_dim}"
            typo.draw_text(surface, f"NODE #{nid} [{role} idx={local_i}]", (mid_x, strip.top + 6), size=10, color=VIZ_THEME.SELECTION_GOLD, bold=True)
            typo.draw_text(surface, info_l2, (mid_x, strip.top + 23), size=10, color=THEME.TEXT_PRIMARY, mono=True)
            typo.draw_text(surface, info_l3, (mid_x, strip.top + 40), size=10, color=THEME.TEXT_SECONDARY, mono=True)
        elif edge is not None and 0 <= edge[0] < model.total_neurons and 0 <= edge[1] < model.total_neurons:
            s_l, s_i = model.locate_neuron(edge[0])
            d_l, d_i = model.locate_neuron(edge[1])
            if d_l == s_l + 1 and s_l < len(model.layers):
                w = float(model.layers[s_l].W[d_i, s_i])
                prev_v = self.stepper.neuron_values_for_full_layer(s_l) if self._displayed_is_live else None
                c_str = f"{w * prev_v[s_i]:+.4f}" if (prev_v is not None and s_i < len(prev_v)) else "INACTIVE"
                typo.draw_text(surface, f"EDGE #{edge[0]} -> #{edge[1]} (L{s_l}->L{d_l})", (mid_x, strip.top + 6), size=10, color=THEME.VIOLET_GLOW, bold=True)
                typo.draw_text(surface, f"Weight: {w:+.5f}  |  Contrib: {c_str}", (mid_x, strip.top + 23), size=10, color=THEME.TEXT_PRIMARY, mono=True)
                typo.draw_text(surface, f"Polarity: {'POSITIVE (Cyan)' if w >= 0 else 'NEGATIVE (Pink)'}", (mid_x, strip.top + 40), size=10, color=THEME.TEXT_SECONDARY, mono=True)
        else:
            typo.draw_text(surface, "INSPECTOR: CLICK ANY NEURON OR WEIGHT", (mid_x, strip.top + 8), size=10, color=THEME.TEXT_MUTED, bold=True)
            typo.draw_text(surface, "Drag to pan  |  Wheel to zoom  |  Click ARCH to resize", (mid_x, strip.top + 26), size=10, color=THEME.TEXT_SECONDARY)
            typo.draw_text(surface, f"Hidden Layers: {len(model.layers) - 1}  |  Weights: {model.summarize().weight_count:,}", (mid_x, strip.top + 42), size=9, color=THEME.TEXT_MUTED, mono=True)

        out_x = strip.right - 156
        pygame.draw.line(surface, THEME.PANEL_BORDER, (out_x - 8, strip.top + 6), (out_x - 8, strip.bottom - 6), 1)
        out_val = float(trace.final_output[0]) if trace is not None else None
        thr = self.evo_manager.config.jump_threshold
        dec = ("JUMP" if out_val >= thr else "DO NOTHING") if out_val is not None else "INACTIVE"
        dec_col = THEME.CYAN_BRIGHT if dec == "JUMP" else (THEME.TEXT_MUTED if dec == "INACTIVE" else THEME.TEXT_PRIMARY)
        typo.draw_text(surface, "DNN OUTPUT", (out_x, strip.top + 6), size=10, color=THEME.TEXT_MUTED, bold=True)
        typo.draw_text(surface, f"OUT: {out_val:.4f}" if out_val is not None else "OUT: N/A", (out_x, strip.top + 21), size=11, color=THEME.TEXT_PRIMARY, mono=True)
        typo.draw_text(surface, f"{dec} (>= {thr:.2f})", (out_x, strip.top + 40), size=11, color=dec_col, bold=True, mono=True)

    def _draw_fitness_graph_panel(
        self,
        surface: pygame.Surface,
        typo: Typography,
        snap: DnnEvoSnapshot,
    ) -> None:
        rect = self.graph_panel_rect
        draw_glass_panel(surface, rect, alpha=238, radius=12, border_width=1)
        typo.draw_text(surface, "FITNESS PROGRESS", (rect.left + 12, rect.top + 8), size=11, color=THEME.CYAN_BRIGHT, bold=True)
        typo.draw_text(
            surface,
            f"Pipes Best:{snap.best_pipes_passed}  Avg:{snap.avg_pipes_passed:.2f}  Clust:{snap.species_count}",
            (rect.right - 12, rect.top + 9),
            size=10,
            color=THEME.TEXT_SECONDARY,
            mono=True,
            align="topright",
        )

        plot = pygame.Rect(rect.left + 44, rect.top + 32, rect.width - 58, rect.height - 58)
        pygame.draw.rect(surface, (14, 19, 36), plot, border_radius=8)
        pygame.draw.rect(surface, THEME.PANEL_BORDER, plot, 1, border_radius=8)

        history = snap.history
        if not history:
            typo.draw_text(surface, "Waiting for Generation 1 evaluation to finish...", plot.center, size=11, color=THEME.TEXT_MUTED, align="center")
            return

        best_vals = [float(h.get("best_fitness", 0.0)) for h in history]
        avg_vals = [float(h.get("avg_fitness", 0.0)) for h in history]
        worst_vals = [float(h.get("worst_fitness", 0.0)) for h in history]
        champ_env: list[float] = []
        rmax = 0.0
        for bv in best_vals:
            rmax = max(rmax, bv)
            champ_env.append(rmax)

        y_max = max(5.0, max(best_vals), snap.champion_fitness) * 1.1
        y_min = min(0.0, min(worst_vals))

        for step in (0.25, 0.5, 0.75, 1.0):
            gy = int(plot.bottom - step * plot.height)
            pygame.draw.line(surface, (28, 36, 62), (plot.left + 1, gy), (plot.right - 1, gy), 1)
            typo.draw_text(surface, f"{(y_min + step * (y_max - y_min)):.0f}", (plot.left - 5, gy), size=9, color=THEME.TEXT_MUTED, mono=True, align="midright")

        def _series_pts(vals: list[float]) -> list[tuple[int, int]]:
            n = len(vals)
            span_y = max(1e-6, y_max - y_min)
            pts: list[tuple[int, int]] = []
            for i, v in enumerate(vals):
                px = plot.left + 8 if n == 1 else int(plot.left + 8 + (i / (n - 1)) * (plot.width - 16))
                py = int(plot.bottom - 6 - ((v - y_min) / span_y) * (plot.height - 12))
                pts.append((px, max(plot.top + 3, min(plot.bottom - 3, py))))
            return pts

        for vals, col, width in (
            (worst_vals, (160, 80, 105), 1),
            (avg_vals, THEME.VIOLET_HOVER, 2),
            (best_vals, THEME.CYAN_BRIGHT, 2),
            (champ_env, THEME.WARNING, 1),
        ):
            pts = _series_pts(vals)
            if len(pts) >= 2:
                pygame.draw.lines(surface, col, False, pts, width)
            elif len(pts) == 1:
                pygame.draw.circle(surface, col, pts[0], 3)

        lx, ly = rect.left + 44, rect.bottom - 16
        for lbl, col in (("Best", THEME.CYAN_BRIGHT), ("Avg", THEME.VIOLET_HOVER), ("Worst", (160, 80, 105)), ("Champ", THEME.WARNING)):
            pygame.draw.line(surface, col, (lx, ly + 4), (lx + 12, ly + 4), 2)
            typo.draw_text(surface, lbl, (lx + 16, ly - 1), size=9, color=THEME.TEXT_SECONDARY)
            lx += 64

    def _draw_learning_panel(
        self,
        surface: pygame.Surface,
        typo: Typography,
        snap: DnnEvoSnapshot,
    ) -> None:
        rect = self.learning_panel_rect
        draw_glass_panel(surface, rect, alpha=238, radius=12, border_width=1)
        typo.draw_text(surface, "LEARNING & FAILURES", (rect.left + 12, rect.top + 8), size=12, color=THEME.VIOLET_GLOW, bold=True)
        self.btn_tab_failures.draw(surface, typo)
        self.btn_tab_history.draw(surface, typo)
        self.btn_tab_species.draw(surface, typo)

        typo.draw_text(
            surface,
            "Neuroevolution does not store crash memories: fitness drives selection & mutation.",
            (rect.left + 12, rect.top + 30),
            size=9,
            color=THEME.TEXT_MUTED,
        )

        body = pygame.Rect(rect.left + 10, rect.top + 46, rect.width - 20, rect.height - 54)
        pygame.draw.rect(surface, (14, 19, 36), body, border_radius=8)
        pygame.draw.rect(surface, THEME.PANEL_BORDER, body, 1, border_radius=8)

        if self._middle_tab == "FAILURES":
            failures = snap.recent_failures[:8]
            if not failures:
                typo.draw_text(surface, "Completed DNN crash evaluations will appear here.", body.center, size=10, color=THEME.TEXT_MUTED, align="center")
                return
            for i, f in enumerate(failures):
                ry = body.top + 6 + i * 16
                col = THEME.SUCCESS if f.above_avg else (244, 128, 148)
                tag = ">=avg" if f.above_avg else "<avg"
                line = f"#{f.genome_id} G{f.generation + 1} {f.failure_reason} | Fit {f.fitness:.2f} ({tag}) | P:{f.pipes_passed} | {f.survival_time:.1f}s"
                if len(line) > 58:
                    line = line[:55] + "..."
                typo.draw_text(surface, line, (body.left + 8, ry), size=9, color=col, mono=True)
        elif self._middle_tab == "HISTORY":
            hist = list(reversed(snap.history[-8:]))
            if not hist:
                typo.draw_text(surface, "Generation summary table populates after Gen 1.", body.center, size=10, color=THEME.TEXT_MUTED, align="center")
                return
            typo.draw_text(surface, "GEN   BEST     AVG     WORST   PIPES   CL", (body.left + 8, body.top + 5), size=9, color=THEME.CYAN_BRIGHT, mono=True, bold=True)
            for i, h in enumerate(hist[:7]):
                ry = body.top + 20 + i * 16
                row = (
                    f"{int(h.get('generation', 0)) + 1:>3}   "
                    f"{float(h.get('best_fitness', 0.0)):>6.2f}  "
                    f"{float(h.get('avg_fitness', 0.0)):>6.2f}  "
                    f"{float(h.get('worst_fitness', 0.0)):>6.2f}   "
                    f"{int(h.get('best_pipes_passed', 0)):>4}   "
                    f"{int(h.get('species_count', 0)):>2}"
                )
                typo.draw_text(surface, row, (body.left + 8, ry), size=10, color=THEME.TEXT_PRIMARY, mono=True)
        else:
            clusters = snap.species_details[:7]
            if not clusters:
                typo.draw_text(surface, "Weight diversity clusters appear after Gen 1.", body.center, size=10, color=THEME.TEXT_MUTED, align="center")
                return
            typo.draw_text(surface, f"GENETIC DIVERSITY CLUSTERS ({snap.species_count})", (body.left + 8, body.top + 5), size=9, color=THEME.CYAN_BRIGHT, bold=True)
            tot_pop = max(1, sum(c.size for c in snap.species_details))
            for i, cl in enumerate(clusters):
                ry = body.top + 22 + i * 16
                bar_w = int(140 * (cl.size / tot_pop))
                pygame.draw.rect(surface, THEME.VIOLET_PRIMARY, pygame.Rect(body.left + 8, ry + 2, max(4, bar_w), 9), border_radius=3)
                typo.draw_text(
                    surface,
                    f"C#{cl.species_id:<2}  size={cl.size:<3}  best={cl.fitness:.2f}  avg={cl.adjusted_fitness:.2f}",
                    (body.left + 158, ry),
                    size=10,
                    color=THEME.TEXT_PRIMARY,
                    mono=True,
                )

    def _draw_evolution_engine_panel(
        self,
        surface: pygame.Surface,
        typo: Typography,
        snap: DnnEvoSnapshot,
    ) -> None:
        rect = self.evolution_panel_rect
        draw_glass_panel(surface, rect, alpha=238, radius=12, border_width=1)
        typo.draw_text(surface, "EVOLUTION ENGINE", (rect.left + 12, rect.top + 8), size=12, color=THEME.CYAN_BRIGHT, bold=True)
        self.btn_tab_events.draw(surface, typo)
        self.btn_tab_mutations.draw(surface, typo)

        ms = snap.mutation_summary
        if ms is not None:
            ms_line = (
                f"Last Repro: {ms.offspring_count} DNNs | {ms.weights_mutated_total:,}Δw "
                f"{ms.biases_mutated_total}Δb (avg={ms.mean_abs_delta:.3f})"
            )
        else:
            ms_line = "Awaiting first DNN crossover & Gaussian mutation cycle..."
        typo.draw_text(surface, ms_line, (rect.left + 12, rect.top + 30), size=9, color=THEME.TEXT_SECONDARY, mono=True)

        body = pygame.Rect(rect.left + 10, rect.top + 46, rect.width - 20, rect.height - 54)
        pygame.draw.rect(surface, (14, 19, 36), body, border_radius=8)
        pygame.draw.rect(surface, THEME.PANEL_BORDER, body, 1, border_radius=8)

        if self._evo_tab == "EVENTS":
            events = snap.evolution_events[:8]
            if not events:
                typo.draw_text(surface, "Chronological DNN evolution events appear here.", body.center, size=10, color=THEME.TEXT_MUTED, align="center")
                return
            cat_colors = {
                "INIT": THEME.CYAN_BRIGHT,
                "EVAL": THEME.TEXT_PRIMARY,
                "SPECIES": THEME.VIOLET_GLOW,
                "MUTATION": (244, 114, 182),
                "CHAMPION": THEME.WARNING,
                "GEN": THEME.SUCCESS,
            }
            for i, ev in enumerate(events):
                ry = body.top + 6 + i * 16
                col = cat_colors.get(ev.category, THEME.TEXT_SECONDARY)
                txt = f"[{ev.category[:3]}] {ev.message}"
                if len(txt) > 58:
                    txt = txt[:55] + "..."
                typo.draw_text(surface, txt, (body.left + 8, ry), size=9, color=col, mono=True)
        else:
            if ms is None or not ms.sample_details:
                typo.draw_text(surface, "Parent -> Offspring parameter mutations appear after Gen 1.", body.center, size=10, color=THEME.TEXT_MUTED, align="center")
                return
            y_cursor = body.top + 6
            for det in ms.sample_details[:4]:
                typo.draw_text(surface, det.summary_text, (body.left + 8, y_cursor), size=10, color=(244, 114, 182), mono=True, bold=True)
                y_cursor += 14
                typo.draw_text(surface, f"{det.sample_diff}  |  maxΔ={det.max_abs_delta:.3f}", (body.left + 16, y_cursor), size=9, color=THEME.TEXT_SECONDARY, mono=True)
                y_cursor += 16

    def _draw_bottom_bar(
        self,
        surface: pygame.Surface,
        typo: Typography,
        snap: DnnEvoSnapshot,
    ) -> None:
        draw_glass_panel(surface, self.bottom_bar_rect, alpha=242, radius=10, border_width=1)
        for btn in (
            self.btn_fresh,
            self.btn_continue,
            self.btn_pause,
            self.btn_stop,
            self.btn_save,
            self.btn_load,
            self.btn_replay,
            self.btn_menu,
        ):
            btn.draw(surface, typo)

        msg = self._local_notice if self._local_notice_timer > 0.0 else (snap.last_error or snap.status_message)
        msg_col = THEME.DANGER if snap.last_error and self._local_notice_timer <= 0.0 else THEME.TEXT_SECONDARY
        if len(msg) > 58:
            msg = msg[:55] + "..."
        typo.draw_text(surface, msg, (730, self.bottom_bar_rect.centery), size=11, color=msg_col, align="midleft")
