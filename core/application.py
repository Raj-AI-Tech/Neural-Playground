"""Main desktop application orchestrating rendering, audio, UI, and simulation."""

from __future__ import annotations

import math

import pygame

from ai.live_demo import LiveAIDemoSession
from ai.training_config import TrainingConfig
from ai.training_manager import TrainingManager
from ai.training_statistics import TrainingState
from audio.audio_manager import AudioManager
from controllers.human_controller import HumanController
from core.clock import SimulationClock
from core.diagnostics import ThrottledDiagnosticLogger
from core.event_manager import EventManager, ViewportTransform
from core.state_manager import StateManager
from dnn.architecture import build_preset_architecture
from dnn.neuroevolution import DeepNeuroEvolutionManager, DnnEvoConfig
from dnn.trainer import DNNTrainingManager
from game.environment import FlappyEnvironment
from game.game_renderer import GameRenderer
from game.game_state import GameState
from storage.dnn_storage import DNNStorageManager
from storage.score_manager import ScoreManager
from storage.settings_manager import SettingsManager
from ui.deep_nn_lab import DeepNeuralNetworkLabScreen
from ui.game_over import GameOverScreen
from ui.hud import GameHUD
from ui.live_demo_hud import LiveDemoOverlay
from ui.main_menu import MainMenuScreen
from ui.neural_evolution_studio import NeuralEvolutionStudioScreen
from ui.neural_network_lab import NeuralNetworkLabScreen
from ui.pause_menu import PauseMenuScreen
from ui.settings_menu import SettingsMenuScreen
from ui.theme import THEME
from ui.training_dashboard import TrainingDashboardScreen
from ui.typography import Typography
from visualization.visualization_manager import VisualizationManager


class NeuralPlaygroundApp:
    """Coordinates the desktop window, fixed-timestep game loop, and all subsystems."""

    APP_TITLE = "NEURAL PLAYGROUND  //  NEAT Neuroevolution Lab"

    def __init__(
        self,
        settings_manager: SettingsManager | None = None,
        training_config: TrainingConfig | None = None,
    ) -> None:
        pygame.init()
        pygame.font.init()

        self.settings = settings_manager or SettingsManager()
        self.scores = ScoreManager()

        disp = self.settings.data["display"]
        self.logical_width = int(disp["logical_width"])
        self.logical_height = int(disp["logical_height"])
        self._windowed_size = (int(disp["window_width"]), int(disp["window_height"]))
        self._fullscreen = bool(disp["fullscreen"])

        self.viewport = ViewportTransform(self.logical_width, self.logical_height)
        self.screen = self._create_window(self._windowed_size, self._fullscreen)
        pygame.display.set_caption(self.APP_TITLE)
        self.logical_surface = pygame.Surface((self.logical_width, self.logical_height))

        # Core simulation & controls
        sim_cfg = self.settings.build_simulation_config()
        self.env = FlappyEnvironment(
            config=sim_cfg,
            initial_best_score=self.scores.best_score,
        )
        self.controller = HumanController()

        # Audio
        aud = self.settings.data["audio"]
        self.audio = AudioManager(
            master_volume=float(aud["master_volume"]),
            sfx_volume=float(aud["sfx_volume"]),
            music_enabled=bool(aud["music_enabled"]),
        )
        if bool(aud["music_enabled"]):
            self.audio.start_music()

        # Timing, state, events, rendering
        self.clock = SimulationClock(
            fixed_dt=sim_cfg.fixed_dt,
            target_fps=int(disp["target_fps"]),
            game_speed=float(self.settings.get("gameplay", "game_speed", 1.0)),
        )
        self.state_manager = StateManager(GameState.MAIN_MENU)
        self.event_manager = EventManager(self.viewport)
        self.renderer = GameRenderer(
            world_width=self.logical_width,
            world_height=self.logical_height,
            ground_height=int(sim_cfg.ground_height),
            pipe_width=int(sim_cfg.pipe_width),
        )
        self.renderer.visual_effects = bool(disp["visual_effects"])

        # Neuroevolution Training Manager (Phase 2) & Isolated Live AI Demo
        gui_training_config = training_config or TrainingConfig(training_speed=2.0)
        self.training_manager = TrainingManager(
            training_config=gui_training_config,
            sim_config_provider=self.settings.build_simulation_config,
        )
        self.live_demo = LiveAIDemoSession(
            training_config=gui_training_config,
            sim_config_provider=self.settings.build_simulation_config,
            training_manager=self.training_manager,
        )
        self.demo_clock = SimulationClock(
            fixed_dt=sim_cfg.fixed_dt,
            target_fps=int(disp["target_fps"]),
            game_speed=self.live_demo.speed_multiplier,
        )
        self.diagnostics = ThrottledDiagnosticLogger(interval_seconds=1.5)
        self._active_mode: str = "human"  # "human" or "live_ai_demo"
        self._nn_lab_return_state: GameState = GameState.MAIN_MENU

        self.viz_manager = VisualizationManager(
            training_manager=self.training_manager,
            live_demo=self.live_demo,
            on_evaluate_in_demo=self._start_live_ai_demo,
        )

        # Deep Neural Network Explorer (MODE B - Independent gradient architecture lab)
        base_dnn_dir = self.training_manager.training_config.checkpoint_dir.parent
        self.dnn_evo_manager = DeepNeuroEvolutionManager(
            config=DnnEvoConfig(checkpoint_dir=base_dnn_dir / "dnn_evo"),
            sim_config_provider=self.settings.build_simulation_config,
        )
        self.dnn_manager = DNNTrainingManager(architecture=build_preset_architecture("large"))
        self.dnn_storage = DNNStorageManager(
            models_dir=base_dnn_dir / "dnn_models",
            exports_dir=base_dnn_dir / "dnn_exports",
        )

        # UI Views
        self.typo = Typography()
        self.hud = GameHUD()
        self.main_menu = MainMenuScreen(
            on_play=self._enter_ready_state,
            on_live_demo=self._start_live_ai_demo,
            on_training=self._open_training_dashboard,
            on_network_lab=lambda: self._open_neural_network_lab("live_demo"),
            on_settings=self._open_settings,
            on_quit=self._request_quit,
            on_studio=lambda: self.open_neural_evolution_studio(auto_start_fresh=True),
            on_deep_nn_lab=self.open_deep_nn_lab,
        )
        self.neural_evolution_studio = NeuralEvolutionStudioScreen(
            dnn_evo_manager=self.dnn_evo_manager,
            sim_config_provider=self.settings.build_simulation_config,
            on_back=self._close_neural_evolution_studio,
        )
        self.neural_network_lab = NeuralNetworkLabScreen(
            viz_manager=self.viz_manager,
            on_back=self._close_neural_network_lab,
            on_run_in_demo=self._start_live_ai_demo,
            on_switch_dnn=self.open_deep_nn_lab,
        )
        self.deep_nn_lab = DeepNeuralNetworkLabScreen(
            dnn_manager=self.dnn_manager,
            dnn_storage=self.dnn_storage,
            on_switch_neat=lambda: self._open_neural_network_lab("live_demo"),
            on_back=self._close_deep_nn_lab,
        )
        self.live_demo_overlay = LiveDemoOverlay(
            on_toggle_pause=self._toggle_demo_pause,
            on_replay=self._replay_live_demo,
            on_switch_genome=self._switch_demo_genome,
            on_speed_change=self._set_demo_speed,
            on_main_menu=self._return_to_menu,
        )
        self.training_dashboard = TrainingDashboardScreen(
            training_manager=self.training_manager,
            on_back_to_menu=self._return_to_menu,
            on_open_network_lab=lambda: self._open_neural_network_lab("live_training"),
        )
        self.settings_menu = SettingsMenuScreen(
            settings=self.settings,
            on_apply=self._apply_settings,
            on_back=self._close_settings,
        )
        self.pause_menu = PauseMenuScreen(
            on_resume=self._resume_game,
            on_restart=self._restart_run,
            on_main_menu=self._return_to_menu,
        )
        self.game_over_screen = GameOverScreen(
            on_restart=self._restart_run,
            on_main_menu=self._return_to_menu,
        )

        self._running = True
        self._is_new_best = False
        self._idle_time = 0.0
        self._menu_scroll = 0.0
        self.diagnostics.log_event(
            f"Application initialized in state={self.state_manager.state.value} "
            f"(logical={self.logical_width}x{self.logical_height})"
        )

    def _create_window(self, size: tuple[int, int], fullscreen: bool) -> pygame.Surface:
        if fullscreen:
            info = pygame.display.Info()
            win_size = (info.current_w or size[0], info.current_h or size[1])
            surface = pygame.display.set_mode(win_size, pygame.FULLSCREEN)
        else:
            surface = pygame.display.set_mode(size, pygame.RESIZABLE)
        self.viewport.update(*surface.get_size())
        return surface

    def _toggle_fullscreen(self) -> None:
        self._fullscreen = not self._fullscreen
        self.settings.set("display", "fullscreen", self._fullscreen)
        self.settings.save()
        self.screen = self._create_window(self._windowed_size, self._fullscreen)
        self.settings_menu.sync_from_settings()

    def _toggle_perf_hud(self) -> None:
        current = bool(self.settings.get("display", "show_performance_hud", False))
        self.settings.set("display", "show_performance_hud", not current)
        self.settings.save()
        self.settings_menu.sync_from_settings()

    def _apply_settings(self) -> None:
        """Propagate settings changes immediately to display, audio, clock, and simulation."""
        disp = self.settings.data["display"]
        aud = self.settings.data["audio"]
        gameplay = self.settings.data["gameplay"]

        want_fullscreen = bool(disp["fullscreen"])
        if want_fullscreen != self._fullscreen:
            self._fullscreen = want_fullscreen
            self.screen = self._create_window(self._windowed_size, self._fullscreen)

        self.renderer.visual_effects = bool(disp["visual_effects"])
        self.clock.game_speed = float(gameplay["game_speed"])
        self.clock.target_fps = int(disp["target_fps"])

        self.audio.configure(
            master_volume=float(aud["master_volume"]),
            sfx_volume=float(aud["sfx_volume"]),
            music_enabled=bool(aud["music_enabled"]),
        )

        sim_cfg = self.settings.build_simulation_config()
        self.env.apply_config(sim_cfg)

    def _enter_ready_state(self) -> None:
        self._active_mode = "human"
        self.env.apply_config(self.settings.build_simulation_config())
        self.env.reset(best_score=self.scores.best_score)
        self.controller.reset()
        self.renderer.clear_particles()
        self.clock.reset_accumulator()
        self._is_new_best = False
        self.state_manager.set_state(GameState.READY)
        self.diagnostics.log_event("Transitioned to READY (Human Play)")

    def _start_live_ai_demo(self) -> None:
        self._active_mode = "live_ai_demo"
        cand = self.live_demo.start_session()
        self.renderer.clear_particles()
        self.demo_clock.fixed_dt = self.live_demo.env.config.fixed_dt
        self.demo_clock.game_speed = self.live_demo.speed_multiplier
        self.demo_clock.reset_accumulator()
        self.demo_clock.prime_step()
        self.live_demo_overlay.sync_speed(self.live_demo.speed_multiplier)
        self.live_demo_overlay.is_game_over = False
        self.state_manager.set_state(GameState.LIVE_AI_DEMO, transition=False)
        self.diagnostics.log_event(
            f"Started LIVE_AI_DEMO with Genome #{cand.genome_id} "
            f"(gen={cand.generation}, source={cand.source_label}, trained={cand.is_trained})"
        )

    def _replay_live_demo(self) -> None:
        self._active_mode = "live_ai_demo"
        cand = self.live_demo.replay()
        self.renderer.clear_particles()
        self.demo_clock.reset_accumulator()
        self.demo_clock.prime_step()
        self.live_demo_overlay.is_game_over = False
        self.state_manager.set_state(GameState.LIVE_AI_DEMO, transition=False)
        self.diagnostics.log_event(
            f"Replayed LIVE_AI_DEMO Genome #{cand.genome_id} (gen={cand.generation})"
        )

    def _switch_demo_genome(self) -> None:
        self._active_mode = "live_ai_demo"
        cand = self.live_demo.switch_genome(step=1)
        self.renderer.clear_particles()
        self.demo_clock.reset_accumulator()
        self.demo_clock.prime_step()
        self.live_demo_overlay.is_game_over = False
        self.state_manager.set_state(GameState.LIVE_AI_DEMO, transition=False)
        self.diagnostics.log_event(
            f"Switched LIVE_AI_DEMO to Genome #{cand.genome_id} "
            f"(gen={cand.generation}, source={cand.source_label})"
        )

    def _set_demo_speed(self, speed: float) -> None:
        self.live_demo.set_speed(speed)
        self.demo_clock.game_speed = self.live_demo.speed_multiplier
        self.live_demo_overlay.sync_speed(self.live_demo.speed_multiplier)
        self.diagnostics.log_event(f"LIVE_AI_DEMO speed set to {speed:.1f}x")

    def _toggle_demo_pause(self) -> None:
        state = self.state_manager.state
        if state == GameState.LIVE_AI_DEMO:
            self.state_manager.set_state(GameState.PAUSED, transition=False)
            self.diagnostics.log_event("LIVE_AI_DEMO paused")
        elif state == GameState.PAUSED and self._active_mode == "live_ai_demo":
            self._resume_game()

    def _restart_run(self) -> None:
        if self._active_mode == "live_ai_demo":
            self._replay_live_demo()
        else:
            self._enter_ready_state()

    def _open_settings(self) -> None:
        self.settings_menu.sync_from_settings()
        self.state_manager.set_state(GameState.SETTINGS)

    def _open_training_dashboard(self) -> None:
        self.state_manager.set_state(GameState.TRAINING)
        if self.training_manager.get_snapshot().training_state == TrainingState.IDLE:
            self.training_manager.start()
        self.diagnostics.log_event("Opened TRAINING dashboard")

    def open_neural_evolution_studio(self, auto_start_fresh: bool = True) -> None:
        """Open the dedicated NEURAL EVOLUTION STUDIO screen (defaults to Fresh Experiment)."""
        self.neural_evolution_studio.on_enter(auto_start_fresh=auto_start_fresh)
        self.state_manager.set_state(GameState.NEURAL_EVOLUTION_STUDIO, transition=False)
        self.diagnostics.log_event(
            f"Opened NEURAL_EVOLUTION_STUDIO (auto_start_fresh={auto_start_fresh})"
        )

    def _close_neural_evolution_studio(self) -> None:
        self.dnn_evo_manager.stop()
        self._return_to_menu()

    def open_deep_nn_lab(self) -> None:
        """Open MODE B: Independent Deep Neural Network Explorer Lab."""
        self.state_manager.set_state(GameState.DEEP_NN_LAB, transition=False)
        self.diagnostics.log_event("Opened DEEP_NN_LAB (MODE B)")

    def _close_deep_nn_lab(self) -> None:
        self.dnn_manager.stop_training()
        self._return_to_menu()

    def _open_neural_network_lab(self, source_mode: str = "live_demo") -> None:
        curr = self.state_manager.state
        self._nn_lab_return_state = (
            GameState.TRAINING if curr == GameState.TRAINING else GameState.MAIN_MENU
        )
        self.neural_network_lab.on_enter(source_mode=source_mode)
        self.state_manager.set_state(GameState.NEURAL_NETWORK_LAB, transition=False)
        self.diagnostics.log_event(f"Opened NEURAL_NETWORK_LAB (source={source_mode})")

    def _close_neural_network_lab(self) -> None:
        target = self._nn_lab_return_state
        self.state_manager.set_state(target, transition=False)
        self.diagnostics.log_event(f"Closed NEURAL_NETWORK_LAB -> {target.value}")

    def _close_settings(self) -> None:
        self.state_manager.set_state(GameState.MAIN_MENU)

    def _resume_game(self) -> None:
        if self._active_mode == "live_ai_demo":
            self.demo_clock.reset_accumulator()
            self.state_manager.set_state(GameState.LIVE_AI_DEMO, transition=False)
            self.diagnostics.log_event("Resumed LIVE_AI_DEMO")
        else:
            self.clock.reset_accumulator()
            self.state_manager.set_state(GameState.PLAYING, transition=False)
            self.diagnostics.log_event("Resumed Human PLAYING")

    def _return_to_menu(self) -> None:
        self._active_mode = "human"
        self.env.reset(best_score=self.scores.best_score)
        self.controller.reset()
        self.renderer.clear_particles()
        self.live_demo_overlay.is_game_over = False
        self.state_manager.set_state(GameState.MAIN_MENU)
        self.diagnostics.log_event("Returned to MAIN_MENU")

    def _request_quit(self) -> None:
        self._running = False

    def _active_ui_handler(self) -> object | None:
        state = self.state_manager.state
        if state == GameState.MAIN_MENU:
            return self.main_menu
        if state == GameState.NEURAL_EVOLUTION_STUDIO:
            return self.neural_evolution_studio
        if state == GameState.LIVE_AI_DEMO:
            return self.live_demo_overlay
        if state == GameState.NEURAL_NETWORK_LAB:
            return self.neural_network_lab
        if state == GameState.DEEP_NN_LAB:
            return self.deep_nn_lab
        if state == GameState.TRAINING:
            return self.training_dashboard
        if state == GameState.SETTINGS:
            return self.settings_menu
        if state == GameState.PAUSED:
            return self.pause_menu
        if state == GameState.GAME_OVER:
            if self._active_mode == "live_ai_demo":
                return self.live_demo_overlay
            return self.game_over_screen
        return None

    def run(self, max_frames: int | None = None) -> None:
        """Execute the main application loop (optional max_frames for automated smoke tests)."""
        frame_count = 0
        try:
            while self._running:
                real_dt = self.clock.tick()
                self._process_frame_events()
                if not self._running:
                    break
                self._update(real_dt)
                self._render()
                frame_count += 1
                if max_frames is not None and frame_count >= max_frames:
                    break
        finally:
            self.shutdown()

    def _process_frame_events(self) -> None:
        events = pygame.event.get()
        state = self.state_manager.state
        cmds = self.event_manager.process_events(
            events=events,
            state=state,
            controller=self.controller,
            ui_handler=self._active_ui_handler(),
        )

        if cmds.quit_requested:
            self._running = False
            return

        if cmds.resize_size is not None and not self._fullscreen:
            self._windowed_size = cmds.resize_size
            self.screen = pygame.display.set_mode(
                self._windowed_size,
                pygame.RESIZABLE,
            )
            self.viewport.update(*self.screen.get_size())
            self.settings.set("display", "window_width", self._windowed_size[0])
            self.settings.set("display", "window_height", self._windowed_size[1])
            self.settings.save()

        if cmds.focus_lost or cmds.focus_gained:
            self.clock.reset_accumulator()
            self.demo_clock.reset_accumulator()

        if cmds.toggle_fullscreen:
            self._toggle_fullscreen()

        if cmds.toggle_perf_hud:
            self._toggle_perf_hud()

        if cmds.pause_or_back:
            if state == GameState.PLAYING:
                self.state_manager.set_state(GameState.PAUSED, transition=False)
                self.diagnostics.log_event("Paused Human PLAYING")
            elif state == GameState.LIVE_AI_DEMO:
                self.state_manager.set_state(GameState.PAUSED, transition=False)
                self.diagnostics.log_event("Paused LIVE_AI_DEMO")
            elif state == GameState.PAUSED:
                self._resume_game()
            elif state == GameState.SETTINGS:
                self._close_settings()
            elif state == GameState.TRAINING:
                self.training_manager.stop()
                self._return_to_menu()
            elif state == GameState.NEURAL_EVOLUTION_STUDIO:
                if self.neural_evolution_studio._replay is not None:
                    self.neural_evolution_studio._on_stop()
                else:
                    self._close_neural_evolution_studio()
            elif state == GameState.NEURAL_NETWORK_LAB:
                self._close_neural_network_lab()
            elif state == GameState.DEEP_NN_LAB:
                self._close_deep_nn_lab()
            elif state == GameState.READY:
                self._return_to_menu()
            elif state == GameState.GAME_OVER:
                self._return_to_menu()

        if cmds.switch_genome and (
            state == GameState.LIVE_AI_DEMO
            or (state == GameState.GAME_OVER and self._active_mode == "live_ai_demo")
        ):
            self._switch_demo_genome()
            return

        if cmds.restart and state in (
            GameState.PLAYING,
            GameState.LIVE_AI_DEMO,
            GameState.PAUSED,
            GameState.GAME_OVER,
        ):
            self._restart_run()
            return

        if cmds.confirm:
            if state == GameState.MAIN_MENU:
                self._enter_ready_state()
                return
            if state == GameState.GAME_OVER:
                self._restart_run()
                return

        if cmds.start_and_jump and state == GameState.READY:
            self.clock.prime_step()
            self.state_manager.set_state(GameState.PLAYING, transition=False)

    def _update(self, real_dt: float) -> None:
        self.state_manager.update_transition(real_dt)
        self.hud.update(real_dt)
        mouse_pos = self.viewport.window_to_logical(pygame.mouse.get_pos())
        state = self.state_manager.state

        if state in (GameState.MAIN_MENU, GameState.SETTINGS):
            self._idle_time += real_dt
            self._menu_scroll += 95.0 * real_dt
            self.env.bird.y = self.env.config.bird_start_y + math.sin(self._idle_time * 3.0) * 12.0
            self.env.bird.rotation = math.cos(self._idle_time * 3.0) * 6.0
            self.env.bird.update_wing(real_dt, idle=True)
            self.renderer.update_effects(real_dt)
            if state == GameState.MAIN_MENU:
                self.main_menu.update(mouse_pos, real_dt)
            else:
                self.settings_menu.update(mouse_pos, real_dt)
            return

        if state == GameState.READY:
            self._idle_time += real_dt
            self.env.bird.y = self.env.config.bird_start_y + math.sin(self._idle_time * 3.6) * 8.0
            self.env.bird.rotation = 0.0
            self.env.bird.update_wing(real_dt, idle=True)
            self.renderer.update_effects(real_dt)
            return

        if state == GameState.TRAINING:
            self.training_dashboard.update(mouse_pos, real_dt)
            return

        if state == GameState.NEURAL_EVOLUTION_STUDIO:
            self.neural_evolution_studio.update(real_dt, mouse_pos)
            return

        if state == GameState.NEURAL_NETWORK_LAB:
            self.neural_network_lab.update(mouse_pos, real_dt)
            return

        if state == GameState.DEEP_NN_LAB:
            self.deep_nn_lab.update(real_dt, mouse_pos)
            return

        if state == GameState.LIVE_AI_DEMO:
            self.renderer.update_effects(real_dt)
            self.live_demo_overlay.update(mouse_pos, real_dt, is_paused=False, is_game_over=False)
            steps = self.demo_clock.consume_steps(real_dt, active=True, max_substeps=20)
            for _ in range(steps):
                result = self.live_demo.step_once()
                if result.info.get("jumped") and self.live_demo.speed_multiplier <= 5.0:
                    self.audio.play_sfx("jump")
                    self.renderer.spawn_jump_particles(self.live_demo.env.bird.x, self.live_demo.env.bird.y)
                if result.info.get("scored") and self.live_demo.speed_multiplier <= 5.0:
                    self.audio.play_sfx("score")
                    self.renderer.spawn_score_particles(self.live_demo.env.bird.x, self.live_demo.env.bird.y - 16)
                if result.done:
                    self.audio.play_sfx("collision")
                    self.renderer.spawn_impact_particles(self.live_demo.env.bird.x, self.live_demo.env.bird.y)
                    self.live_demo_overlay.is_game_over = True
                    self.state_manager.set_state(GameState.GAME_OVER, transition=False)
                    self.diagnostics.log_event(
                        f"LIVE_AI_DEMO GAME_OVER: Genome #{self.live_demo.current_candidate.genome_id if self.live_demo.current_candidate else '?'} "
                        f"score={self.live_demo.env.scoring.score} collision={result.info.get('collision')}"
                    )
                    break

            next_p = self.live_demo.env.get_next_pipe()
            cand = self.live_demo.current_candidate
            self.diagnostics.log_telemetry(
                mode="LIVE_AI_DEMO",
                sim_rate_hz=self.demo_clock.sim_rate_hz,
                bird_y=self.live_demo.env.bird.y,
                bird_vy=self.live_demo.env.bird.vy,
                next_pipe_x=next_p.x if next_p else None,
                inputs=self.live_demo.last_inputs,
                output=self.live_demo.last_output,
                decision=self.live_demo.last_decision,
                genome_id=cand.genome_id if cand else None,
                generation=cand.generation if cand else None,
            )
            return

        if state == GameState.PAUSED:
            if self._active_mode == "live_ai_demo":
                self.live_demo_overlay.update(mouse_pos, real_dt, is_paused=True, is_game_over=False)
            self.pause_menu.update(mouse_pos, real_dt)
            return

        if state == GameState.GAME_OVER:
            self.renderer.update_effects(real_dt)
            if self._active_mode == "live_ai_demo":
                self.live_demo_overlay.update(mouse_pos, real_dt, is_paused=False, is_game_over=True)
            else:
                self.game_over_screen.update(mouse_pos, real_dt)
            return

        if state == GameState.PLAYING:
            self.renderer.update_effects(real_dt)
            steps = self.clock.consume_steps(real_dt, active=True)
            for _ in range(steps):
                obs = self.env.get_observation()
                action = self.controller.get_action(obs)
                result = self.env.step(action)

                if result.info.get("jumped"):
                    self.audio.play_sfx("jump")
                    self.renderer.spawn_jump_particles(self.env.bird.x, self.env.bird.y)

                if result.info.get("scored"):
                    self.audio.play_sfx("score")
                    self.renderer.spawn_score_particles(self.env.bird.x, self.env.bird.y - 16)

                if result.done:
                    self.audio.play_sfx("collision")
                    self.audio.play_sfx("game_over")
                    self.renderer.spawn_impact_particles(self.env.bird.x, self.env.bird.y)
                    self._is_new_best = self.scores.record_run(
                        score=self.env.scoring.final_score,
                        survival_time=self.env.scoring.survival_time,
                        pipes_passed=self.env.scoring.pipes_passed,
                    )
                    self.env.scoring.best_score = max(
                        self.env.scoring.best_score,
                        self.scores.best_score,
                    )
                    self.game_over_screen.reset_animation()
                    self.state_manager.set_state(GameState.GAME_OVER, transition=False)
                    break

    def _render(self) -> None:
        canvas = self.logical_surface
        state = self.state_manager.state

        if state == GameState.TRAINING:
            self.training_dashboard.draw(canvas, self.typo, self.renderer)
        elif state == GameState.NEURAL_EVOLUTION_STUDIO:
            mouse_pos = self.viewport.window_to_logical(pygame.mouse.get_pos())
            self.neural_evolution_studio.draw(canvas, self.typo, mouse_pos)
        elif state == GameState.NEURAL_NETWORK_LAB:
            mouse_pos = self.viewport.window_to_logical(pygame.mouse.get_pos())
            self.neural_network_lab.draw(canvas, self.typo, self.renderer, mouse_pos)
        elif state == GameState.DEEP_NN_LAB:
            mouse_pos = self.viewport.window_to_logical(pygame.mouse.get_pos())
            self.deep_nn_lab.draw(canvas, self.typo, mouse_pos)
        elif state in (GameState.MAIN_MENU, GameState.SETTINGS):
            self.renderer.render_world(
                canvas,
                self.env,
                scroll_offset=self._menu_scroll,
                show_bird=(state == GameState.MAIN_MENU),
            )
            if state == GameState.MAIN_MENU:
                self.main_menu.draw(
                    canvas,
                    self.typo,
                    self.scores.record,
                    str(self.settings.get("gameplay", "difficulty", "normal")),
                )
            else:
                self.settings_menu.draw(canvas, self.typo)
        else:
            active_env = (
                self.live_demo.env
                if self._active_mode == "live_ai_demo"
                else self.env
            )
            self.renderer.render_world(canvas, active_env, show_bird=True)

            if state == GameState.LIVE_AI_DEMO:
                telemetry = self.live_demo.get_telemetry(paused=False)
                self.hud.draw_score_hud(canvas, self.typo, telemetry.score, telemetry.score)
                self.live_demo_overlay.draw_hud(canvas, self.typo, telemetry)
            elif state == GameState.READY:
                self.hud.draw_score_hud(canvas, self.typo, 0, self.scores.best_score)
                self.hud.draw_ready_prompt(
                    canvas,
                    self.typo,
                    str(self.settings.get("gameplay", "difficulty", "normal")),
                )
            elif state == GameState.PLAYING:
                self.hud.draw_score_hud(
                    canvas,
                    self.typo,
                    self.env.scoring.score,
                    max(self.scores.best_score, self.env.scoring.best_score),
                )
            elif state == GameState.PAUSED:
                if self._active_mode == "live_ai_demo":
                    telemetry = self.live_demo.get_telemetry(paused=True)
                    self.hud.draw_score_hud(canvas, self.typo, telemetry.score, telemetry.score)
                    self.live_demo_overlay.draw_hud(canvas, self.typo, telemetry)
                    self.pause_menu.draw(
                        canvas,
                        self.typo,
                        telemetry.score,
                        telemetry.survival_time,
                    )
                else:
                    self.hud.draw_score_hud(
                        canvas,
                        self.typo,
                        self.env.scoring.score,
                        max(self.scores.best_score, self.env.scoring.best_score),
                    )
                    self.pause_menu.draw(
                        canvas,
                        self.typo,
                        self.env.scoring.score,
                        self.env.scoring.survival_time,
                    )
            elif state == GameState.GAME_OVER:
                if self._active_mode == "live_ai_demo":
                    telemetry = self.live_demo.get_telemetry(paused=False)
                    self.live_demo_overlay.draw_game_over_modal(canvas, self.typo, telemetry)
                else:
                    self.game_over_screen.draw(
                        canvas,
                        self.typo,
                        final_score=self.env.scoring.final_score,
                        best_score=max(self.scores.best_score, self.env.scoring.best_score),
                        pipes_passed=self.env.scoring.pipes_passed,
                        survival_time=self.env.scoring.survival_time,
                        collision_source=self.env.last_collision.source.value,
                        is_new_best=self._is_new_best,
                    )

        if bool(self.settings.get("display", "show_performance_hud", False)):
            self.hud.draw_performance_monitor(
                canvas,
                self.typo,
                fps=self.clock.fps,
                sim_rate_hz=self.clock.sim_rate_hz,
                frame_time_ms=self.clock.frame_time_ms,
                state_name=state.value,
                game_speed=self.clock.game_speed,
            )

        self.state_manager.draw_transition(canvas)

        # Present letterboxed/pillarboxed onto window surface without distortion
        self.screen.fill(THEME.BG_DEEP_NAVY)
        if (
            self.viewport.dest_width == self.logical_width
            and self.viewport.dest_height == self.logical_height
        ):
            self.screen.blit(canvas, (self.viewport.offset_x, self.viewport.offset_y))
        else:
            scaled = pygame.transform.smoothscale(
                canvas,
                (self.viewport.dest_width, self.viewport.dest_height),
            )
            self.screen.blit(scaled, (self.viewport.offset_x, self.viewport.offset_y))

        pygame.display.flip()

    def shutdown(self) -> None:
        """Stop training worker cleanly, persist settings, and release Pygame resources."""
        self.training_manager.shutdown()
        self.dnn_evo_manager.shutdown()
        self.dnn_manager.shutdown()
        self.settings.save()
        self.audio.shutdown()
        pygame.quit()
