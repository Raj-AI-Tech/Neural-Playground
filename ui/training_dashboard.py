"""Interactive NEAT AI Training Lab dashboard with live population, failures, evolution, and diagnostics."""

from __future__ import annotations

import copy
import time
from typing import TYPE_CHECKING, Callable

import pygame

from ai.network_adapter import NetworkAdapter
from ai.training_manager import TrainingManager
from ai.training_statistics import GenomeTelemetry, TrainingSnapshot, TrainingState
from controllers.base_controller import Action
from game.environment import FlappyEnvironment
from ui.buttons import UIButton, UISegmentedControl, draw_glass_panel
from ui.theme import THEME
from ui.typography import Typography

if TYPE_CHECKING:
    from game.game_renderer import GameRenderer


class TrainingDashboardScreen:
    """Comprehensive NEAT training dashboard displaying live learning, failures, and evolution."""

    def __init__(
        self,
        training_manager: TrainingManager,
        on_back_to_menu: Callable[[], None],
        on_open_network_lab: Callable[[], None] | None = None,
    ) -> None:
        self.training_manager = training_manager
        self.on_back_to_menu = on_back_to_menu
        self.on_open_network_lab = on_open_network_lab
        self._ui_notice: str | None = None
        self._reset_confirm_until: float = 0.0

        # Active view modes & tabs
        self._viewer_mode: str = "current"  # "current" or "champion"
        self._chart_tab: str = "fitness"  # "fitness" or "pipes_species"
        self._right_tab: str = "overview"  # "overview", "evolution", "network"

        # Isolated champion comparison environment (never mutates saved champion or training)
        self._champ_env: FlappyEnvironment | None = None
        self._champ_net: NetworkAdapter | None = None
        self._champ_loaded_key: tuple[int, int] | None = None
        self._champ_last_out: float = 0.0
        self._champ_last_dec: str = "DO NOTHING"
        self._champ_accum: float = 0.0

        # Reusable offscreen buffer and preview cache
        self._preview_full = pygame.Surface((1280, 720))
        self._cached_preview_scaled = pygame.Surface((524, 286))
        self._cached_preview_seq: int = -1
        self._static_backdrop: pygame.Surface | None = None

        # Header buttons
        self.nn_lab_btn = UIButton(
            pygame.Rect(954, 14, 130, 36),
            "NN LAB (VIZ)",
            on_click=self._handle_open_nn_lab,
            variant="cyan",
            font_size=12,
        )
        self.back_btn = UIButton(
            pygame.Rect(1092, 14, 168, 36),
            "MAIN MENU (ESC)",
            on_click=self._handle_back,
            variant="secondary",
            font_size=13,
        )

        # Left Viewer Mode & Genome Selector buttons (y=64..96)
        self.view_curr_btn = UIButton(
            pygame.Rect(24, 64, 164, 30),
            "CURRENT GEN",
            on_click=lambda: self._set_viewer_mode("current"),
            variant="primary",
            font_size=12,
        )
        self.view_champ_btn = UIButton(
            pygame.Rect(194, 64, 154, 30),
            "BEST CHAMPION",
            on_click=lambda: self._set_viewer_mode("champion"),
            variant="secondary",
            font_size=12,
        )
        self.prev_genome_btn = UIButton(
            pygame.Rect(356, 64, 62, 30),
            "< PREV",
            on_click=lambda: self._cycle_genome(-1),
            variant="secondary",
            font_size=11,
        )
        self.auto_genome_btn = UIButton(
            pygame.Rect(422, 64, 70, 30),
            "AUTO",
            on_click=lambda: self._select_genome(None),
            variant="cyan",
            font_size=11,
        )
        self.next_genome_btn = UIButton(
            pygame.Rect(496, 64, 62, 30),
            "NEXT >",
            on_click=lambda: self._cycle_genome(1),
            variant="secondary",
            font_size=11,
        )

        # Chart Tabs (y=406..432)
        self.chart_fit_btn = UIButton(
            pygame.Rect(366, 404, 88, 24),
            "FITNESS",
            on_click=lambda: self._set_chart_tab("fitness"),
            variant="cyan",
            font_size=11,
        )
        self.chart_pipes_btn = UIButton(
            pygame.Rect(460, 404, 92, 24),
            "PIPES/SP",
            on_click=lambda: self._set_chart_tab("pipes_species"),
            variant="secondary",
            font_size=11,
        )

        # Controls Bar (Left bottom: y=584..706)
        self.primary_btn = UIButton(
            pygame.Rect(28, 592, 92, 36),
            "START",
            on_click=self._toggle_start_pause_resume,
            variant="primary",
            font_size=13,
        )
        self.stop_btn = UIButton(
            pygame.Rect(126, 592, 70, 36),
            "STOP",
            on_click=self._handle_stop,
            variant="danger",
            font_size=12,
        )
        self.restart_btn = UIButton(
            pygame.Rect(202, 592, 86, 36),
            "RESTART",
            on_click=self._handle_restart,
            variant="secondary",
            font_size=12,
        )
        self.reset_btn = UIButton(
            pygame.Rect(294, 592, 90, 36),
            "RESET",
            on_click=self._handle_reset,
            variant="secondary",
            font_size=12,
        )
        self.save_ckpt_btn = UIButton(
            pygame.Rect(390, 592, 78, 36),
            "SAVE",
            on_click=self._handle_save_ckpt,
            variant="cyan",
            font_size=12,
        )
        self.load_ckpt_btn = UIButton(
            pygame.Rect(474, 592, 78, 36),
            "LOAD",
            on_click=self._handle_load_ckpt,
            variant="secondary",
            font_size=12,
        )
        self.speed_seg = UISegmentedControl(
            pygame.Rect(28, 634, 524, 58),
            "Evaluation Speed",
            [("1x", 1.0), ("2x", 2.0), ("5x", 5.0), ("10x", 10.0), ("MAX", 0.0)],
            float(self.training_manager.training_config.training_speed),
            on_change=self.training_manager.set_speed,
        )

        # Right Column Panel Tabs (y=64..96)
        self.tab_overview_btn = UIButton(
            pygame.Rect(580, 64, 218, 32),
            "1. GENOME & STATS",
            on_click=lambda: self._set_right_tab("overview"),
            variant="primary",
            font_size=13,
        )
        self.tab_evo_btn = UIButton(
            pygame.Rect(806, 64, 226, 32),
            "2. FAILURES & EVOLUTION",
            on_click=lambda: self._set_right_tab("evolution"),
            variant="secondary",
            font_size=13,
        )
        self.tab_net_btn = UIButton(
            pygame.Rect(1040, 64, 218, 32),
            "3. NETWORK & DIAG",
            on_click=lambda: self._set_right_tab("network"),
            variant="secondary",
            font_size=13,
        )

        self._roster_hitboxes: list[tuple[pygame.Rect, int]] = []

        self._widgets = [
            self.nn_lab_btn,
            self.back_btn,
            self.view_curr_btn,
            self.view_champ_btn,
            self.prev_genome_btn,
            self.auto_genome_btn,
            self.next_genome_btn,
            self.chart_fit_btn,
            self.chart_pipes_btn,
            self.primary_btn,
            self.stop_btn,
            self.restart_btn,
            self.reset_btn,
            self.save_ckpt_btn,
            self.load_ckpt_btn,
            self.speed_seg,
            self.tab_overview_btn,
            self.tab_evo_btn,
            self.tab_net_btn,
        ]

    def _set_viewer_mode(self, mode: str) -> None:
        self._viewer_mode = mode
        if mode == "champion":
            self._init_champion_preview()

    def _set_chart_tab(self, tab: str) -> None:
        self._chart_tab = tab

    def _set_right_tab(self, tab: str) -> None:
        self._right_tab = tab

    def _select_genome(self, genome_id: int | None) -> None:
        self._viewer_mode = "current"
        self.training_manager.select_genome(genome_id)

    def _cycle_genome(self, step: int) -> None:
        if self._viewer_mode == "champion":
            self._init_champion_preview(force_reset=True)
            return
        self.training_manager.cycle_selected_genome(step)

    def _init_champion_preview(self, force_reset: bool = False) -> None:
        champ_mgr = self.training_manager.engine.champion_manager
        if champ_mgr.best_genome is None or champ_mgr.best_record is None:
            self._champ_env = None
            self._champ_net = None
            self._champ_loaded_key = None
            return

        key = (champ_mgr.best_record.genome_id, champ_mgr.best_record.generation)
        if not force_reset and key == self._champ_loaded_key and self._champ_env is not None:
            return

        self._champ_loaded_key = key
        self._champ_net = NetworkAdapter(
            genome_id=key[0],
            genome=copy.deepcopy(champ_mgr.best_genome),
            neat_config=self.training_manager.engine.neat_config,
        )
        self._champ_env = FlappyEnvironment(
            config=self.training_manager.engine.sim_config,
            seed=self.training_manager.training_config.base_seed + key[1],
        )
        self._champ_last_out = 0.0
        self._champ_last_dec = "DO NOTHING"
        self._champ_accum = 0.0

    def _step_champion_preview(self, dt: float) -> None:
        self._init_champion_preview(force_reset=False)
        if self._champ_env is None or self._champ_net is None:
            return
        if not self._champ_env.is_alive():
            return

        fixed_dt = self._champ_env.config.fixed_dt
        self._champ_accum += min(0.05, dt) * 1.5
        steps = 0
        while self._champ_accum >= fixed_dt and steps < 4:
            self._champ_accum -= fixed_dt
            obs = self._champ_env.get_observation()
            out = self._champ_net.activate(obs)
            self._champ_last_out = float(out[0])
            action = (
                Action.JUMP
                if self._champ_last_out >= self.training_manager.training_config.jump_threshold
                else Action.IDLE
            )
            self._champ_last_dec = "JUMP" if action == Action.JUMP else "DO NOTHING"
            self._champ_env.step(int(action))
            steps += 1
            if not self._champ_env.is_alive():
                break

    def _toggle_start_pause_resume(self) -> None:
        snap = self.training_manager.get_snapshot()
        self._ui_notice = None
        if snap.training_state == TrainingState.RUNNING:
            self.training_manager.pause()
        elif snap.training_state == TrainingState.PAUSED:
            self.training_manager.resume()
        else:
            self.training_manager.start()

    def _handle_stop(self) -> None:
        self._ui_notice = None
        self.training_manager.stop()

    def _handle_restart(self) -> None:
        self._ui_notice = "Restarted training session with fresh population."
        self._reset_confirm_until = 0.0
        self.training_manager.restart()

    def _handle_reset(self) -> None:
        now = time.perf_counter()
        if now > self._reset_confirm_until:
            self._reset_confirm_until = now + 3.0
            self._ui_notice = "Click RESET again within 3s to confirm population wipe."
            return
        self._reset_confirm_until = 0.0
        self._ui_notice = "Population reset to Generation 0."
        self.training_manager.reset_population()

    def _handle_save_ckpt(self) -> None:
        try:
            path = self.training_manager.save_checkpoint()
            self._ui_notice = f"Saved checkpoint: {path.name}"
        except Exception as exc:
            self._ui_notice = f"Save failed: {exc}"

    def _handle_load_ckpt(self) -> None:
        try:
            info = self.training_manager.load_checkpoint()
            self._ui_notice = f"Loaded Gen {info.generation} ({info.path.name})"
        except Exception as exc:
            self._ui_notice = f"Load failed: {exc}"

    def _handle_open_nn_lab(self) -> None:
        if self.on_open_network_lab is not None:
            self.on_open_network_lab()

    def _handle_back(self) -> None:
        self.training_manager.stop()
        self.on_back_to_menu()

    def update(self, mouse_pos: tuple[int, int], dt: float) -> None:
        snap = self.training_manager.get_snapshot()
        if snap.training_state == TrainingState.RUNNING:
            self.primary_btn.label = "PAUSE"
            self.primary_btn.variant = "cyan"
        elif snap.training_state == TrainingState.PAUSED:
            self.primary_btn.label = "RESUME"
            self.primary_btn.variant = "primary"
        else:
            self.primary_btn.label = "START"
            self.primary_btn.variant = "primary"

        # Reset confirmation timeout button text
        if time.perf_counter() <= self._reset_confirm_until:
            self.reset_btn.label = "CONFIRM?"
            self.reset_btn.variant = "danger"
        else:
            self.reset_btn.label = "RESET"
            self.reset_btn.variant = "secondary"

        # Highlight active view/chart/panel tabs
        self.view_curr_btn.variant = "primary" if self._viewer_mode == "current" else "secondary"
        self.view_champ_btn.variant = "cyan" if self._viewer_mode == "champion" else "secondary"
        self.auto_genome_btn.variant = "cyan" if snap.selected_genome_id is None else "secondary"
        self.prev_genome_btn.label = "REPLAY" if self._viewer_mode == "champion" else "< PREV"

        self.chart_fit_btn.variant = "cyan" if self._chart_tab == "fitness" else "secondary"
        self.chart_pipes_btn.variant = "cyan" if self._chart_tab == "pipes_species" else "secondary"

        self.tab_overview_btn.variant = "primary" if self._right_tab == "overview" else "secondary"
        self.tab_evo_btn.variant = "primary" if self._right_tab == "evolution" else "secondary"
        self.tab_net_btn.variant = "primary" if self._right_tab == "network" else "secondary"

        if self._viewer_mode == "champion":
            self._step_champion_preview(dt)

        for w in self._widgets:
            w.update(mouse_pos, dt)  # type: ignore[attr-defined]

    def handle_event(self, event: pygame.event.Event, mouse_pos: tuple[int, int]) -> bool:
        if (
            self._right_tab == "overview"
            and event.type == pygame.MOUSEBUTTONDOWN
            and event.button == 1
        ):
            for rect, gid in self._roster_hitboxes:
                if rect.collidepoint(mouse_pos):
                    self._select_genome(gid)
                    return True

        for w in self._widgets:
            if w.handle_event(event, mouse_pos):  # type: ignore[attr-defined]
                return True
        return False

    def _ensure_static_backdrop(self) -> pygame.Surface:
        if self._static_backdrop is None:
            bg = pygame.Surface((1280, 720))
            bg.fill(THEME.BG_DEEP_NAVY)
            draw_glass_panel(bg, pygame.Rect(18, 10, 1244, 44), bg_color=THEME.PANEL_BG, alpha=240, radius=12)
            draw_glass_panel(bg, pygame.Rect(18, 100, 544, 294), alpha=240, radius=14)
            draw_glass_panel(bg, pygame.Rect(18, 400, 544, 174), alpha=238, radius=14)
            draw_glass_panel(bg, pygame.Rect(18, 580, 544, 126), alpha=238, radius=14)
            draw_glass_panel(bg, pygame.Rect(576, 102, 686, 604), alpha=238, radius=14)
            self._static_backdrop = bg
        return self._static_backdrop

    def draw(
        self,
        surface: pygame.Surface,
        typo: Typography,
        renderer: GameRenderer,
    ) -> None:
        snap = self.training_manager.get_snapshot()
        surface.blit(self._ensure_static_backdrop(), (0, 0))

        # Header
        typo.draw_text(
            surface,
            "NEAT AI TRAINING LAB",
            (34, 32),
            size=19,
            color=THEME.TEXT_PRIMARY,
            bold=True,
            align="midleft",
        )

        st_col = self._state_color(snap.training_state)
        badge = pygame.Rect(272, 20, 106, 24)
        pygame.draw.rect(surface, (18, 26, 46), badge, border_radius=12)
        pygame.draw.rect(surface, st_col, badge, 1, border_radius=12)
        typo.draw_text(
            surface,
            snap.training_state.value,
            badge.center,
            size=12,
            color=st_col,
            bold=True,
            mono=True,
            align="center",
        )

        status_text = self._ui_notice or snap.last_error or snap.status_message
        status_col = THEME.DANGER if snap.last_error else THEME.TEXT_SECONDARY
        typo.draw_text(
            surface,
            status_text[:62],
            (392, 32),
            size=12,
            color=status_col,
            mono=True,
            align="midleft",
        )

        # Left column
        self._draw_viewport_panel(surface, typo, renderer, snap)
        self._draw_charts_panel(surface, typo, snap)

        # Right column active tab
        self._roster_hitboxes = []
        if self._right_tab == "overview":
            self._draw_tab_overview(surface, typo, snap)
        elif self._right_tab == "evolution":
            self._draw_tab_evolution(surface, typo, snap)
        else:
            self._draw_tab_network_diag(surface, typo, snap)

        for w in self._widgets:
            w.draw(surface, typo)  # type: ignore[attr-defined]

    @staticmethod
    def _state_color(state: TrainingState) -> tuple[int, int, int]:
        if state == TrainingState.RUNNING:
            return THEME.SUCCESS
        if state == TrainingState.PAUSED:
            return THEME.WARNING
        if state == TrainingState.COMPLETED:
            return THEME.CYAN_BRIGHT
        if state == TrainingState.ERROR:
            return THEME.DANGER
        return THEME.TEXT_SECONDARY

    def _draw_viewport_panel(
        self,
        surface: pygame.Surface,
        typo: Typography,
        renderer: GameRenderer,
        snap: TrainingSnapshot,
    ) -> None:
        viewport_rect = pygame.Rect(28, 104, 524, 286)

        if self._viewer_mode == "champion":
            if self._champ_env is not None and self._champ_loaded_key is not None:
                renderer.render_world(self._preview_full, self._champ_env, show_bird=True)
                pygame.transform.smoothscale(
                    self._preview_full,
                    (viewport_rect.width, viewport_rect.height),
                    self._cached_preview_scaled,
                )
                surface.blit(self._cached_preview_scaled, viewport_rect.topleft)
                pygame.draw.rect(surface, THEME.CYAN_ACCENT, viewport_rect, 1)

                gid, cgen = self._champ_loaded_key
                st = "ALIVE" if self._champ_env.is_alive() else "CRASHED (Click REPLAY)"
                pill = pygame.Rect(36, 112, 508, 22)
                pygame.draw.rect(surface, THEME.BG_DEEP_NAVY, pill, border_radius=6)
                typo.draw_text(
                    surface,
                    f"BEST CHAMPION G#{gid} (Gen {cgen}) | {st} | PIPES: {self._champ_env.scoring.pipes_passed} | OUT: {self._champ_last_out:.2f} ({self._champ_last_dec})",
                    (44, 123),
                    size=11,
                    color=THEME.CYAN_BRIGHT,
                    bold=True,
                    mono=True,
                    align="midleft",
                )
            else:
                pygame.draw.rect(surface, THEME.BG_CHARCOAL, viewport_rect, border_radius=10)
                typo.draw_text(
                    surface,
                    "NO CHAMPION RECORDED YET",
                    (viewport_rect.centerx, viewport_rect.centery - 12),
                    size=16,
                    color=THEME.TEXT_PRIMARY,
                    bold=True,
                    align="center",
                )
                typo.draw_text(
                    surface,
                    "Complete at least 1 generation to crown and watch a champion.",
                    (viewport_rect.centerx, viewport_rect.centery + 14),
                    size=12,
                    color=THEME.TEXT_MUTED,
                    align="center",
                )
            return

        if snap.preview_state is not None:
            if snap.preview_seq != self._cached_preview_seq:
                renderer.render_from_state_dict(self._preview_full, snap.preview_state)
                pygame.transform.smoothscale(
                    self._preview_full,
                    (viewport_rect.width, viewport_rect.height),
                    self._cached_preview_scaled,
                )
                self._cached_preview_seq = snap.preview_seq

            surface.blit(self._cached_preview_scaled, viewport_rect.topleft)
            pygame.draw.rect(surface, THEME.PANEL_BORDER_BRIGHT, viewport_rect, 1)

            sel = snap.selected_genome
            gid = sel.genome_id if sel else (snap.preview_network.genome_id if snap.preview_network else "—")
            status = sel.status if sel else ("ALIVE" if snap.living_agents > 0 else "DONE")
            out_val = sel.last_output if sel else 0.0
            dec = sel.last_decision if sel else "—"
            pipes = sel.pipes_passed if sel else snap.preview_state.get("pipes_passed", 0)
            pin = "PINNED" if snap.selected_genome_id is not None else "AUTO"

            pill = pygame.Rect(36, 112, 508, 22)
            pygame.draw.rect(surface, THEME.BG_DEEP_NAVY, pill, border_radius=6)
            typo.draw_text(
                surface,
                f"[{pin}] G#{gid} ({status}) | PIPES: {pipes} | ALIVE: {snap.living_agents}/{snap.population_size} | OUT: {out_val:.2f} {dec}",
                (44, 123),
                size=11,
                color=THEME.CYAN_BRIGHT if status == "ALIVE" else THEME.WARNING,
                bold=True,
                mono=True,
                align="midleft",
            )
        else:
            pygame.draw.rect(surface, THEME.BG_CHARCOAL, viewport_rect, border_radius=10)
            pygame.draw.rect(surface, THEME.PANEL_BORDER, viewport_rect, 1, border_radius=10)
            typo.draw_text(
                surface,
                "POPULATION EVALUATION VIEWPORT",
                (viewport_rect.centerx, viewport_rect.centery - 12),
                size=16,
                color=THEME.TEXT_PRIMARY,
                bold=True,
                align="center",
            )
            typo.draw_text(
                surface,
                "Press START to evaluate 100 real NEAT genomes per generation",
                (viewport_rect.centerx, viewport_rect.centery + 14),
                size=12,
                color=THEME.TEXT_MUTED,
                align="center",
            )

    def _draw_charts_panel(
        self,
        surface: pygame.Surface,
        typo: Typography,
        snap: TrainingSnapshot,
    ) -> None:
        title = (
            "FITNESS OVER GENERATIONS"
            if self._chart_tab == "fitness"
            else "PIPES & SPECIES OVER GENERATIONS"
        )
        typo.draw_text(
            surface,
            title,
            (32, 412),
            size=12,
            color=THEME.CYAN_BRIGHT,
            bold=True,
            mono=True,
        )

        plot = pygame.Rect(32, 434, 516, 108)
        pygame.draw.rect(surface, THEME.BG_CHARCOAL, plot, border_radius=8)
        pygame.draw.rect(surface, THEME.PANEL_BORDER, plot, 1, border_radius=8)

        history = snap.history
        if history:
            for frac in (0.25, 0.5, 0.75):
                gy = int(plot.top + plot.height * frac)
                pygame.draw.line(surface, (30, 39, 66), (plot.left + 4, gy), (plot.right - 4, gy), 1)

            recent = history[-50:]
            if self._chart_tab == "fitness":
                s1 = [float(h.get("best_fitness", 0.0)) for h in recent]
                s2 = [float(h.get("avg_fitness", 0.0)) for h in recent]
                s3 = [float(h.get("worst_fitness", 0.0)) for h in recent]
                max_v = max(1.0, max(s1))
                min_v = min(0.0, min(s3))
                self._plot_series(surface, plot, s3, min_v, max_v, THEME.TEXT_MUTED, 1)
                self._plot_series(surface, plot, s2, min_v, max_v, THEME.VIOLET_HOVER, 2)
                self._plot_series(surface, plot, s1, min_v, max_v, THEME.CYAN_BRIGHT, 2)
                legend = f"Peak:{max_v:.1f}  Cyan:Best  Violet:Avg  Gray:Worst"
            else:
                s_pipes = [float(h.get("best_pipes_passed", 0)) for h in recent]
                s_spec = [float(h.get("species_count", 0)) for h in recent]
                max_p = max(1.0, max(s_pipes))
                max_s = max(1.0, max(s_spec))
                self._plot_series(surface, plot, s_pipes, 0.0, max_p, THEME.CYAN_BRIGHT, 2)
                self._plot_series(surface, plot, s_spec, 0.0, max_s, THEME.SUCCESS, 2)
                legend = f"Cyan:Best Pipes (max {int(max_p)})   Green:Species (max {int(max_s)})"

            typo.draw_text(
                surface,
                legend,
                (plot.left + 8, plot.top + 5),
                size=11,
                color=THEME.TEXT_SECONDARY,
                mono=True,
            )
        else:
            typo.draw_text(
                surface,
                "Awaiting Generation 0 completion for timeline data...",
                plot.center,
                size=12,
                color=THEME.TEXT_MUTED,
                align="center",
            )

        # Population Evaluation Progress Bar (y=548..568)
        prog_rect = pygame.Rect(32, 548, 516, 18)
        pygame.draw.rect(surface, THEME.BG_CHARCOAL, prog_rect, border_radius=6)
        pop = max(1, snap.population_size)
        ratio = (snap.evaluated_genomes / pop) if snap.population_size > 0 else 0.0
        fill_w = int(prog_rect.width * max(0.0, min(1.0, ratio)))
        if fill_w > 0:
            pygame.draw.rect(
                surface,
                THEME.VIOLET_PRIMARY,
                pygame.Rect(prog_rect.left, prog_rect.top, fill_w, prog_rect.height),
                border_radius=6,
            )
        pygame.draw.rect(surface, THEME.PANEL_BORDER, prog_rect, 1, border_radius=6)
        typo.draw_text(
            surface,
            f"Gen {snap.generation} Progress: {snap.evaluated_genomes}/{snap.population_size} evaluated ({int(ratio * 100)}%)",
            prog_rect.center,
            size=11,
            color=THEME.TEXT_PRIMARY,
            bold=True,
            mono=True,
            align="center",
        )

    @staticmethod
    def _plot_series(
        surface: pygame.Surface,
        plot: pygame.Rect,
        values: list[float],
        min_v: float,
        max_v: float,
        color: tuple[int, int, int],
        width: int,
    ) -> None:
        span = max(1e-3, max_v - min_v)
        if len(values) == 1:
            y = int(plot.bottom - 8 - ((values[0] - min_v) / span) * (plot.height - 26))
            pts = [(plot.left + 10, y), (plot.right - 10, y)]
        else:
            pts = []
            for idx, v in enumerate(values):
                px = int(plot.left + 10 + (idx / (len(values) - 1)) * (plot.width - 20))
                py = int(plot.bottom - 8 - ((v - min_v) / span) * (plot.height - 26))
                pts.append((px, py))
        pygame.draw.lines(surface, color, False, pts, width)

    def _draw_tab_overview(
        self,
        surface: pygame.Surface,
        typo: Typography,
        snap: TrainingSnapshot,
    ) -> None:
        # Section A: Generation & Champion Summary
        typo.draw_text(
            surface,
            "POPULATION & GENERATION METRICS",
            (596, 118),
            size=13,
            color=THEME.CYAN_BRIGHT,
            bold=True,
            mono=True,
        )
        has_gen = snap.generations_completed > 0
        summary_items = [
            ("GENERATION", str(snap.generation)),
            ("LIVING / POP", f"{snap.living_agents}/{snap.population_size}" if snap.population_size else "—"),
            ("EVALS / SEC", f"{snap.evaluations_per_sec:.1f}" if snap.evaluations_per_sec > 0 else "—"),
            ("DURATION", f"{snap.training_duration:.1f}s"),
            ("BEST FITNESS", f"{snap.best_fitness:.2f}" if has_gen else "—"),
            ("AVG FITNESS", f"{snap.avg_fitness:.2f}" if has_gen else "—"),
            ("BEST PIPES", str(snap.best_pipes_passed) if has_gen else "—"),
            ("SPECIES", str(snap.species_count) if has_gen else "—"),
            (
                "CHAMPION",
                f"#{snap.champion_id} (G{snap.champion_generation})"
                if snap.champion_id is not None
                else "—",
            ),
            ("CHAMP FIT", f"{snap.champion_fitness:.2f}" if snap.champion_id is not None else "—"),
            ("CHAMP PIPES", str(snap.champion_pipes) if snap.champion_id is not None else "—"),
            ("GENS DONE", str(snap.generations_completed)),
        ]
        self._draw_kv_grid(surface, typo, summary_items, x0=596, y0=142, cols=4, col_w=164, row_h=44)

        pygame.draw.line(surface, THEME.PANEL_BORDER, (596, 278), (1242, 278), 1)

        # Section B: Individual Genome Inspector
        typo.draw_text(
            surface,
            "INDIVIDUAL GENOME INSPECTOR",
            (596, 290),
            size=13,
            color=THEME.VIOLET_GLOW,
            bold=True,
            mono=True,
        )
        sel = snap.selected_genome
        if sel is not None:
            g_items = [
                ("GENOME ID", f"#{sel.genome_id}"),
                ("STATUS", sel.status),
                ("FITNESS", f"{sel.fitness:.2f}"),
                ("VS AVG", f"{sel.vs_avg_delta:+.2f}"),
                ("SURVIVAL", f"{sel.survival_time:.2f}s"),
                ("PIPES", str(sel.pipes_passed)),
                ("BIRD Y / VY", f"{sel.bird_y:.0f} / {sel.bird_vy:+.0f}"),
                ("NN OUT / ACT", f"{sel.last_output:.2f} {sel.last_decision}"),
            ]
            self._draw_kv_grid(surface, typo, g_items, x0=596, y0=314, cols=4, col_w=164, row_h=44)
            if sel.status == "FAILED":
                typo.draw_text(
                    surface,
                    f"Failure Cause: {sel.failure_reason} (Completed attempt preserved — select another or wait for next gen)",
                    (596, 404),
                    size=12,
                    color=THEME.WARNING,
                    mono=True,
                )
        else:
            typo.draw_text(
                surface,
                "Start training to inspect live individual genome states.",
                (596, 326),
                size=13,
                color=THEME.TEXT_MUTED,
            )

        pygame.draw.line(surface, THEME.PANEL_BORDER, (596, 428), (1242, 428), 1)

        # Clickable Active / Completed Genome Roster
        typo.draw_text(
            surface,
            "CURRENT GENERATION GENOMES (CLICK TO WATCH & INSPECT)",
            (596, 440),
            size=12,
            color=THEME.CYAN_BRIGHT,
            bold=True,
            mono=True,
        )
        if not snap.genome_roster:
            typo.draw_text(
                surface,
                "No active genome roster yet.",
                (596, 472),
                size=13,
                color=THEME.TEXT_MUTED,
            )
            return

        for idx, g in enumerate(snap.genome_roster[:12]):
            col = idx % 2
            row = idx // 2
            rx = 596 + col * 326
            ry = 466 + row * 38
            pill = pygame.Rect(rx, ry, 314, 32)
            self._roster_hitboxes.append((pill, g.genome_id))

            is_sel = snap.selected_genome_id == g.genome_id
            bg = (32, 46, 84) if is_sel else THEME.BG_CHARCOAL
            border = THEME.CYAN_BRIGHT if is_sel else THEME.PANEL_BORDER
            pygame.draw.rect(surface, bg, pill, border_radius=7)
            pygame.draw.rect(surface, border, pill, 1, border_radius=7)

            st_col = THEME.SUCCESS if g.alive else THEME.DANGER
            typo.draw_text(
                surface,
                f"G#{g.genome_id:<4d} [{g.status:<6s}] Fit:{g.fitness:6.2f} P:{g.pipes_passed}",
                (rx + 10, ry + 16),
                size=12,
                color=THEME.TEXT_PRIMARY if is_sel else st_col if g.alive else THEME.TEXT_SECONDARY,
                mono=True,
                align="midleft",
            )

    def _draw_tab_evolution(
        self,
        surface: pygame.Surface,
        typo: Typography,
        snap: TrainingSnapshot,
    ) -> None:
        # Recent Failures & Mistakes Feed
        typo.draw_text(
            surface,
            "RECENT GENOME FAILURES & SELECTION IMPACT",
            (596, 118),
            size=13,
            color=THEME.DANGER,
            bold=True,
            mono=True,
        )
        if snap.recent_failures:
            for idx, fail in enumerate(snap.recent_failures[:6]):
                ry = 144 + idx * 30
                row_rect = pygame.Rect(596, ry, 646, 25)
                pygame.draw.rect(surface, THEME.BG_CHARCOAL, row_rect, border_radius=6)
                pygame.draw.rect(surface, THEME.PANEL_BORDER, row_rect, 1, border_radius=6)
                col = THEME.CYAN_BRIGHT if fail.above_avg else THEME.TEXT_SECONDARY
                typo.draw_text(
                    surface,
                    fail.summary_text[:82],
                    (606, ry + 13),
                    size=12,
                    color=col,
                    mono=True,
                    align="midleft",
                )
        else:
            typo.draw_text(
                surface,
                "No failures recorded yet. Failures appear here as birds collide during training.",
                (596, 152),
                size=13,
                color=THEME.TEXT_MUTED,
            )

        note_rect = pygame.Rect(596, 330, 646, 48)
        pygame.draw.rect(surface, (20, 28, 52), note_rect, border_radius=8)
        pygame.draw.rect(surface, THEME.PANEL_BORDER_BRIGHT, note_rect, 1, border_radius=8)
        typo.draw_text(
            surface,
            "How NEAT handles mistakes: Genomes do not remember crashes like humans.",
            (608, 344),
            size=12,
            color=THEME.TEXT_PRIMARY,
            bold=True,
        )
        typo.draw_text(
            surface,
            "Low fitness reduces reproduction probability; higher-fitness peers pass genes forward.",
            (608, 362),
            size=12,
            color=THEME.TEXT_SECONDARY,
        )

        pygame.draw.line(surface, THEME.PANEL_BORDER, (596, 392), (1242, 392), 1)

        # Species & Mutation Mechanics
        typo.draw_text(
            surface,
            f"SPECIES ({snap.species_count}) & ACTUAL MUTATION ACTIVITY",
            (596, 404),
            size=13,
            color=THEME.CYAN_BRIGHT,
            bold=True,
            mono=True,
        )

        mut = snap.mutation_summary
        if mut is not None:
            m_items = [
                ("OFFSPRING", str(mut.offspring_count)),
                ("+NODES", str(mut.nodes_added_total)),
                ("+CONNS", str(mut.connections_added_total)),
                ("AVG |ΔW|", f"{mut.mean_abs_weight_delta:.3f}"),
            ]
            self._draw_kv_grid(surface, typo, m_items, x0=596, y0=430, cols=4, col_w=164, row_h=40)
            typo.draw_text(
                surface,
                mut.sample_diff_text[:84],
                (596, 478),
                size=12,
                color=THEME.VIOLET_GLOW,
                mono=True,
            )
            typo.draw_text(
                surface,
                "Note: Random mutations can also degrade fitness; NEAT retains species diversity.",
                (596, 498),
                size=12,
                color=THEME.TEXT_MUTED,
            )
        else:
            typo.draw_text(
                surface,
                "Mutation & parent-offspring diffs populate after Generation 0 reproduces.",
                (596, 434),
                size=13,
                color=THEME.TEXT_MUTED,
            )

        # Species list
        if snap.species_details:
            sorted_sp = sorted(snap.species_details, key=lambda s: (-s.fitness, -s.size))[:6]
            for idx, sp in enumerate(sorted_sp):
                col = idx % 2
                row = idx // 2
                rx = 596 + col * 326
                ry = 528 + row * 34
                pill = pygame.Rect(rx, ry, 314, 28)
                pygame.draw.rect(surface, THEME.BG_CHARCOAL, pill, border_radius=7)
                pygame.draw.rect(surface, THEME.PANEL_BORDER, pill, 1, border_radius=7)
                typo.draw_text(
                    surface,
                    f"S#{sp.species_id:<3d} Members:{sp.size:<3d} Fit:{sp.fitness:7.2f}",
                    (rx + 10, ry + 14),
                    size=12,
                    color=THEME.TEXT_SECONDARY,
                    mono=True,
                    align="midleft",
                )

    def _draw_tab_network_diag(
        self,
        surface: pygame.Surface,
        typo: Typography,
        snap: TrainingSnapshot,
    ) -> None:
        # Neural Network Inspection
        typo.draw_text(
            surface,
            "NEURAL NETWORK INSPECTION (PHASE 3 READY)",
            (596, 118),
            size=13,
            color=THEME.CYAN_BRIGHT,
            bold=True,
            mono=True,
        )
        net = snap.preview_network
        sel = snap.selected_genome
        if net is not None:
            is_live = sel.is_live_activation if sel is not None else (snap.living_agents > 0)
            act_label = (
                "LIVE FORWARD PASS"
                if is_live
                else "COMPLETED GENOME — LAST RECORDED VALUES (NOT LIVE)"
            )
            typo.draw_text(
                surface,
                f"Genome #{net.genome_id}   |   {act_label}",
                (596, 142),
                size=12,
                color=THEME.SUCCESS if is_live else THEME.WARNING,
                bold=True,
                mono=True,
            )
            typo.draw_text(
                surface,
                f"Topology: {len(net.input_nodes)} inputs -> {len(net.hidden_nodes)} hidden -> {len(net.output_nodes)} output ({len(net.enabled_connections)} enabled conns)",
                (596, 164),
                size=12,
                color=THEME.TEXT_SECONDARY,
                mono=True,
            )

            input_names = ("bird_y_norm", "bird_vy_norm", "pipe_dx_norm", "top_dy_norm", "bot_dy_norm")
            for idx, name in enumerate(input_names):
                val = net.inputs[idx] if idx < len(net.inputs) else 0.0
                typo.draw_text(
                    surface,
                    f"In[{idx}] {name:<13s}: {val:+.4f}",
                    (596, 192 + idx * 22),
                    size=12,
                    color=THEME.TEXT_PRIMARY,
                    mono=True,
                )

            out_v = net.outputs[0] if net.outputs else 0.0
            dec = "JUMP" if out_v >= self.training_manager.training_config.jump_threshold else "DO NOTHING"
            typo.draw_text(
                surface,
                f"Output[0]: {out_v:.4f}  ->  {dec}",
                (920, 192),
                size=13,
                color=THEME.CYAN_BRIGHT if dec == "JUMP" else THEME.TEXT_SECONDARY,
                bold=True,
                mono=True,
            )
            if net.hidden_nodes:
                h_vals = ", ".join(
                    f"H{nid}:{net.node_values.get(nid, 0.0):.2f}"
                    for nid in net.hidden_nodes[:4]
                )
                typo.draw_text(
                    surface,
                    f"Hidden: {h_vals}",
                    (920, 218),
                    size=12,
                    color=THEME.VIOLET_GLOW,
                    mono=True,
                )
            else:
                typo.draw_text(
                    surface,
                    "Hidden: 0 (Direct input->output connections)",
                    (920, 218),
                    size=12,
                    color=THEME.TEXT_MUTED,
                    mono=True,
                )

            # Sample weights
            for w_idx, conn in enumerate(net.enabled_connections[:4]):
                typo.draw_text(
                    surface,
                    f"Conn {conn.in_node}->{conn.out_node}: w={conn.weight:+.3f}",
                    (920, 244 + w_idx * 20),
                    size=12,
                    color=THEME.TEXT_SECONDARY,
                    mono=True,
                )
        else:
            typo.draw_text(
                surface,
                "No network inspected yet. Start training to inspect real activations.",
                (596, 148),
                size=13,
                color=THEME.TEXT_MUTED,
            )

        pygame.draw.line(surface, THEME.PANEL_BORDER, (596, 344), (1242, 344), 1)

        # System Diagnostics
        typo.draw_text(
            surface,
            "TRAINING ENGINE DIAGNOSTICS",
            (596, 358),
            size=13,
            color=THEME.CYAN_BRIGHT,
            bold=True,
            mono=True,
        )
        age_ms = max(0.0, (time.perf_counter() - snap.last_update_wall) * 1000.0)
        diag_items = [
            ("WORKER ALIVE", "YES" if snap.worker_alive else "NO"),
            ("EVALUATING", "YES" if snap.living_agents > 0 else "IDLE"),
            ("SNAPSHOT AGE", f"{age_ms:.0f} ms"),
            ("GENS EVOLVED", str(snap.generations_completed)),
            ("CPU LOAD", f"{snap.cpu_percent:.0f}%"),
            ("SPEED SETTING", "MAX" if snap.training_speed == 0.0 else f"{snap.training_speed:.0f}x"),
            ("FITNESS DELTA", f"{snap.best_fitness - snap.worst_fitness:.2f}" if snap.generations_completed else "—"),
            ("ERROR STATE", "NONE" if not snap.last_error else "ERROR"),
        ]
        self._draw_kv_grid(surface, typo, diag_items, x0=596, y0=386, cols=4, col_w=164, row_h=48)
        if snap.last_error:
            typo.draw_text(
                surface,
                f"Latest Error: {snap.last_error[:80]}",
                (596, 492),
                size=12,
                color=THEME.DANGER,
                mono=True,
            )

    @staticmethod
    def _draw_kv_grid(
        surface: pygame.Surface,
        typo: Typography,
        items: list[tuple[str, str]],
        x0: int,
        y0: int,
        cols: int,
        col_w: int,
        row_h: int,
    ) -> None:
        for idx, (label, value) in enumerate(items):
            col = idx % cols
            row = idx // cols
            px = x0 + col * col_w
            py = y0 + row * row_h
            typo.draw_text(surface, label, (px, py), size=10, color=THEME.TEXT_MUTED, bold=True)
            typo.draw_text(
                surface,
                value,
                (px, py + 14),
                size=16,
                color=THEME.TEXT_PRIMARY,
                bold=True,
                mono=True,
            )
