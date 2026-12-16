"""High-level manager coordinating network data sources, layouts, camera, and selection."""

from __future__ import annotations

import copy
from typing import Callable

import pygame

from ai.live_demo import LiveAIDemoSession
from ai.training_manager import TrainingManager
from ai.training_statistics import TrainingState
from storage.genome_manager import GenomeManager
from visualization.camera import Camera2D
from visualization.network_data_adapter import NetworkDataAdapter
from visualization.network_layout import NetworkLayout, NetworkLayoutEngine
from visualization.network_snapshot import VisualizationSnapshot
from visualization.network_renderer import NetworkCanvasRenderer
from visualization.selection_manager import SelectionManager
from visualization.visualization_settings import VisualizationSettings


class VisualizationManager:
    """Coordinates live/inactive genome selection, layout caching, camera, and rendering."""

    SOURCES: tuple[tuple[str, str], ...] = (
        ("live_demo", "LIVE DEMO"),
        ("live_training", "TRAINING"),
        ("champion", "CHAMPION"),
        ("saved", "SAVED FILES"),
    )

    def __init__(
        self,
        training_manager: TrainingManager,
        live_demo: LiveAIDemoSession,
        on_evaluate_in_demo: Callable[[], None] | None = None,
    ) -> None:
        self.training_manager = training_manager
        self.live_demo = live_demo
        self.on_evaluate_in_demo = on_evaluate_in_demo

        self.settings = VisualizationSettings()
        self.layout_engine = NetworkLayoutEngine()
        self.camera = Camera2D()
        self.selection = SelectionManager()
        self.canvas_renderer = NetworkCanvasRenderer()

        self.source_mode: str = "live_demo"
        self._saved_index: int = 0
        self._saved_files_cache: list[dict] = []
        self._last_fit_genome_key: tuple | None = None
        self._cached_snapshot: VisualizationSnapshot | None = None
        self._cached_layout: NetworkLayout | None = None
        self._frozen_snapshot: VisualizationSnapshot | None = None

    def set_source_mode(self, mode: str, viewport_rect: pygame.Rect | None = None) -> None:
        if mode not in {m for m, _ in self.SOURCES}:
            return
        self.source_mode = mode
        self._frozen_snapshot = None
        self._last_fit_genome_key = None
        if mode == "saved":
            self._refresh_saved_list()
        if viewport_rect is not None:
            self.refresh_snapshot(viewport_rect)

    def cycle_saved_genome(self, step: int = 1, viewport_rect: pygame.Rect | None = None) -> None:
        if self.source_mode == "live_demo":
            self.live_demo.switch_genome(step)
        elif self.source_mode == "live_training":
            self.training_manager.cycle_selected_genome(step)
        elif self.source_mode == "saved":
            self._refresh_saved_list()
            if self._saved_files_cache:
                self._saved_index = (self._saved_index + step) % len(self._saved_files_cache)
        self._last_fit_genome_key = None
        if viewport_rect is not None:
            self.refresh_snapshot(viewport_rect)

    def _refresh_saved_list(self) -> None:
        gm = GenomeManager(self.training_manager.training_config.champion_dir)
        self._saved_files_cache = gm.list_champions()

    def fit_network(self, viewport_rect: pygame.Rect, immediate: bool = False) -> None:
        if self._cached_layout is not None:
            self.camera.fit_to_bounds(self._cached_layout.bounds, viewport_rect, immediate=immediate)

    def reset_camera(self, viewport_rect: pygame.Rect) -> None:
        self.fit_network(viewport_rect, immediate=True)

    def center_selected_neuron(self) -> None:
        nid = self.selection.state.selected_node_id
        if nid is not None and self._cached_layout is not None:
            pos = self._cached_layout.positions.get(nid)
            if pos is not None:
                self.camera.center_on(pos)

    def toggle_pause_viz(self) -> bool:
        self.settings.paused = not self.settings.paused
        if self.settings.paused and self._cached_snapshot is not None:
            self._frozen_snapshot = self._cached_snapshot
        else:
            self._frozen_snapshot = None
        return self.settings.paused

    def refresh_snapshot(self, viewport_rect: pygame.Rect) -> VisualizationSnapshot | None:
        """Fetch latest VisualizationSnapshot from the selected source without mutating genomes."""
        if self.settings.paused and self._frozen_snapshot is not None:
            return self._frozen_snapshot

        snap = self._build_snapshot_for_source()
        self._cached_snapshot = snap
        self.selection.validate_against_snapshot(snap)

        if snap is not None:
            self._cached_layout = self.layout_engine.get_layout(snap)
            fit_key = (self.source_mode, snap.genome_id, self._cached_layout.topology_signature)
            if fit_key != self._last_fit_genome_key:
                self._last_fit_genome_key = fit_key
                self.camera.fit_to_bounds(self._cached_layout.bounds, viewport_rect, immediate=True)
        else:
            self._cached_layout = None
        return snap

    def _build_snapshot_for_source(self) -> VisualizationSnapshot | None:
        thresh = self.training_manager.training_config.jump_threshold

        if self.source_mode == "live_training":
            tsnap = self.training_manager.get_snapshot()
            if tsnap.preview_network is not None:
                is_live = (
                    tsnap.training_state == TrainingState.RUNNING
                    and tsnap.living_agents > 0
                )
                return NetworkDataAdapter.from_network_snapshot(
                    tsnap.preview_network,
                    generation=tsnap.generation,
                    source_label="LIVE TRAINING" if is_live else "TRAINING SNAPSHOT (INACTIVE)",
                    is_live=is_live,
                    step=None,
                    jump_threshold=thresh,
                )
            # Fall back to inactive inspection of first genome in population if training hasn't started
            pop_mgr = self.training_manager.engine.pop_manager
            if pop_mgr is not None and pop_mgr.population.population:
                gid, genome = next(iter(pop_mgr.population.population.items()))
                return NetworkDataAdapter.from_genome(
                    genome_id=gid,
                    genome=copy.deepcopy(genome),
                    neat_config=pop_mgr.neat_config,
                    generation=int(pop_mgr.population.generation),
                    source_label="TRAINING POPULATION (INACTIVE)",
                    adapter=None,
                    is_live=False,
                    jump_threshold=thresh,
                )
            return None

        if self.source_mode == "live_demo":
            if self.live_demo.network is None:
                self.live_demo.start_session()
            cand = self.live_demo.current_candidate
            if cand is None or self.live_demo.network is None:
                return None
            return NetworkDataAdapter.from_genome(
                genome_id=cand.genome_id,
                genome=cand.genome,
                neat_config=self.live_demo.neat_config,
                generation=cand.generation,
                source_label=f"LIVE DEMO ({cand.source_label})",
                adapter=self.live_demo.network,
                is_live=self.live_demo.env.is_alive(),
                step=self.live_demo.env.steps,
                jump_threshold=thresh,
            )

        if self.source_mode == "champion":
            champ_mgr = self.training_manager.engine.champion_manager
            if champ_mgr.best_genome is not None and champ_mgr.best_record is not None:
                return NetworkDataAdapter.from_genome(
                    genome_id=champ_mgr.best_record.genome_id,
                    genome=copy.deepcopy(champ_mgr.best_genome),
                    neat_config=self.training_manager.engine.neat_config,
                    generation=champ_mgr.best_record.generation,
                    source_label="CHAMPION (INACTIVE)",
                    adapter=None,
                    is_live=False,
                    jump_threshold=thresh,
                )
            # Fallback to saved champion on disk
            self._refresh_saved_list()
            if self._saved_files_cache:
                return self._load_saved_entry(self._saved_files_cache[0], "SAVED CHAMPION (INACTIVE)")
            return None

        if self.source_mode == "saved":
            self._refresh_saved_list()
            if not self._saved_files_cache:
                return None
            entry = self._saved_files_cache[self._saved_index % len(self._saved_files_cache)]
            return self._load_saved_entry(entry, f"SAVED ({entry.get('file', '')})")

        return None

    def _load_saved_entry(self, entry: dict, label: str) -> VisualizationSnapshot | None:
        gm = GenomeManager(self.training_manager.training_config.champion_dir)
        fname = entry.get("file")
        if not fname:
            return None
        try:
            genome, meta = gm.load_genome(gm.champion_dir / str(fname))
            return NetworkDataAdapter.from_genome(
                genome_id=int(meta.get("genome_id", genome.key)),
                genome=genome,
                neat_config=self.training_manager.engine.neat_config,
                generation=int(meta.get("generation", 0)),
                source_label=label,
                adapter=None,
                is_live=False,
                jump_threshold=self.training_manager.training_config.jump_threshold,
            )
        except Exception:
            return None

    def update(
        self,
        dt: float,
        viewport_rect: pygame.Rect,
        mouse_pos: tuple[int, int],
    ) -> VisualizationSnapshot | None:
        snap = self.refresh_snapshot(viewport_rect)
        self.camera.update(dt, smooth=self.settings.animations_enabled)
        self.canvas_renderer.update(dt, snap, self.settings)

        if snap is not None and self._cached_layout is not None:
            curves, _ = self.canvas_renderer.connection_renderer.get_cached_curves(
                snap,
                self._cached_layout,
                segments=self.settings.curve_segments(),
            )
            self.selection.update_hover(
                mouse_pos=mouse_pos,
                viewport_rect=viewport_rect,
                camera=self.camera,
                snapshot=snap,
                layout=self._cached_layout,
                curves=curves,
                include_disabled=self.settings.show_disabled_connections,
            )
        return snap

    def handle_canvas_event(
        self,
        event: pygame.event.Event,
        viewport_rect: pygame.Rect,
        mouse_pos: tuple[int, int],
    ) -> bool:
        if event.type == pygame.MOUSEWHEEL and viewport_rect.collidepoint(mouse_pos):
            factor = 1.14 if event.y > 0 else (1.0 / 1.14)
            self.camera.zoom_at(mouse_pos, viewport_rect, factor)
            return True

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and viewport_rect.collidepoint(mouse_pos):
            # Hit test first; if clicking empty canvas, start pan drag
            if self._cached_snapshot is not None and self._cached_layout is not None:
                curves, _ = self.canvas_renderer.connection_renderer.get_cached_curves(
                    self._cached_snapshot,
                    self._cached_layout,
                    segments=self.settings.curve_segments(),
                )
                if self.selection.handle_click(
                    mouse_pos,
                    viewport_rect,
                    self.camera,
                    self._cached_snapshot,
                    self._cached_layout,
                    curves,
                    self.settings.show_disabled_connections,
                ):
                    return True
            self.camera.start_drag(mouse_pos)
            return True

        if event.type == pygame.MOUSEMOTION:
            if self.camera.update_drag(mouse_pos):
                return True

        if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            if self.camera.dragging:
                self.camera.stop_drag()
                return True

        return False
