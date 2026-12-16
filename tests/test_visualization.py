"""Comprehensive tests for Phase 3 NEAT neural network visualization engine."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import math
from pathlib import Path

import neat
import pygame
import pytest

from ai.network_adapter import NetworkAdapter
from ai.training_config import TrainingConfig, load_and_validate_neat_config
from core.application import NeuralPlaygroundApp
from game.game_state import GameState
from storage.settings_manager import SettingsManager
from visualization.camera import Camera2D
from visualization.connection_renderer import ConnectionRenderer
from visualization.network_data_adapter import NetworkDataAdapter
from visualization.network_inspector import NetworkInspector
from visualization.network_layout import NetworkLayoutEngine
from visualization.selection_manager import SelectionManager
from visualization.signal_animation import SignalAnimationManager
from visualization.visualization_settings import VisualizationQuality, VisualizationSettings


def _make_evolved_genome(num_mutations: int = 8, activation: str = "sigmoid"):
    cfg_path = Path(__file__).resolve().parent.parent / "config" / "neat_config.txt"
    config = load_and_validate_neat_config(cfg_path)
    config.genome_config.innovation_tracker = neat.InnovationTracker()
    config.genome_config.activation_default = activation

    genome = neat.DefaultGenome(42)
    genome.configure_new(config.genome_config)
    for _ in range(num_mutations):
        genome.mutate_add_node(config.genome_config)
        genome.mutate_add_connection(config.genome_config)
    return genome, config


def test_network_adapter_matches_neat_python_exact_outputs_and_hidden_activations() -> None:
    for act in ("sigmoid", "tanh"):
        genome, config = _make_evolved_genome(num_mutations=10, activation=act)
        ref_net = neat.nn.FeedForwardNetwork.create(genome, config)
        adapter = NetworkAdapter(genome_id=42, genome=genome, neat_config=config)

        obs = [0.42, -0.31, 0.58, -0.18, 0.22]
        ref_out = ref_net.activate(obs)
        adapter_out = adapter.activate(obs)

        assert len(adapter_out) == 1
        assert adapter_out[0] == pytest.approx(ref_out[0], abs=1e-12)

        # Verify intermediate hidden neuron activations match NEAT-Python's internal values
        viz_snap = NetworkDataAdapter.from_genome(
            genome_id=42,
            genome=genome,
            neat_config=config,
            generation=3,
            adapter=adapter,
            is_live=True,
            step=10,
        )
        assert viz_snap.is_live is True
        assert viz_snap.inputs == tuple(obs)
        assert viz_snap.outputs == tuple(adapter_out)
        for nid, val in ref_net.values.items():
            assert viz_snap.node_values[nid] == pytest.approx(val, abs=1e-12)


def test_inactive_snapshot_does_not_fabricate_activations_and_is_immutable() -> None:
    genome, config = _make_evolved_genome(num_mutations=6)
    # Disable one connection explicitly to test disabled tracking
    first_conn = next(iter(genome.connections.values()))
    first_conn.enabled = False

    snap = NetworkDataAdapter.from_genome(
        genome_id=42,
        genome=genome,
        neat_config=config,
        generation=5,
        source_label="SAVED CHAMPION",
        adapter=None,
        is_live=False,
    )

    assert snap.is_live is False
    assert snap.inputs is None
    assert snap.outputs is None
    assert snap.decision == "INACTIVE"
    assert snap.disabled_connection_count >= 1
    assert all(n.value is None for n in snap.nodes)

    with pytest.raises(FrozenInstanceError):
        snap.genome_id = 999  # type: ignore[misc]


def test_layout_ordering_large_network_and_topology_caching() -> None:
    genome, config = _make_evolved_genome(num_mutations=20)
    snap = NetworkDataAdapter.from_genome(
        genome_id=42,
        genome=genome,
        neat_config=config,
        is_live=False,
    )
    engine = NetworkLayoutEngine()
    layout1 = engine.get_layout(snap)
    layout2 = engine.get_layout(snap)

    # Identical topology returns cached instance without recomputing
    assert layout1 is layout2
    assert len(layout1.positions) == snap.total_neurons

    input_xs = [layout1.positions[nid][0] for nid in snap.input_nodes]
    output_xs = [layout1.positions[nid][0] for nid in snap.output_nodes]
    assert max(input_xs) < min(output_xs)
    for hid in snap.hidden_nodes:
        hx = layout1.positions[hid][0]
        assert max(input_xs) < hx < min(output_xs)

    # Mutate topology and confirm layout updates cleanly
    genome.mutate_add_node(config.genome_config)
    snap2 = NetworkDataAdapter.from_genome(
        genome_id=42,
        genome=genome,
        neat_config=config,
        is_live=False,
    )
    layout3 = engine.get_layout(snap2)
    assert layout3 is not layout1


def test_camera_zoom_pan_fit_and_selection_hit_testing() -> None:
    genome, config = _make_evolved_genome(num_mutations=6)
    snap = NetworkDataAdapter.from_genome(
        genome_id=42,
        genome=genome,
        neat_config=config,
        is_live=False,
    )
    engine = NetworkLayoutEngine()
    layout = engine.get_layout(snap)

    viewport = pygame.Rect(274, 88, 708, 502)
    cam = Camera2D()
    cam.fit_to_bounds(layout.bounds, viewport, immediate=True)
    initial_zoom = cam.zoom

    # Zoom toward cursor
    cam.zoom_at(viewport.center, viewport, 1.25)
    cam.update(0.1, smooth=False)
    assert cam.zoom > initial_zoom

    # Pan
    x_before = cam.x
    cam.pan_by_screen_delta(50.0, -30.0)
    assert cam.x < x_before

    # Fit/reset restores cleanly
    cam.fit_to_bounds(layout.bounds, viewport, immediate=True)
    assert math.isclose(cam.zoom, initial_zoom, rel_tol=1e-5)

    # Neuron hit-testing
    sel = SelectionManager()
    conn_renderer = ConnectionRenderer()
    curves, _ = conn_renderer.get_cached_curves(snap, layout, segments=10)
    target_nid = snap.input_nodes[0]
    screen_pt = cam.world_to_screen(layout.positions[target_nid], viewport)
    clicked = sel.handle_click(
        (int(screen_pt[0]), int(screen_pt[1])),
        viewport,
        cam,
        snap,
        layout,
        curves,
        include_disabled=False,
    )
    assert clicked is True
    assert sel.state.selected_node_id == target_nid

    # Connection hit-testing (midpoint of first enabled connection)
    if snap.enabled_connections:
        c0 = snap.enabled_connections[0]
        pts = curves[(c0.in_node, c0.out_node)]
        mid_world = pts[len(pts) // 2]
        mid_screen = cam.world_to_screen(mid_world, viewport)
        clicked_conn = sel.handle_click(
            (int(mid_screen[0]), int(mid_screen[1])),
            viewport,
            cam,
            snap,
            layout,
            curves,
            include_disabled=False,
        )
        assert clicked_conn is True
        assert sel.state.selected_connection == (c0.in_node, c0.out_node)
        assert NetworkInspector.find_connection(snap, c0.in_node, c0.out_node) is not None


def test_signal_animation_bounded_and_disabled_when_inactive() -> None:
    genome, config = _make_evolved_genome(num_mutations=6)
    adapter = NetworkAdapter(genome_id=42, genome=genome, neat_config=config)
    adapter.activate([0.6, -0.4, 0.5, -0.2, 0.3])

    live_snap = NetworkDataAdapter.from_genome(
        genome_id=42,
        genome=genome,
        neat_config=config,
        adapter=adapter,
        is_live=True,
        step=1,
    )
    sig = SignalAnimationManager()
    settings = VisualizationSettings(quality=VisualizationQuality.LOW)

    for step in range(30):
        live_snap_step = NetworkDataAdapter.from_genome(
            genome_id=42,
            genome=genome,
            neat_config=config,
            adapter=adapter,
            is_live=True,
            step=step + 1,
        )
        sig.update(0.05, live_snap_step, settings)
        assert sig.active_count() <= settings.max_particles()

    # Inactive snapshot clears particles cleanly
    inactive_snap = NetworkDataAdapter.from_genome(
        genome_id=42,
        genome=genome,
        neat_config=config,
        adapter=None,
        is_live=False,
    )
    sig.update(0.05, inactive_snap, settings)
    assert sig.active_count() == 0


def test_neural_network_lab_renders_during_concurrent_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")

    src_cfg = Path(__file__).resolve().parent.parent / "config" / "neat_config.txt"
    small_cfg = tmp_path / "neat.txt"
    small_cfg.write_text(
        src_cfg.read_text(encoding="utf-8").replace("pop_size               = 100", "pop_size               = 16"),
        encoding="utf-8",
    )

    t_cfg = TrainingConfig(
        neat_config_path=small_cfg,
        max_steps_per_episode=600,
        training_speed=0.0,
        checkpoint_dir=tmp_path / "ckpts",
        champion_dir=tmp_path / "champs",
        history_path=tmp_path / "history.json",
    )
    app = NeuralPlaygroundApp(
        settings_manager=SettingsManager(tmp_path / "settings.json"),
        training_config=t_cfg,
    )
    app.scores.path = tmp_path / "scores.json"

    try:
        app.training_manager.start(max_generations=2)
        app._open_neural_network_lab(source_mode="live_training")
        assert app.state_manager.state == GameState.NEURAL_NETWORK_LAB

        for _ in range(30):
            app._process_frame_events()
            app._update(1.0 / 60.0)
            app._render()

        # Verify switching modes (live_demo, champion, saved) renders cleanly
        for mode in ("live_demo", "champion", "saved"):
            app.viz_manager.set_source_mode(mode, app.neural_network_lab.CANVAS_RECT)
            app._update(1.0 / 60.0)
            app._render()
    finally:
        app.shutdown()
