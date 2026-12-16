"""Unit tests for procedural pipe spawning, movement, recycling, and determinism."""

from __future__ import annotations

import math

from game.pipe_manager import PipeManager


def test_pipes_spawn_within_valid_boundaries_and_unique_ids() -> None:
    pm = PipeManager(
        world_width=1280.0,
        ground_y=624.0,
        pipe_width=76.0,
        pipe_speed=250.0,
        pipe_gap=165.0,
        pipe_spacing=320.0,
        min_margin_top=70.0,
        min_margin_bottom=70.0,
        max_gap_delta=210.0,
        seed=123,
    )

    for _ in range(40):
        pm.spawn_pipe(x=1400.0)

    ids = [p.pipe_id for p in pm.pipes]
    assert len(ids) == len(set(ids)) == 40

    for idx, pipe in enumerate(pm.pipes):
        assert pipe.top_y >= 70.0 - 1e-6
        assert pipe.bottom_y <= 624.0 - 70.0 + 1e-6
        assert math.isclose(pipe.bottom_y - pipe.top_y, 165.0, abs_tol=1e-6)
        if idx > 0:
            delta = abs(pipe.gap_center - pm.pipes[idx - 1].gap_center)
            assert delta <= 210.0 + 1e-6


def test_pipes_move_and_recycle_offscreen() -> None:
    pm = PipeManager(
        world_width=1280.0,
        ground_y=624.0,
        pipe_width=76.0,
        pipe_speed=250.0,
        pipe_gap=165.0,
        pipe_spacing=320.0,
        seed=42,
    )
    first = pm.spawn_pipe(x=20.0)
    first_id = first.pipe_id

    # Move 1 second left -> x goes from 20 to -230, well below recycle threshold (-96)
    for _ in range(60):
        pm.update(1.0 / 60.0)

    remaining_ids = [p.pipe_id for p in pm.pipes]
    assert first_id not in remaining_ids
    assert len(pm.pipes) >= 1


def test_deterministic_seed_produces_identical_layouts() -> None:
    pm_a = PipeManager(seed=999)
    pm_b = PipeManager(seed=999)

    for _ in range(250):
        pm_a.update(1.0 / 60.0)
        pm_b.update(1.0 / 60.0)

    assert len(pm_a.pipes) == len(pm_b.pipes)
    for pa, pb in zip(pm_a.pipes, pm_b.pipes):
        assert pa.pipe_id == pb.pipe_id
        assert math.isclose(pa.x, pb.x, abs_tol=1e-9)
        assert math.isclose(pa.gap_center, pb.gap_center, abs_tol=1e-9)


def test_next_pipe_selection() -> None:
    pm = PipeManager(pipe_width=76.0, seed=1)
    p1 = pm.spawn_pipe(x=200.0)  # right = 276
    p2 = pm.spawn_pipe(x=520.0)  # right = 596

    # Bird at x=320, radius=16 -> clearance_x = 304 > p1.right (276), so next pipe is p2
    selected = pm.get_next_pipe(bird_x=320.0, bird_radius=16.0)
    assert selected is not None
    assert selected.pipe_id == p2.pipe_id

    # Bird at x=250 -> still overlapping p1
    selected_early = pm.get_next_pipe(bird_x=250.0, bird_radius=16.0)
    assert selected_early is not None
    assert selected_early.pipe_id == p1.pipe_id
