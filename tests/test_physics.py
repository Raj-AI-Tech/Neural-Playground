"""Unit tests for fixed-timestep physics and FPS independence."""

from __future__ import annotations

import math

from core.clock import SimulationClock
from game.bird import Bird
from game.physics import PhysicsEngine


def test_gravity_accelerates_bird_downward() -> None:
    bird = Bird(x=320.0, y=300.0, radius=16.0, start_y=300.0)
    physics = PhysicsEngine(gravity=1100.0, jump_impulse=-380.0, max_fall_speed=650.0)
    dt = 1.0 / 60.0

    physics.step(bird, dt)

    assert bird.vy > 0.0
    assert math.isclose(bird.vy, 1100.0 * dt, rel_tol=1e-6)
    assert bird.y > 300.0


def test_jump_impulse_and_dead_guard() -> None:
    bird = Bird(x=320.0, y=300.0, radius=16.0, start_y=300.0)
    physics = PhysicsEngine(gravity=1100.0, jump_impulse=-380.0, max_fall_speed=650.0)

    assert physics.apply_jump(bird) is True
    assert bird.vy == -380.0

    physics.step(bird, 1.0 / 60.0)
    assert bird.y < 300.0

    # Dead bird must not jump or move
    bird.kill()
    frozen_y = bird.y
    frozen_vy = bird.vy
    assert physics.apply_jump(bird) is False
    physics.step(bird, 1.0 / 60.0)
    assert bird.y == frozen_y
    assert bird.vy == frozen_vy


def test_maximum_fall_velocity_is_respected() -> None:
    bird = Bird(x=320.0, y=100.0, radius=16.0, start_y=100.0)
    physics = PhysicsEngine(gravity=1100.0, jump_impulse=-380.0, max_fall_speed=650.0)

    for _ in range(300):
        physics.step(bird, 1.0 / 60.0)

    assert bird.vy <= 650.0
    assert math.isclose(bird.vy, 650.0, rel_tol=1e-6)


def test_physics_independent_of_rendering_fps() -> None:
    fixed_dt = 1.0 / 60.0
    physics = PhysicsEngine(gravity=1100.0, jump_impulse=-380.0, max_fall_speed=650.0)

    # Simulate 1.0s at 30 FPS (2 fixed substeps per rendered frame)
    bird_30 = Bird(x=320.0, y=300.0, radius=16.0, start_y=300.0)
    clock_30 = SimulationClock(fixed_dt=fixed_dt, target_fps=30, game_speed=1.0)
    physics.apply_jump(bird_30)
    total_steps_30 = 0
    for _ in range(30):
        steps = clock_30.consume_steps(1.0 / 30.0, active=True)
        total_steps_30 += steps
        for _ in range(steps):
            physics.step(bird_30, fixed_dt)

    # Simulate 1.0s at 120 FPS (1 fixed substep every 2 rendered frames)
    bird_120 = Bird(x=320.0, y=300.0, radius=16.0, start_y=300.0)
    clock_120 = SimulationClock(fixed_dt=fixed_dt, target_fps=120, game_speed=1.0)
    physics.apply_jump(bird_120)
    total_steps_120 = 0
    for _ in range(120):
        steps = clock_120.consume_steps(1.0 / 120.0, active=True)
        total_steps_120 += steps
        for _ in range(steps):
            physics.step(bird_120, fixed_dt)

    assert total_steps_30 == 60
    assert total_steps_120 == 60
    assert math.isclose(bird_30.y, bird_120.y, abs_tol=1e-6)
    assert math.isclose(bird_30.vy, bird_120.vy, abs_tol=1e-6)


def test_bird_reset_restores_initial_state() -> None:
    bird = Bird(x=320.0, y=310.0, radius=16.0, start_y=310.0)
    physics = PhysicsEngine()
    physics.apply_jump(bird)
    physics.step(bird, 1.0 / 60.0)
    bird.kill()

    bird.reset()
    assert bird.y == 310.0
    assert bird.vy == 0.0
    assert bird.rotation == 0.0
    assert bird.alive is True
