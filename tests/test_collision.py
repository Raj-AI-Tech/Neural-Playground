"""Unit tests for circle-vs-pipe, ground, ceiling, and edge-case collisions."""

from __future__ import annotations

from game.bird import Bird
from game.collision import CollisionSource, check_collisions
from game.pipe import PipePair


def test_upper_pipe_collision() -> None:
    bird = Bird(x=320.0, y=150.0, radius=16.0, start_y=300.0)
    pipe = PipePair(pipe_id=1, x=290.0, width=76.0, gap_center=300.0, gap_size=160.0)
    # pipe.top_y = 220 -> bird at y=150 is inside upper pipe
    res = check_collisions(bird, [pipe], ground_y=624.0)
    assert res.collided is True
    assert res.source == CollisionSource.UPPER_PIPE
    assert res.pipe_id == 1


def test_lower_pipe_collision() -> None:
    bird = Bird(x=320.0, y=420.0, radius=16.0, start_y=300.0)
    pipe = PipePair(pipe_id=2, x=290.0, width=76.0, gap_center=300.0, gap_size=160.0)
    # pipe.bottom_y = 380 -> bird at y=420 is inside lower pipe
    res = check_collisions(bird, [pipe], ground_y=624.0)
    assert res.collided is True
    assert res.source == CollisionSource.LOWER_PIPE
    assert res.pipe_id == 2


def test_clean_passage_through_gap_does_not_collide() -> None:
    bird = Bird(x=320.0, y=300.0, radius=16.0, start_y=300.0)
    pipe = PipePair(pipe_id=3, x=290.0, width=76.0, gap_center=300.0, gap_size=160.0)
    res = check_collisions(bird, [pipe], ground_y=624.0)
    assert res.collided is False
    assert res.source == CollisionSource.NONE


def test_circle_corner_grace_near_miss() -> None:
    # Bird near corner of upper pipe outside circle radius should NOT falsely hit
    pipe = PipePair(pipe_id=4, x=300.0, width=76.0, gap_center=300.0, gap_size=160.0)
    # Corner is at (300, 220). Bird at (287, 233) has distance sqrt(13^2 + 13^2) = 18.38 > 16
    bird = Bird(x=287.0, y=233.0, radius=16.0, start_y=300.0)
    res = check_collisions(bird, [pipe], ground_y=624.0)
    assert res.collided is False


def test_ground_and_ceiling_collisions() -> None:
    bird_ground = Bird(x=320.0, y=608.0, radius=16.0, start_y=300.0)
    res_g = check_collisions(bird_ground, [], ground_y=624.0)
    assert res_g.collided is True
    assert res_g.source == CollisionSource.GROUND

    bird_ceil = Bird(x=320.0, y=15.0, radius=16.0, start_y=300.0)
    res_c = check_collisions(bird_ceil, [], ground_y=624.0, ceiling_collision=True)
    assert res_c.collided is True
    assert res_c.source == CollisionSource.CEILING

    res_no_c = check_collisions(bird_ceil, [], ground_y=624.0, ceiling_collision=False)
    assert res_no_c.collided is False


def test_no_duplicate_collision_when_already_dead() -> None:
    bird = Bird(x=320.0, y=615.0, radius=16.0, start_y=300.0)
    bird.kill()
    res = check_collisions(bird, [], ground_y=624.0)
    assert res.collided is False
    assert res.source == CollisionSource.NONE
