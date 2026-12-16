"""Headless, deterministic Flappy Bird simulation environment ready for NEAT-Python."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from controllers.base_controller import Action
from game.bird import Bird
from game.collision import CollisionResult, CollisionSource, check_collisions
from game.physics import PhysicsEngine
from game.pipe import PipePair
from game.pipe_manager import PipeManager
from game.scoring import ScoringSystem
from observation.observation_manager import ObservationManager
from storage.settings_manager import SimulationConfig


@dataclass(frozen=True)
class StepResult:
    """Structured result returned by FlappyEnvironment.step(action)."""

    observation: list[float]
    reward: float
    done: bool
    info: dict[str, Any]


class FlappyEnvironment:
    """Self-contained simulation environment decoupled from rendering and input devices.

    Future NEAT agents can instantiate and step this class directly at high speed
    without creating a Pygame window.
    """

    def __init__(
        self,
        config: SimulationConfig | None = None,
        seed: int | None = None,
        initial_best_score: int = 0,
    ) -> None:
        self.config = config or SimulationConfig()
        self._seed = seed

        self.bird = Bird(
            x=self.config.bird_x,
            y=self.config.bird_start_y,
            radius=self.config.bird_radius,
            start_y=self.config.bird_start_y,
        )
        self.physics = PhysicsEngine(
            gravity=self.config.gravity,
            jump_impulse=self.config.jump_impulse,
            max_fall_speed=self.config.max_fall_speed,
            max_rise_speed=self.config.max_rise_speed,
        )
        self.pipe_manager = PipeManager(
            world_width=self.config.world_width,
            ground_y=self.config.ground_y,
            pipe_width=self.config.pipe_width,
            pipe_speed=self.config.pipe_speed,
            pipe_gap=self.config.pipe_gap,
            pipe_spacing=self.config.pipe_spacing,
            min_margin_top=self.config.min_margin_top,
            min_margin_bottom=self.config.min_margin_bottom,
            max_gap_delta=self.config.max_gap_delta,
            spawn_offset_x=self.config.spawn_offset_x,
            seed=seed,
        )
        self.scoring = ScoringSystem(initial_best_score=initial_best_score)
        self.observation_manager = ObservationManager(
            world_width=self.config.world_width,
            ground_y=self.config.ground_y,
            max_velocity=max(
                abs(self.config.max_fall_speed),
                abs(self.config.max_rise_speed),
            ),
            default_gap_size=self.config.pipe_gap,
        )

        self.steps: int = 0
        self.world_scroll_x: float = 0.0
        self.last_collision: CollisionResult = CollisionResult(
            collided=False,
            source=CollisionSource.NONE,
        )
        self._last_scored: bool = False
        self._last_jumped: bool = False

        self.reset(seed=seed)

    def apply_config(self, config: SimulationConfig) -> None:
        """Update simulation parameters from a new SimulationConfig."""
        self.config = config
        self.bird.x = config.bird_x
        self.bird.start_y = config.bird_start_y
        self.bird.radius = config.bird_radius
        self.physics.gravity = config.gravity
        self.physics.jump_impulse = config.jump_impulse
        self.physics.max_fall_speed = config.max_fall_speed
        self.physics.max_rise_speed = config.max_rise_speed
        self.pipe_manager.ground_y = config.ground_y
        self.pipe_manager.configure(
            pipe_speed=config.pipe_speed,
            pipe_gap=config.pipe_gap,
            pipe_spacing=config.pipe_spacing,
        )
        self.observation_manager.world_width = max(1.0, config.world_width)
        self.observation_manager.ground_y = max(1.0, config.ground_y)
        self.observation_manager.max_velocity = max(
            1.0,
            abs(config.max_fall_speed),
            abs(config.max_rise_speed),
        )
        self.observation_manager.default_gap_size = max(1.0, config.pipe_gap)

    def reset(
        self,
        seed: int | None = None,
        best_score: int | None = None,
    ) -> list[float]:
        """Reset the environment to a clean starting state and return initial observation."""
        if seed is not None:
            self._seed = seed
        self.bird.reset(start_y=self.config.bird_start_y)
        self.pipe_manager.reset(seed=self._seed)
        self.pipe_manager.spawn_pipe()
        self.scoring.reset(best_score=best_score)
        self.steps = 0
        self.world_scroll_x = 0.0
        self.last_collision = CollisionResult(collided=False, source=CollisionSource.NONE)
        self._last_scored = False
        self._last_jumped = False
        return self.get_observation()

    def step(self, action: int) -> StepResult:
        """Advance the simulation by one fixed physics timestep using action (0 or 1)."""
        if action not in (Action.IDLE, Action.JUMP):
            raise ValueError(f"Invalid action {action!r}; expected 0 (IDLE) or 1 (JUMP).")

        self._last_scored = False
        self._last_jumped = False

        if not self.bird.alive:
            obs = self.get_observation()
            return StepResult(
                observation=obs,
                reward=0.0,
                done=True,
                info={
                    "score": self.scoring.score,
                    "scored": False,
                    "jumped": False,
                    "collision": self.last_collision.source.value,
                },
            )

        dt = self.config.fixed_dt
        if action == Action.JUMP:
            self._last_jumped = self.physics.apply_jump(self.bird)

        self.physics.step(self.bird, dt)
        self.pipe_manager.update(dt)
        self.world_scroll_x += self.pipe_manager.pipe_speed * dt
        self.steps += 1

        collision = check_collisions(
            bird=self.bird,
            pipes=self.pipe_manager.pipes,
            ground_y=self.config.ground_y,
            ceiling_collision=self.config.ceiling_collision,
        )

        reward = 0.01  # Small survival reward per timestep for future NEAT shaping
        if collision.collided:
            self.last_collision = collision
            self.bird.kill()
            # Clamp bird to ground if ground hit so visual resting looks clean
            if collision.source == CollisionSource.GROUND:
                self.bird.y = self.config.ground_y - self.bird.radius
            self.scoring.finalize()
            reward = -1.0
        else:
            scored = self.scoring.update(
                dt=dt,
                bird_x=self.bird.x,
                pipes=self.pipe_manager.pipes,
                alive=self.bird.alive,
            )
            if scored:
                self._last_scored = True
                reward += 1.0

        obs = self.get_observation()
        return StepResult(
            observation=obs,
            reward=reward,
            done=not self.bird.alive,
            info={
                "score": self.scoring.score,
                "scored": self._last_scored,
                "jumped": self._last_jumped,
                "collision": self.last_collision.source.value,
            },
        )

    def get_next_pipe(self) -> PipePair | None:
        """Return the next upcoming PipePair relative to the bird."""
        return self.pipe_manager.get_next_pipe(self.bird.x, self.bird.radius)

    def get_observation(self) -> list[float]:
        """Return the normalized 5-feature observation vector for the current state."""
        return self.observation_manager.extract(self.bird, self.get_next_pipe())

    def get_score(self) -> int:
        """Return current run score."""
        return self.scoring.score

    def is_alive(self) -> bool:
        """Return True while the bird has not collided."""
        return self.bird.alive

    def get_state(self) -> dict[str, Any]:
        """Return a serializable snapshot of the complete simulation state."""
        next_pipe = self.get_next_pipe()
        return {
            "alive": self.bird.alive,
            "steps": self.steps,
            "score": self.scoring.score,
            "best_score": self.scoring.best_score,
            "pipes_passed": self.scoring.pipes_passed,
            "survival_time": self.scoring.survival_time,
            "collision": self.last_collision.source.value,
            "bird": {
                "x": self.bird.x,
                "y": self.bird.y,
                "vy": self.bird.vy,
                "rotation": self.bird.rotation,
                "radius": self.bird.radius,
            },
            "next_pipe_id": next_pipe.pipe_id if next_pipe else None,
            "pipes": [
                {
                    "id": p.pipe_id,
                    "x": p.x,
                    "width": p.width,
                    "top_y": p.top_y,
                    "bottom_y": p.bottom_y,
                    "gap_center": p.gap_center,
                    "gap_size": p.gap_size,
                    "passed": p.passed,
                    "scored": p.scored,
                }
                for p in self.pipe_manager.pipes
            ],
        }

    def get_fitness_data(self) -> dict[str, float | int | bool | str]:
        """Return structured telemetry suitable for NEAT fitness evaluation."""
        next_pipe = self.get_next_pipe()
        gap_offset = abs(next_pipe.gap_center - self.bird.y) if next_pipe else 0.0
        return {
            "score": self.scoring.score,
            "pipes_passed": self.scoring.pipes_passed,
            "survival_time": self.scoring.survival_time,
            "steps": self.steps,
            "alive": self.bird.alive,
            "gap_center_distance": gap_offset,
            "collision_source": self.last_collision.source.value,
        }
