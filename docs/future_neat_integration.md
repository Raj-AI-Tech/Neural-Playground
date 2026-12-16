# Future NEAT-Python Integration Guide (Phase 2 Blueprint)

> Note: NEAT training is **not** implemented in Phase 1. This document describes how Phase 2 will plug into the completed Phase 1 `FlappyEnvironment` without rewriting the simulation.

## 1. Observation Vector (`OBSERVATION_DIM = 5`)

`FlappyEnvironment.get_observation()` and `StepResult.observation` return a deterministic `list[float]` of length 5:

| Index | Name | Formula | Range |
| :--- | :--- | :--- | :--- |
| `0` | `bird_y_norm` | `clamp(bird.y / ground_y, 0.0, 1.0)` | `[0.0, 1.0]` |
| `1` | `bird_vy_norm` | `clamp(bird.vy / max_velocity, -1.0, 1.0)` | `[-1.0, 1.0]` |
| `2` | `next_pipe_dx_norm` | `clamp((next_pipe.center_x - bird.x) / world_width, -1.0, 1.0)` | `[-1.0, 1.0]` |
| `3` | `next_pipe_top_dy_norm` | `clamp((next_pipe.top_y - bird.y) / ground_y, -1.0, 1.0)` | `[-1.0, 1.0]` |
| `4` | `next_pipe_bottom_dy_norm` | `clamp((next_pipe.bottom_y - bird.y) / ground_y, -1.0, 1.0)` | `[-1.0, 1.0]` |

If no upcoming pipe exists yet, `next_pipe_dx_norm` defaults to `1.0` and vertical deltas use a centered virtual gap at `ground_y * 0.5`.

## 2. Action Space

- `0` (`Action.IDLE`): No jump applied.
- `1` (`Action.JUMP`): Applies `jump_impulse` for the current fixed step.

Example Phase 2 NEAT controller adapter:

```python
class NEATController(BaseController):
    def __init__(self, network) -> None:
        self.network = network

    def get_action(self, observation) -> int:
        output = self.network.activate(observation)
        return Action.JUMP if output[0] > 0.5 else Action.IDLE
```

## 3. Headless Multi-Agent Evaluation

Phase 2 can evaluate an entire NEAT population in parallel or batched headless loops using shared seeds (`env.reset(seed=generation_seed)`) so all genomes in a generation face the exact same obstacle sequence, and read `env.get_fitness_data()` (`score`, `pipes_passed`, `survival_time`, `steps`, `gap_center_distance`, `collision_source`) to compute genome fitness.
