# Game Mechanics & Physics Specification

## Coordinate System

- Logical world dimensions: `1280 × 720` pixels (`x` right, `y` down).
- Playable sky span: `y ∈ [0, 624]` (`ground_y = 720 - 96 = 624`).
- Bird horizontal anchor: `x = 320.0`, initial vertical position `y = 310.0`, collision radius `16.0`.

## Physics Parameters

- `fixed_dt`: `1 / 60` s (`0.016667 s`)
- `gravity`: `1100.0` px/s²
- `jump_impulse`: `-380.0` px/s
- `max_fall_speed`: `650.0` px/s
- `max_rise_speed`: `-500.0` px/s
- Integration: semi-implicit Euler (`vy` clamped, then `y += vy * dt`).
- Pitch rotation: smooth velocity-driven interpolation from `-26°` (climb) to `+75°` (dive).

## Difficulty Presets

| Preset | Pipe Speed | Gap Size | Pipe Spacing |
| :--- | :--- | :--- | :--- |
| `easy` | `210 px/s` | `195 px` | `360 px` |
| `normal` | `250 px/s` | `165 px` | `320 px` |
| `hard` | `300 px/s` | `140 px` | `285 px` |

## Collision Geometry

- Exact Euclidean **circle-vs-AABB** check against each pipe's upper (`[0, top_y]`) and lower (`[bottom_y, ground_y]`) rectangles.
- Ground hit triggers when `bird.y + bird.radius >= ground_y`.
- Ceiling hit (enabled by default, configurable in Settings) triggers when `bird.y - bird.radius <= 0`.
- Collision checks short-circuit when `bird.alive` is `False` so no duplicate collision events can occur.
