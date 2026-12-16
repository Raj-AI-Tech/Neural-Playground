# Architecture Overview — NEURAL PLAYGROUND (Phase 1)

## Design Principles

1. **Strict Separation of Simulation and Presentation**:
   `FlappyEnvironment` (`game/environment.py`) has zero dependency on `pygame.display`, fonts, or keyboard events. It can be instantiated in headless loops for high-speed batch training or unit tests.
2. **Fixed-Timestep Determinism**:
   `SimulationClock` (`core/clock.py`) accumulates real frame time (scaled by `game_speed`) and steps `FlappyEnvironment` in exact `fixed_dt = 1/60s` increments. Rendering FPS never alters jump height, gravity arc, or pipe velocity.
3. **Action Abstraction**:
   `EventManager` translates OS keyboard/mouse events into `HumanController.trigger_jump()` calls. Inside the simulation update, `NeuralPlaygroundApp` reads `controller.get_action(obs)` and passes the integer action (`0` or `1`) into `env.step(action)`. Replacing `HumanController` with a future `NEATController` requires no changes to `FlappyEnvironment`.
4. **Aspect-Preserving Logical Viewport**:
   All rendering targets a fixed `1280 × 720` logical surface (`self.logical_surface`), which is scaled smoothly to fit any window size or fullscreen monitor via `ViewportTransform` with centered letterboxing/pillarboxing.

## Data Flow per Frame

```text
Pygame Events ─▶ EventManager ─▶ HumanController (queues Action.JUMP)
                                        │
SimulationClock (fixed_dt substeps) ────▼
                                 FlappyEnvironment.step(action)
                                   ├── PhysicsEngine.step(bird, dt)
                                   ├── PipeManager.update(dt)
                                   ├── check_collisions(...)
                                   ├── ScoringSystem.update(...)
                                   └── ObservationManager.extract(...)
                                        │
GameRenderer + UI Screens ◀─────────────┘
```
