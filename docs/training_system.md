# Training System & Dashboard Integration

## Lifecycle & Threading Model

`TrainingManager` (`ai/training_manager.py`) runs NEAT evolution in a single controlled background worker thread (`NEAT-Training-Worker`, `daemon=True`) so the Pygame rendering and event loop (`NeuralPlaygroundApp`) remains responsive at 60 FPS.

### States (`TrainingState`)
- `IDLE`: Fresh or reset population awaiting `start()`.
- `RUNNING`: Background worker evaluates generations sequentially via `NeatEngine.run_generation()`.
- `PAUSED`: `_pause_event` cleared; the worker pauses cleanly between simulation ticks while preserving exact population and mid-generation agent states.
- `STOPPED`: `_stop_event` signals `TrainingInterrupted` inside the evaluation loop before `neat.Population` performs reproduction/speciation, preventing half-evaluated generations from evolving or corrupting state.
- `COMPLETED`: Target generation limit or NEAT `fitness_threshold` reached (or complete species extinction).
- `ERROR`: Worker caught an exception, recorded the error message in `TrainingStatisticsStore`, and halted cleanly.

### Thread-Safe Telemetry (`TrainingStatisticsStore`)
All reads from the UI (`ui/training_dashboard.py`) use `training_manager.get_snapshot()`, which returns an immutable `TrainingSnapshot` protected by a `threading.RLock`. Leading-agent live preview (`preview_state`) is a plain dictionary snapshot from `FlappyEnvironment.get_state()`—never a shared mutable environment reference.

### Training Modes
- **Mode A (AI Training Lab)**: Evaluates all 100 independent environments headlessly at configurable speed (`1x`, `2x`, `5x`, `10x`, or `MAX` unthrottled) and renders only the single leading agent preview in the dashboard viewport.
- **Mode B (Human Play)**: Completely isolated from `TrainingManager`; human gameplay uses `HumanController` and `ScoreManager` without interference.

### Reproducibility & Limitations
- Fresh populations accept `base_seed` (propagated to `neat.Population(..., seed=base_seed)` and `generation_seed = base_seed + generation`).
- Checkpoints persist Python's `random.getstate()` alongside NEAT's `innovation_tracker`.
- Note: Enabling future multiprocessing evaluation across worker processes would introduce non-deterministic evaluation order unless per-genome RNG streams are isolated.
