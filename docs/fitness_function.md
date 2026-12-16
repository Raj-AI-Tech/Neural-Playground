# Fitness Function Design

## Formula

For each living simulation step $t$ of a `GenomeController` (`ai/fitness.py`):

$$\text{Fitness}_t = \min\Big(\text{max\_fitness},\; \text{Fitness}_{t-1} + r_{\text{survival}} + \Delta\text{pipes}_t \cdot r_{\text{pipe}}\Big)$$

Default coefficients (`TrainingConfig` in `ai/training_config.py`):
- `survival_reward_per_step` ($r_{\text{survival}}$): `0.015` (`0.90` per simulated second at `60 Hz`).
- `pipe_passage_reward` ($r_{\text{pipe}}$): `10.0` per newly cleared pipe pair.
- `max_fitness`: `10000.0`.
- `max_steps_per_episode`: `18000` (5 simulated minutes per genome evaluation).

## Rationale & Safeguards

1. **Gradient Before First Pipe**: In Generation 0, most random networks crash before reaching Pipe 1 (`~4.6s` from spawn). Small survival rewards allow NEAT to select birds that stay airborne longer and fly toward the first gap.
2. **Navigation Dominance**: Clearing one pipe (`+10.0`) outweighs ~11 seconds of mere survival, preventing passive hovering from outscoring actual obstacle navigation.
3. **Zero Duplicate Pipe Rewards**: `FitnessTracker` tracks `_last_pipes_passed` monotonically so passing a pipe can grant `pipe_passage_reward` only once.
4. **Death Freeze**: Once `alive=False` or `finalize()` is called, `_finalized = True` locks fitness permanently so dead agents cannot accrue additional fitness.
5. **Bounded Accumulation**: `max_fitness` and `max_steps_per_episode` ensure immortal agents terminate cleanly and cannot cause infinite fitness or stalled generations.
6. **Determinism**: Given identical actions and environment seed, `FitnessTracker` produces bit-exact identical fitness values.
