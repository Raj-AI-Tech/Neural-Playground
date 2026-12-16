# Checkpoint, Champion & History Persistence

## 1. Population Checkpoints (`storage/checkpoint_manager.py`)

- **Format**: Gzip-compressed pickle payload matching `neat-python 2.0.0`'s `neat.Checkpointer.restore_checkpoint` format: `(generation, config, population, species_set, random_state)` with `config.genome_config.innovation_tracker` preserved.
- **Sidecar Metadata**: Every checkpoint `neat-checkpoint-<gen>` writes a companion `neat-checkpoint-<gen>.meta.json` containing `generation`, `timestamp`, `pop_size`, `num_inputs`, `num_outputs`, `feed_forward`, `champion_fitness`, and `base_seed`.
- **Atomic Writes**: Data is written to a `.tmp` file first and moved into place via `Path.replace()`, preventing half-written checkpoints if interrupted.
- **Compatibility Validation**: Loading validates file existence, gzip/pickle integrity, and compatibility of `num_inputs`, `num_outputs`, and `feed_forward` against the active `neat_config.txt`, raising `CheckpointError` with clear diagnostics on mismatch or corruption.
- **Automatic & Manual**: `NeatEngine` saves automatically every `checkpoint_interval` generations (default: `5`) and on `fitness_threshold` completion; users can also trigger manual saves/loads from the Training Lab UI (`SAVE` / `LOAD`).

## 2. Champion Genomes (`storage/genome_manager.py`)

- Whenever a genome surpasses the previous all-time best fitness, `ChampionManager` deep-copies the `DefaultGenome` and saves both `data/champions/champion_latest.pkl` and a generation-stamped `champion_gen_<N>_id_<ID>.pkl` with companion `.meta.json` (`fitness`, `pipes_passed`, `total_nodes`, `enabled_connections`).

## 3. Training History (`storage/training_history.py`)

- After each completed generation, `NeatEngine` appends the generation summary (`generation`, `best_fitness`, `avg_fitness`, `median_fitness`, `worst_fitness`, `best_pipes_passed`, `avg_pipes_passed`, `species_count`, `population_size`, `champion_genome_id`, `champion_survival_time`, `duration_seconds`, `evaluations_per_sec`) to `data/training_history.json` via atomic write.
- Resuming from a checkpoint preserves prior history and cleanly updates entries if a generation index is re-evaluated. Corrupted JSON files recover gracefully without crashing the application.
