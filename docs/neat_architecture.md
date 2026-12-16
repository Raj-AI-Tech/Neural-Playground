# NEAT Architecture — NEURAL PLAYGROUND (Phase 2)

## Module Responsibilities

- `config/neat_config.txt`: Primary NEAT-Python 2.0.0 hyperparameter source (`pop_size = 100`, `num_inputs = 5`, `num_outputs = 1`, `feed_forward = True`, `activation_default = sigmoid`, mutation rates, speciation, stagnation, and reproduction).
- `ai/training_config.py`: `TrainingConfig` dataclass and `load_and_validate_neat_config()` which verifies before training that NEAT config has `num_inputs == 5` (`OBSERVATION_DIM`), `num_outputs == 1`, `feed_forward == True`, and `pop_size >= 2`.
- `ai/network_adapter.py`: Wraps `neat.nn.FeedForwardNetwork.create(genome, config)` without altering topology or weights, validates input length and finiteness (`math.isfinite`), and captures read-only `NetworkSnapshot` objects.
- `ai/genome_controller.py`: Implements `BaseController`, mapping network output `>= jump_threshold` (`0.5`) to `Action.JUMP (1)` and `< jump_threshold` to `Action.IDLE (0)` on an independent `FlappyEnvironment`.
- `ai/population_manager.py`: Owns `neat.Population` and spawns isolated `GenomeController` + `FlappyEnvironment` pairs per generation using deterministic `generation_seed = base_seed + generation`.
- `ai/evolution.py`: `EvolutionReporter` (`neat.reporting.BaseReporter`) and `compute_generation_stats()` capture genuine post-evaluation species metrics and population fitness distributions.
- `ai/champion_manager.py`: Tracks the all-time highest-fitness genome and persists champion snapshots via `GenomeManager`.
- `ai/neat_engine.py`: Executes single NEAT generations (`pop.run(evaluate_genomes, n=1)`), updates history/champions, and triggers periodic checkpoints.

## Phase 3 Neural Network Visualization Readiness

`NetworkAdapter.get_snapshot()` returns an immutable `NetworkSnapshot` containing:

- `genome_id`: Integer genome key.
- `input_nodes`, `hidden_nodes`, `output_nodes`: Ordered node IDs (active hidden nodes in topological evaluation order).
- `connections` & `enabled_connections`: `ConnectionInfo(in_node, out_node, weight, enabled)` tuples.
- `nodes`: `NodeInfo(node_id, role, activation_name, aggregation_name, bias, response, value)` tuples.
- `node_values`: Mapping `{node_id: float}` populated directly from `FeedForwardNetwork.values` after each forward pass (including hidden neuron activations).
- `inputs` & `outputs`: Exact normalized inputs and output activations from the latest step.

Future Phase 3 visualizers consume `TrainingSnapshot.preview_network` (or a dedicated `NetworkAdapter`) without modifying NEAT-Python internals or duplicating forward-pass math.
