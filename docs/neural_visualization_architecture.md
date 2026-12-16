# Neural Visualization Architecture (Phase 3)

## Overview

The `visualization/` package separates data extraction, topology layout, camera math, rendering, and user interaction from both NEAT training (`ai/`) and Flappy Bird physics (`game/`).

## Module Breakdown

- `visualization/network_snapshot.py`: Immutable `NeuronSnapshot` and `VisualizationSnapshot` dataclasses.
- `visualization/network_topology.py`: `analyze_genome_topology()` extracts input/hidden/output nodes, enabled/disabled connections, and dependency layers using `neat.graphs.feed_forward_layers`.
- `visualization/network_data_adapter.py`: `NetworkDataAdapter` constructs `VisualizationSnapshot` from either:
  - `from_genome(...)` (for `LIVE DEMO`, `CHAMPION`, and `SAVED FILES`), or
  - `from_network_snapshot(...)` (for `TRAINING`, reading thread-safe `TrainingSnapshot.preview_network` without touching mutable worker genomes).
- `visualization/network_inspector.py`: Read-only query helpers (`get_incoming_connections`, `get_outgoing_connections`, `find_connection`, `compute_complexity_stats`).
- `visualization/network_layout.py`: `NetworkLayoutEngine` calculates and caches 2D node positions by topology signature.
- `visualization/camera.py`: `Camera2D` handles world/screen transforms, cursor-anchored wheel zoom, drag panning, and smooth easing.
- `visualization/connection_renderer.py`, `neuron_renderer.py`, `signal_animation.py`, `network_renderer.py`: Render cached quadratic Bézier edges, glowing role-shaped neurons, bounded directional signal particles, scientific grid, and hover tooltips.
- `visualization/selection_manager.py`: Screen-space circle and polyline hit-testing for neurons and edges.
- `visualization/visualization_manager.py`: Coordinates data source switching, snapshot caching, layout auto-fit, and pause freezing.
- `visualization/panels/`: Modular UI panels (`InputPanel`, `OutputPanel`, `NeuronInspectorPanel`, `ConnectionInspectorPanel`, `NetworkOverviewPanel`, `LegendPanel`).
- `ui/neural_network_lab.py`: Integrated `NEURAL NETWORK LAB` screen.

## Thread Safety & Immutability

During concurrent training, the rendering thread only reads immutable `NetworkSnapshot` objects stored under `TrainingStatisticsStore._lock`. No visualization component ever modifies genome weights, biases, topology, or activation outputs.
