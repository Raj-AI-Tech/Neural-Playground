# Network Activation Tracking & Signal Animation

## Exact Activation Capture

In `neat-python 2.0.0`, `neat.nn.FeedForwardNetwork.activate(inputs)` stores every evaluated node's value inside `self.values` (`{node_id: float}`):
- Input keys (`-1 .. -5`) store the exact normalized observations passed into `activate()`.
- Hidden nodes in `node_evals` store `act_func(bias + response * agg_func(weighted_inputs))` in topological evaluation order.
- Output keys (`0`) store the final calculated network output.

`NetworkAdapter` (`ai/network_adapter.py`) captures `self.net.values` directly after every `activate()` call, validates finiteness, and exposes them via `NetworkSnapshot` without changing NEAT-Python's semantics or weights.

## Live vs. Inactive Inspection

- **Live Networks (`is_live=True`)**: `VisualizationSnapshot.inputs`, `outputs`, and `NeuronSnapshot.value` reflect the most recent forward pass.
- **Inactive Networks (`is_live=False`)**: When inspecting a saved champion or paused/unstarted population without active evaluation, `inputs=None`, `outputs=None`, `NeuronSnapshot.value=None`, and `decision="INACTIVE"`. The UI marks activations as unavailable rather than displaying stale or fabricated numbers.

## Visual Interpolation vs. Real Math

- Numerical panels (`InputPanel`, `OutputPanel`, `NeuronInspectorPanel`, `ConnectionInspectorPanel`) always display the **exact** values from `VisualizationSnapshot`.
- `NeuronRenderer.update_visual_smoothing()` applies optional exponential easing solely to visual glow/brightness when `animations_enabled=True`.
- `SignalAnimationManager` spawns bounded particles (`40` Low / `90` Medium / `160` High) along enabled connections only when `is_live=True` and `paused=False`. Particle polarity (`cyan` vs `pink`) and intensity derive from `source_activation * connection_weight`; particles have zero effect on neural computation or game physics.
