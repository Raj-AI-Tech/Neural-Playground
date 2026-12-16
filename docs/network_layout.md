# Network Layout Algorithm

## Dependency Layer Assignment

`NetworkTopology` (`visualization/network_topology.py`) computes layers via `neat.graphs.feed_forward_layers(inputs, outputs, enabled_connections)`:

1. **Layer 0 (Inputs)**: All 5 input nodes (`-1` to `-5`) ordered vertically on the left.
2. **Layers 1..K (Hidden)**: Active hidden nodes placed strictly by their topological dependency depth from `feed_forward_layers`.
3. **Detached Hidden Nodes**: Any hidden node present in the genome whose output path is currently disconnected/disabled is placed in a middle hidden band so it remains inspectable without overlapping active neurons.
4. **Layer K+1 (Outputs)**: Output neuron (`0`) placed on the far right.

## Crossing Reduction & Caching

- Hidden layers with multiple nodes are ordered vertically using a predecessor **barycenter** heuristic (average Y coordinate of incoming source nodes) to minimize edge crossings.
- Vertical spacing enforces `min_node_spacing = 76.0` px so large evolved topologies scale cleanly without overlapping nodes.
- `NetworkLayoutEngine` caches the computed `NetworkLayout` by `(layers, connection_topology_signature)`. Unchanged topologies reuse cached world coordinates and cached quadratic Bézier edge polylines (`ConnectionRenderer`) with zero per-frame layout recomputation.
