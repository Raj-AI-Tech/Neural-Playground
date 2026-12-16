"""Pure topology extraction and dependency layer calculation for NEAT genomes."""

from __future__ import annotations

from dataclasses import dataclass

import neat
from neat.graphs import feed_forward_layers

from ai.network_adapter import ConnectionInfo


@dataclass(frozen=True)
class NetworkTopology:
    """Extracted structural dependency graph of a NEAT genome."""

    input_nodes: tuple[int, ...]
    hidden_nodes: tuple[int, ...]
    output_nodes: tuple[int, ...]
    connections: tuple[ConnectionInfo, ...]
    enabled_connections: tuple[ConnectionInfo, ...]
    disabled_connections: tuple[ConnectionInfo, ...]
    layers: tuple[tuple[int, ...], ...]
    node_layers: dict[int, int]
    execution_order: tuple[int, ...]
    network_depth: int
    required_nodes: tuple[int, ...]
    detached_hidden_nodes: tuple[int, ...]


def analyze_genome_topology(
    genome: neat.DefaultGenome,
    neat_config: neat.Config,
) -> NetworkTopology:
    """Extract input/hidden/output nodes, connections, and exact dependency layers."""
    gcfg = neat_config.genome_config
    input_nodes = tuple(int(k) for k in gcfg.input_keys)
    output_nodes = tuple(int(k) for k in gcfg.output_keys)
    input_set = set(input_nodes)
    output_set = set(output_nodes)

    all_conns = tuple(
        ConnectionInfo(
            in_node=int(cg.key[0]),
            out_node=int(cg.key[1]),
            weight=float(cg.weight),
            enabled=bool(cg.enabled),
        )
        for cg in sorted(genome.connections.values(), key=lambda c: c.key)
    )
    enabled_conns = tuple(c for c in all_conns if c.enabled)
    disabled_conns = tuple(c for c in all_conns if not c.enabled)
    conn_keys = [(c.in_node, c.out_node) for c in enabled_conns]

    # Use NEAT-Python's exact feed_forward_layers algorithm
    raw_layers, required = feed_forward_layers(list(input_nodes), list(output_nodes), conn_keys)
    required_nodes = tuple(sorted(int(n) for n in required))

    # Build clean layer assignment:
    # Layer 0 = inputs
    # Layers 1..K = active hidden layers (longest dependency path from inputs)
    # Final layer = outputs
    node_layers: dict[int, int] = {nid: 0 for nid in input_nodes}
    active_hidden_layers: list[tuple[int, ...]] = []
    exec_order: list[int] = []

    for layer_set in raw_layers:
        hidden_in_layer = sorted(int(n) for n in layer_set if n not in input_set and n not in output_set)
        if hidden_in_layer:
            layer_idx = len(active_hidden_layers) + 1
            for nid in hidden_in_layer:
                node_layers[nid] = layer_idx
            active_hidden_layers.append(tuple(hidden_in_layer))
        for nid in sorted(int(n) for n in layer_set):
            exec_order.append(nid)

    all_genome_hidden = sorted(
        int(nid) for nid in genome.nodes.keys() if nid not in input_set and nid not in output_set
    )
    assigned_hidden = {nid for layer in active_hidden_layers for nid in layer}
    detached_hidden = tuple(nid for nid in all_genome_hidden if nid not in assigned_hidden)

    # Gracefully place detached hidden nodes (unused by active output path) in a dedicated middle band
    if detached_hidden:
        if not active_hidden_layers:
            for nid in detached_hidden:
                node_layers[nid] = 1
            active_hidden_layers.append(detached_hidden)
        else:
            last_hid_idx = len(active_hidden_layers)
            for nid in detached_hidden:
                node_layers[nid] = last_hid_idx
            active_hidden_layers[-1] = tuple(sorted(set(active_hidden_layers[-1]) | set(detached_hidden)))

    output_layer_idx = len(active_hidden_layers) + 1
    for nid in output_nodes:
        node_layers[nid] = output_layer_idx

    full_layers = (input_nodes, *active_hidden_layers, output_nodes)
    ordered_hidden = tuple(nid for layer in active_hidden_layers for nid in layer)

    return NetworkTopology(
        input_nodes=input_nodes,
        hidden_nodes=ordered_hidden,
        output_nodes=output_nodes,
        connections=all_conns,
        enabled_connections=enabled_conns,
        disabled_connections=disabled_conns,
        layers=full_layers,
        node_layers=node_layers,
        execution_order=tuple(exec_order),
        network_depth=len(full_layers) - 1,
        required_nodes=required_nodes,
        detached_hidden_nodes=detached_hidden,
    )
