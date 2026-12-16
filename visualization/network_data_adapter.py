"""Adapter converting NEAT genomes and live NetworkAdapters into VisualizationSnapshots."""

from __future__ import annotations

import neat

from neat.graphs import feed_forward_layers

from ai.network_adapter import ConnectionInfo, NetworkAdapter, NetworkSnapshot
from visualization.network_snapshot import NeuronSnapshot, VisualizationSnapshot
from visualization.network_topology import analyze_genome_topology


class NetworkDataAdapter:
    """Produces immutable VisualizationSnapshots from live or inactive NEAT networks.

    Never alters genome topology or weights, and never invents runtime activations
    when inspecting an inactive genome.
    """

    @staticmethod
    def from_network_snapshot(
        net_snap: NetworkSnapshot,
        generation: int | None = None,
        source_label: str = "LIVE TRAINING GENOME",
        is_live: bool = True,
        step: int | None = None,
        jump_threshold: float = 0.5,
    ) -> VisualizationSnapshot:
        """Convert an immutable thread-safe NetworkSnapshot into a VisualizationSnapshot."""
        input_nodes = net_snap.input_nodes
        output_nodes = net_snap.output_nodes
        input_set = set(input_nodes)
        output_set = set(output_nodes)

        conn_keys = [(c.in_node, c.out_node) for c in net_snap.enabled_connections]
        raw_layers, _required = feed_forward_layers(list(input_nodes), list(output_nodes), conn_keys)

        node_layers: dict[int, int] = {nid: 0 for nid in input_nodes}
        active_hidden_layers: list[tuple[int, ...]] = []
        exec_order: list[int] = []
        for layer_set in raw_layers:
            hidden_in_layer = sorted(int(n) for n in layer_set if n not in input_set and n not in output_set)
            if hidden_in_layer:
                idx = len(active_hidden_layers) + 1
                for nid in hidden_in_layer:
                    node_layers[nid] = idx
                active_hidden_layers.append(tuple(hidden_in_layer))
            for nid in sorted(int(n) for n in layer_set):
                exec_order.append(nid)

        assigned_hidden = {nid for layer in active_hidden_layers for nid in layer}
        detached = tuple(sorted(nid for nid in net_snap.hidden_nodes if nid not in assigned_hidden))
        if detached:
            if not active_hidden_layers:
                for nid in detached:
                    node_layers[nid] = 1
                active_hidden_layers.append(detached)
            else:
                idx = len(active_hidden_layers)
                for nid in detached:
                    node_layers[nid] = idx
                active_hidden_layers[-1] = tuple(sorted(set(active_hidden_layers[-1]) | set(detached)))

        out_layer_idx = len(active_hidden_layers) + 1
        for nid in output_nodes:
            node_layers[nid] = out_layer_idx

        full_layers = (input_nodes, *active_hidden_layers, output_nodes)
        incoming: dict[int, int] = {n.node_id: 0 for n in net_snap.nodes}
        outgoing: dict[int, int] = dict(incoming)
        for c in net_snap.enabled_connections:
            if c.out_node in incoming:
                incoming[c.out_node] += 1
            if c.in_node in outgoing:
                outgoing[c.in_node] += 1

        nodes: list[NeuronSnapshot] = []
        act_funcs: set[str] = set()
        agg_funcs: set[str] = set()
        for n in net_snap.nodes:
            if n.role != "input":
                act_funcs.add(n.activation_name)
                agg_funcs.add(n.aggregation_name)
            val = net_snap.node_values.get(n.node_id, n.value) if is_live else None
            nodes.append(
                NeuronSnapshot(
                    node_id=n.node_id,
                    role=n.role,
                    layer=node_layers.get(n.node_id, 0),
                    bias=n.bias,
                    response=n.response,
                    activation_name=n.activation_name,
                    aggregation_name=n.aggregation_name,
                    value=val,
                    incoming_count=incoming.get(n.node_id, 0),
                    outgoing_count=outgoing.get(n.node_id, 0),
                )
            )

        disabled_conns = tuple(c for c in net_snap.connections if not c.enabled)
        out_val = float(net_snap.outputs[0]) if (is_live and net_snap.outputs) else 0.0
        decision = ("JUMP" if out_val >= jump_threshold else "DO NOTHING") if is_live else "INACTIVE"

        return VisualizationSnapshot(
            genome_id=net_snap.genome_id,
            generation=generation,
            source_label=source_label,
            is_live=is_live,
            step=step if is_live else None,
            input_nodes=input_nodes,
            hidden_nodes=net_snap.hidden_nodes,
            output_nodes=output_nodes,
            layers=full_layers,
            execution_order=tuple(exec_order),
            network_depth=len(full_layers) - 1,
            nodes=tuple(nodes),
            node_map={n.node_id: n for n in nodes},
            connections=net_snap.connections,
            enabled_connections=net_snap.enabled_connections,
            disabled_connections=disabled_conns,
            activation_functions=tuple(sorted(act_funcs)),
            aggregation_functions=tuple(sorted(agg_funcs)),
            inputs=net_snap.inputs if is_live else None,
            outputs=net_snap.outputs if is_live else None,
            node_values=dict(net_snap.node_values) if is_live else {},
            jump_threshold=float(jump_threshold),
            decision=decision,
        )

    @staticmethod
    def from_genome(
        genome_id: int,
        genome: neat.DefaultGenome,
        neat_config: neat.Config,
        generation: int | None = None,
        source_label: str = "INACTIVE GENOME",
        adapter: NetworkAdapter | None = None,
        is_live: bool = False,
        step: int | None = None,
        jump_threshold: float = 0.5,
    ) -> VisualizationSnapshot:
        """Build an immutable VisualizationSnapshot from a genome and optional live adapter."""
        topo = analyze_genome_topology(genome, neat_config)

        incoming_counts: dict[int, int] = {
            nid: 0 for nid in topo.input_nodes + topo.hidden_nodes + topo.output_nodes
        }
        outgoing_counts: dict[int, int] = dict(incoming_counts)
        for conn in topo.enabled_connections:
            if conn.out_node in incoming_counts:
                incoming_counts[conn.out_node] += 1
            if conn.in_node in outgoing_counts:
                outgoing_counts[conn.in_node] += 1

        has_runtime = bool(is_live and adapter is not None)
        if has_runtime and adapter is not None:
            runtime_snap = adapter.get_snapshot()
            node_values = dict(runtime_snap.node_values)
            inputs = runtime_snap.inputs
            outputs = runtime_snap.outputs
            out_val = float(outputs[0]) if outputs else 0.0
            decision = "JUMP" if out_val >= jump_threshold else "DO NOTHING"
        else:
            node_values = {}
            inputs = None
            outputs = None
            decision = "INACTIVE"

        nodes: list[NeuronSnapshot] = []
        act_funcs: set[str] = set()
        agg_funcs: set[str] = set()

        for nid in topo.input_nodes:
            val = node_values.get(nid) if has_runtime else None
            nodes.append(
                NeuronSnapshot(
                    node_id=nid,
                    role="input",
                    layer=topo.node_layers.get(nid, 0),
                    bias=0.0,
                    response=1.0,
                    activation_name="identity",
                    aggregation_name="none",
                    value=val,
                    incoming_count=incoming_counts.get(nid, 0),
                    outgoing_count=outgoing_counts.get(nid, 0),
                )
            )

        for role, id_list in (("hidden", topo.hidden_nodes), ("output", topo.output_nodes)):
            for nid in id_list:
                ng = genome.nodes.get(nid)
                act_name = str(ng.activation) if ng else str(neat_config.genome_config.activation_default)
                agg_name = str(ng.aggregation) if ng else str(neat_config.genome_config.aggregation_default)
                act_funcs.add(act_name)
                agg_funcs.add(agg_name)
                val = node_values.get(nid) if has_runtime else None
                nodes.append(
                    NeuronSnapshot(
                        node_id=nid,
                        role=role,
                        layer=topo.node_layers.get(nid, 1),
                        bias=float(ng.bias) if ng else 0.0,
                        response=float(ng.response) if ng else 1.0,
                        activation_name=act_name,
                        aggregation_name=agg_name,
                        value=val,
                        incoming_count=incoming_counts.get(nid, 0),
                        outgoing_count=outgoing_counts.get(nid, 0),
                    )
                )

        node_map = {n.node_id: n for n in nodes}
        return VisualizationSnapshot(
            genome_id=int(genome_id),
            generation=generation,
            source_label=source_label,
            is_live=has_runtime,
            step=step if has_runtime else None,
            input_nodes=topo.input_nodes,
            hidden_nodes=topo.hidden_nodes,
            output_nodes=topo.output_nodes,
            layers=topo.layers,
            execution_order=topo.execution_order,
            network_depth=topo.network_depth,
            nodes=tuple(nodes),
            node_map=node_map,
            connections=topo.connections,
            enabled_connections=topo.enabled_connections,
            disabled_connections=topo.disabled_connections,
            activation_functions=tuple(sorted(act_funcs)),
            aggregation_functions=tuple(sorted(agg_funcs)),
            inputs=inputs,
            outputs=outputs,
            node_values=node_values,
            jump_threshold=float(jump_threshold),
            decision=decision,
        )
