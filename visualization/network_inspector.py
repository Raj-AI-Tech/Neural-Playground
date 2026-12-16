"""Query utilities for inspecting neurons, connections, and complexity metrics."""

from __future__ import annotations

from ai.network_adapter import ConnectionInfo
from visualization.network_snapshot import NeuronSnapshot, VisualizationSnapshot


class NetworkInspector:
    """Read-only query interface over VisualizationSnapshot for inspector panels."""

    @staticmethod
    def get_incoming_connections(
        snapshot: VisualizationSnapshot,
        node_id: int,
        include_disabled: bool = False,
    ) -> list[ConnectionInfo]:
        pool = snapshot.connections if include_disabled else snapshot.enabled_connections
        return [c for c in pool if c.out_node == node_id]

    @staticmethod
    def get_outgoing_connections(
        snapshot: VisualizationSnapshot,
        node_id: int,
        include_disabled: bool = False,
    ) -> list[ConnectionInfo]:
        pool = snapshot.connections if include_disabled else snapshot.enabled_connections
        return [c for c in pool if c.in_node == node_id]

    @staticmethod
    def find_connection(
        snapshot: VisualizationSnapshot,
        in_node: int,
        out_node: int,
    ) -> ConnectionInfo | None:
        for c in snapshot.connections:
            if c.in_node == in_node and c.out_node == out_node:
                return c
        return None

    @staticmethod
    def get_neuron(snapshot: VisualizationSnapshot, node_id: int) -> NeuronSnapshot | None:
        return snapshot.node_map.get(node_id)

    @staticmethod
    def compute_complexity_stats(snapshot: VisualizationSnapshot) -> dict[str, float | int]:
        enabled = snapshot.enabled_connections
        mean_abs_weight = (
            sum(abs(c.weight) for c in enabled) / len(enabled) if enabled else 0.0
        )
        max_abs_weight = max((abs(c.weight) for c in enabled), default=0.0)
        return {
            "total_neurons": snapshot.total_neurons,
            "input_neurons": len(snapshot.input_nodes),
            "hidden_neurons": len(snapshot.hidden_nodes),
            "output_neurons": len(snapshot.output_nodes),
            "enabled_connections": snapshot.enabled_connection_count,
            "disabled_connections": snapshot.disabled_connection_count,
            "network_depth": snapshot.network_depth,
            "mean_abs_weight": mean_abs_weight,
            "max_abs_weight": max_abs_weight,
        }
