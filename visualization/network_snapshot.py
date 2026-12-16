"""Immutable network snapshot models separating AI evaluation from visualization."""

from __future__ import annotations

from dataclasses import dataclass

from ai.network_adapter import ConnectionInfo


@dataclass(frozen=True)
class NeuronSnapshot:
    """Immutable descriptor and optional runtime activation for one neuron."""

    node_id: int
    role: str  # "input", "hidden", or "output"
    layer: int
    bias: float
    response: float
    activation_name: str
    aggregation_name: str
    value: float | None  # None when inspecting an inactive/unevaluated network
    incoming_count: int
    outgoing_count: int


@dataclass(frozen=True)
class VisualizationSnapshot:
    """Complete immutable snapshot consumed by the Neural Network Lab renderer."""

    genome_id: int
    generation: int | None
    source_label: str
    is_live: bool
    step: int | None

    input_nodes: tuple[int, ...]
    hidden_nodes: tuple[int, ...]
    output_nodes: tuple[int, ...]
    layers: tuple[tuple[int, ...], ...]
    execution_order: tuple[int, ...]
    network_depth: int

    nodes: tuple[NeuronSnapshot, ...]
    node_map: dict[int, NeuronSnapshot]
    connections: tuple[ConnectionInfo, ...]
    enabled_connections: tuple[ConnectionInfo, ...]
    disabled_connections: tuple[ConnectionInfo, ...]

    activation_functions: tuple[str, ...]
    aggregation_functions: tuple[str, ...]

    inputs: tuple[float, ...] | None
    outputs: tuple[float, ...] | None
    node_values: dict[int, float]
    jump_threshold: float
    decision: str | None

    @property
    def total_neurons(self) -> int:
        return len(self.nodes)

    @property
    def enabled_connection_count(self) -> int:
        return len(self.enabled_connections)

    @property
    def disabled_connection_count(self) -> int:
        return len(self.disabled_connections)
