"""NEAT-Python network adapter with read-only topology and activation inspection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import neat


@dataclass(frozen=True)
class ConnectionInfo:
    """Read-only description of a single genome connection."""

    in_node: int
    out_node: int
    weight: float
    enabled: bool


@dataclass(frozen=True)
class NodeInfo:
    """Read-only description and live activation value of a network node."""

    node_id: int
    role: str  # "input", "hidden", or "output"
    activation_name: str
    aggregation_name: str
    bias: float
    response: float
    value: float


@dataclass(frozen=True)
class NetworkSnapshot:
    """Complete immutable snapshot of network topology and activations for Phase 3 visualizers."""

    genome_id: int
    input_nodes: tuple[int, ...]
    hidden_nodes: tuple[int, ...]
    output_nodes: tuple[int, ...]
    connections: tuple[ConnectionInfo, ...]
    enabled_connections: tuple[ConnectionInfo, ...]
    nodes: tuple[NodeInfo, ...]
    node_values: dict[int, float]
    inputs: tuple[float, ...]
    outputs: tuple[float, ...]


class NetworkAdapter:
    """Wraps a NEAT FeedForwardNetwork without altering topology, weights, or semantics.

    Captures genuine input, hidden, and output neuron activations from every forward pass
    so future visualization layers can inspect live brain activity without coupling to NEAT.
    """

    def __init__(
        self,
        genome_id: int,
        genome: neat.DefaultGenome,
        neat_config: neat.Config,
    ) -> None:
        self.genome_id = int(genome_id)
        self.genome = genome
        self.neat_config = neat_config
        self.net = neat.nn.FeedForwardNetwork.create(genome, neat_config)

        self.input_nodes: tuple[int, ...] = tuple(self.net.input_nodes)
        self.output_nodes: tuple[int, ...] = tuple(self.net.output_nodes)
        input_set = set(self.input_nodes)
        output_set = set(self.output_nodes)

        # Preserve exact topological evaluation order for active hidden nodes,
        # plus any inactive hidden nodes present in the genome.
        eval_hidden = [
            node_id
            for (node_id, *_rest) in self.net.node_evals
            if node_id not in input_set and node_id not in output_set
        ]
        all_hidden = set(eval_hidden) | {
            nid for nid in genome.nodes.keys() if nid not in input_set and nid not in output_set
        }
        remaining_hidden = sorted(all_hidden - set(eval_hidden))
        self.hidden_nodes: tuple[int, ...] = tuple(eval_hidden + remaining_hidden)

        self._connections: tuple[ConnectionInfo, ...] = tuple(
            ConnectionInfo(
                in_node=int(cg.key[0]),
                out_node=int(cg.key[1]),
                weight=float(cg.weight),
                enabled=bool(cg.enabled),
            )
            for cg in sorted(genome.connections.values(), key=lambda c: c.key)
        )
        self._enabled_connections: tuple[ConnectionInfo, ...] = tuple(
            c for c in self._connections if c.enabled
        )

        self.last_inputs: tuple[float, ...] = tuple(0.0 for _ in self.input_nodes)
        self.last_outputs: tuple[float, ...] = tuple(0.0 for _ in self.output_nodes)
        self._last_values: dict[int, float] = {k: 0.0 for k in self.input_nodes + self.output_nodes}
        for nid in self.hidden_nodes:
            self._last_values.setdefault(nid, 0.0)

    def activate(self, observation: Sequence[float]) -> list[float]:
        """Validate observation vector, run FeedForwardNetwork.activate, and validate outputs."""
        expected = len(self.input_nodes)
        if len(observation) != expected:
            raise ValueError(
                f"Observation length mismatch for genome {self.genome_id}: "
                f"expected {expected}, got {len(observation)}."
            )

        clean_inputs: list[float] = []
        for idx, raw in enumerate(observation):
            val = float(raw)
            if not math.isfinite(val):
                raise ValueError(
                    f"Non-finite observation at index {idx} for genome {self.genome_id}: {raw!r}."
                )
            clean_inputs.append(val)

        raw_outputs = self.net.activate(clean_inputs)
        clean_outputs: list[float] = []
        for idx, raw_out in enumerate(raw_outputs):
            val = float(raw_out)
            if not math.isfinite(val):
                raise ValueError(
                    f"Non-finite network output at index {idx} for genome {self.genome_id}: {raw_out!r}."
                )
            clean_outputs.append(val)

        self.last_inputs = tuple(clean_inputs)
        self.last_outputs = tuple(clean_outputs)
        self._last_values = {
            int(k): (float(v) if math.isfinite(float(v)) else 0.0)
            for k, v in self.net.values.items()
        }
        for nid in self.hidden_nodes:
            self._last_values.setdefault(nid, 0.0)
        return clean_outputs

    def get_snapshot(self) -> NetworkSnapshot:
        """Return a read-only topology and activation snapshot for UI or Phase 3 visualizers."""
        nodes: list[NodeInfo] = []
        for nid in self.input_nodes:
            nodes.append(
                NodeInfo(
                    node_id=nid,
                    role="input",
                    activation_name="identity",
                    aggregation_name="none",
                    bias=0.0,
                    response=1.0,
                    value=self._last_values.get(nid, 0.0),
                )
            )
        for role, id_group in (("hidden", self.hidden_nodes), ("output", self.output_nodes)):
            for nid in id_group:
                ng = self.genome.nodes.get(nid)
                nodes.append(
                    NodeInfo(
                        node_id=nid,
                        role=role,
                        activation_name=str(ng.activation) if ng else "sigmoid",
                        aggregation_name=str(ng.aggregation) if ng else "sum",
                        bias=float(ng.bias) if ng else 0.0,
                        response=float(ng.response) if ng else 1.0,
                        value=self._last_values.get(nid, 0.0),
                    )
                )

        return NetworkSnapshot(
            genome_id=self.genome_id,
            input_nodes=self.input_nodes,
            hidden_nodes=self.hidden_nodes,
            output_nodes=self.output_nodes,
            connections=self._connections,
            enabled_connections=self._enabled_connections,
            nodes=tuple(nodes),
            node_values=dict(self._last_values),
            inputs=self.last_inputs,
            outputs=self.last_outputs,
        )
