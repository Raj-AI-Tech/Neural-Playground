"""Dependency-aware automatic network layout engine with topology caching."""

from __future__ import annotations

from dataclasses import dataclass

import pygame

from visualization.network_snapshot import VisualizationSnapshot


@dataclass(frozen=True)
class NetworkLayout:
    """Cached 2D world positions and bounding box for a network topology."""

    topology_signature: tuple
    positions: dict[int, tuple[float, float]]
    bounds: pygame.Rect
    layer_x: tuple[float, ...]


class NetworkLayoutEngine:
    """Computes clean left-to-right layered node coordinates and caches unchanged topologies."""

    def __init__(
        self,
        layer_spacing: float = 210.0,
        min_node_spacing: float = 76.0,
        padding: float = 80.0,
    ) -> None:
        self.layer_spacing = float(layer_spacing)
        self.min_node_spacing = float(min_node_spacing)
        self.padding = float(padding)
        self._cached_layout: NetworkLayout | None = None

    @staticmethod
    def compute_signature(snapshot: VisualizationSnapshot) -> tuple:
        return (
            snapshot.layers,
            tuple((c.in_node, c.out_node, c.enabled) for c in snapshot.connections),
        )

    def get_layout(self, snapshot: VisualizationSnapshot) -> NetworkLayout:
        """Return cached NetworkLayout if topology is unchanged, else recompute."""
        sig = self.compute_signature(snapshot)
        if self._cached_layout is not None and self._cached_layout.topology_signature == sig:
            return self._cached_layout

        layers = snapshot.layers
        num_layers = max(1, len(layers))
        effective_layer_spacing = self.layer_spacing
        if num_layers == 2:
            # Give direct input->output networks generous horizontal span
            effective_layer_spacing = max(self.layer_spacing, 380.0)
        elif num_layers == 3:
            effective_layer_spacing = max(self.layer_spacing, 250.0)

        max_layer_len = max((len(layer) for layer in layers), default=1)
        total_height = max(320.0, (max_layer_len - 1) * self.min_node_spacing)

        positions: dict[int, tuple[float, float]] = {}
        layer_x_list: list[float] = []

        # Build predecessor lookup for barycenter vertical ordering of hidden layers
        preds: dict[int, list[int]] = {}
        for conn in snapshot.enabled_connections:
            preds.setdefault(conn.out_node, []).append(conn.in_node)

        for layer_idx, layer_nodes in enumerate(layers):
            x = self.padding + layer_idx * effective_layer_spacing
            layer_x_list.append(x)

            # Order hidden layers by average predecessor Y to reduce edge crossings
            if 0 < layer_idx < num_layers - 1 and len(layer_nodes) > 1:
                def barycenter(nid: int) -> tuple[float, int]:
                    p_ys = [positions[p][1] for p in preds.get(nid, ()) if p in positions]
                    return (sum(p_ys) / len(p_ys) if p_ys else total_height * 0.5, nid)

                ordered_nodes = sorted(layer_nodes, key=barycenter)
            else:
                ordered_nodes = list(layer_nodes)

            count = len(ordered_nodes)
            if count == 1:
                positions[ordered_nodes[0]] = (x, self.padding + total_height * 0.5)
            else:
                span = max(total_height, (count - 1) * self.min_node_spacing)
                start_y = self.padding + (total_height - span) * 0.5
                step_y = span / (count - 1)
                for idx, nid in enumerate(ordered_nodes):
                    positions[nid] = (x, start_y + idx * step_y)

        if positions:
            xs = [p[0] for p in positions.values()]
            ys = [p[1] for p in positions.values()]
            min_x = int(min(xs) - self.padding)
            max_x = int(max(xs) + self.padding)
            min_y = int(min(ys) - self.padding)
            max_y = int(max(ys) + self.padding)
            bounds = pygame.Rect(min_x, min_y, max(120, max_x - min_x), max(120, max_y - min_y))
        else:
            bounds = pygame.Rect(0, 0, 400, 300)

        layout = NetworkLayout(
            topology_signature=sig,
            positions=positions,
            bounds=bounds,
            layer_x=tuple(layer_x_list),
        )
        self._cached_layout = layout
        return layout
