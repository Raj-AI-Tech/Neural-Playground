"""Tests for NEAT FeedForwardNetwork adapter and Phase 3 inspection snapshots."""

from __future__ import annotations

import math
from pathlib import Path

import neat
import pytest

from ai.network_adapter import NetworkAdapter
from ai.training_config import load_and_validate_neat_config


def _make_sample_genome_and_config(with_hidden: bool = False):
    cfg_path = Path(__file__).resolve().parent.parent / "config" / "neat_config.txt"
    config = load_and_validate_neat_config(cfg_path)
    config.genome_config.innovation_tracker = neat.InnovationTracker()
    genome = neat.DefaultGenome(1)
    genome.configure_new(config.genome_config)
    if with_hidden:
        # Trigger structural node mutation cleanly so a hidden node exists
        for _ in range(10):
            genome.mutate_add_node(config.genome_config)
            if len(genome.nodes) > 1:
                break
    return genome, config


def test_network_accepts_five_inputs_and_returns_finite_output() -> None:
    genome, config = _make_sample_genome_and_config(with_hidden=False)
    adapter = NetworkAdapter(genome_id=1, genome=genome, neat_config=config)

    obs = [0.45, -0.2, 0.35, -0.15, 0.18]
    out = adapter.activate(obs)

    assert len(out) == 1
    assert math.isfinite(out[0])
    assert 0.0 <= out[0] <= 1.0  # sigmoid/tanh bounded


def test_network_rejects_bad_input_count_and_non_finite_values() -> None:
    genome, config = _make_sample_genome_and_config()
    adapter = NetworkAdapter(genome_id=1, genome=genome, neat_config=config)

    with pytest.raises(ValueError, match="expected 5"):
        adapter.activate([0.1, 0.2, 0.3])

    with pytest.raises(ValueError, match="Non-finite observation"):
        adapter.activate([0.1, float("nan"), 0.2, 0.3, 0.4])

    with pytest.raises(ValueError, match="Non-finite observation"):
        adapter.activate([0.1, 0.2, float("inf"), 0.3, 0.4])


def test_network_snapshot_exposes_topology_weights_and_hidden_activations() -> None:
    genome, config = _make_sample_genome_and_config(with_hidden=True)
    adapter = NetworkAdapter(genome_id=99, genome=genome, neat_config=config)

    obs = [0.5, 0.1, 0.4, -0.1, 0.2]
    outputs = adapter.activate(obs)
    snap = adapter.get_snapshot()

    assert snap.genome_id == 99
    assert len(snap.input_nodes) == 5
    assert len(snap.output_nodes) == 1
    assert len(snap.hidden_nodes) >= 1
    assert snap.inputs == tuple(obs)
    assert snap.outputs == tuple(outputs)
    assert len(snap.enabled_connections) >= 1

    # Verify snapshot node_values match actual network activations
    for nid in snap.input_nodes + snap.hidden_nodes + snap.output_nodes:
        assert nid in snap.node_values
        assert math.isfinite(snap.node_values[nid])
    assert snap.node_values[snap.output_nodes[0]] == pytest.approx(outputs[0])
