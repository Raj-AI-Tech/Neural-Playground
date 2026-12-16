"""Comprehensive mathematical, computational, storage, and UI tests for MODE B DNN Explorer."""

from __future__ import annotations

import math
from pathlib import Path
import time

import numpy as np
import pygame
import pytest

from ai.training_config import TrainingConfig
from core.application import NeuralPlaygroundApp
from dnn import (
    ArchitectureSpec,
    DNNTrainingConfig,
    DNNTrainingManager,
    DeepNeuralNetwork,
    LayerSpec,
    build_preset_architecture,
    compute_loss,
)
from game.game_state import GameState
from storage.dnn_storage import DNNStorageManager
from storage.settings_manager import SettingsManager


def _scalar_reference_forward(
    x: list[float],
    layers: list[tuple[list[list[float]], list[float], str]],
) -> list[float]:
    """Independent pure-Python reference forward propagation (no NumPy) to cross-check DNN."""
    cur = list(x)
    for W, b, act in layers:
        z_vec: list[float] = []
        for out_i in range(len(W)):
            s = b[out_i]
            for in_j in range(len(cur)):
                s += W[out_i][in_j] * cur[in_j]
            z_vec.append(s)

        if act == "relu":
            cur = [max(0.0, z) for z in z_vec]
        elif act == "leaky_relu":
            cur = [z if z > 0.0 else 0.01 * z for z in z_vec]
        elif act == "sigmoid":
            cur = [1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z)))) for z in z_vec]
        elif act == "tanh":
            cur = [math.tanh(z) for z in z_vec]
        elif act == "linear":
            cur = list(z_vec)
        elif act == "gelu":
            c = math.sqrt(2.0 / math.pi)
            cur = [
                0.5 * z * (1.0 + math.tanh(c * (z + 0.044715 * (z ** 3))))
                for z in z_vec
            ]
        elif act == "softmax":
            m = max(z_vec)
            exps = [math.exp(max(-60.0, min(60.0, z - m))) for z in z_vec]
            tot = sum(exps)
            cur = [e / tot for e in exps]
        else:
            raise ValueError(act)
    return cur


def test_default_large_architecture_exact_counts_and_editing() -> None:
    arch = build_preset_architecture("large")
    s = arch.summarize()
    # [8, 32, 64, 64, 32, 16, 4]
    assert s.dimensions == (8, 32, 64, 64, 32, 16, 4)
    assert s.total_layers == 7
    assert s.hidden_layer_count == 5
    assert s.total_neurons == 220
    expected_weights = 8 * 32 + 32 * 64 + 64 * 64 + 64 * 32 + 32 * 16 + 16 * 4
    expected_biases = 32 + 64 + 64 + 32 + 16 + 4
    assert s.weight_count == expected_weights == 9024
    assert s.bias_count == expected_biases == 212
    assert s.trainable_parameters == 9236
    assert s.total_connections == 9024

    # Edit architecture: add a hidden layer, resize layer, remove layer
    arch.add_hidden_layer(neurons=10, activation="tanh")
    assert arch.summarize().hidden_layer_count == 6
    arch.resize_layer(1, 4, relative=True)
    assert arch.layers[0].neurons == 36
    assert arch.remove_hidden_layer(0) is True
    assert arch.summarize().total_layers == 7


def test_forward_propagation_matches_independent_reference_all_activations() -> None:
    arch = ArchitectureSpec(
        name="RefCheck",
        preset_key="custom",
        input_size=3,
        layers=[
            LayerSpec("H1", 4, "relu"),
            LayerSpec("H2", 4, "leaky_relu"),
            LayerSpec("H3", 4, "sigmoid"),
            LayerSpec("H4", 4, "tanh"),
            LayerSpec("H5", 4, "gelu"),
            LayerSpec("H6", 4, "linear"),
            LayerSpec("Out", 3, "softmax", is_output=True),
        ],
        weight_init="xavier",
        bias_init="small_positive",
        seed=99,
    )
    model = DeepNeuralNetwork(arch)
    x = [0.65, -1.25, 0.42]
    trace = model.forward_pass(x)

    ref_layers = [
        (layer.W.tolist(), layer.b.tolist(), layer.activation_name)
        for layer in model.layers
    ]
    ref_out = _scalar_reference_forward(x, ref_layers)
    np.testing.assert_allclose(trace.final_output, np.asarray(ref_out), rtol=1e-11, atol=1e-12)
    assert pytest.approx(float(np.sum(trace.final_output)), abs=1e-9) == 1.0


def test_numerical_stability_extreme_values_and_error_guards() -> None:
    arch = build_preset_architecture("medium")
    model = DeepNeuralNetwork(arch)
    extreme = np.array([1000.0, -1000.0, 500.0, -500.0, 0.0, 250.0, -250.0, 1.0])
    trace = model.forward_pass(extreme)
    assert np.all(np.isfinite(trace.final_output))
    for lt in trace.layer_traces:
        assert np.all(np.isfinite(lt.weighted_sum))
        assert np.all(np.isfinite(lt.activations))

    with pytest.raises(ValueError):
        model.forward_pass([1.0, 2.0])  # Wrong input dimension

    with pytest.raises(ValueError):
        bad = np.zeros(8)
        bad[0] = float("nan")
        model.forward_pass(bad)


@pytest.mark.parametrize(
    "out_act,loss_name",
    [
        ("linear", "mse"),
        ("tanh", "mse"),
        ("sigmoid", "bce"),
        ("softmax", "cce"),
    ],
)
def test_analytical_gradients_match_finite_differences(out_act: str, loss_name: str) -> None:
    arch = ArchitectureSpec(
        name="GradCheck",
        preset_key="custom",
        input_size=3,
        layers=[
            LayerSpec("H1", 4, "gelu"),
            LayerSpec("H2", 3, "leaky_relu"),
            LayerSpec("Out", 3, out_act, is_output=True),
        ],
        weight_init="xavier",
        bias_init="uniform",
        seed=314,
    )
    model = DeepNeuralNetwork(arch)
    rng = np.random.default_rng(123)
    xb = rng.normal(0.0, 0.8, size=(4, 3))
    if loss_name == "cce":
        yb = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=np.float64)
    elif loss_name == "bce":
        yb = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 0], [0, 0, 1]], dtype=np.float64)
    else:
        yb = rng.uniform(-0.8, 0.8, size=(4, 3))

    pred = model.forward_batch(xb, record_cache=True)
    loss_res = compute_loss(loss_name, pred, yb)
    grads = model.backward_pass(loss_res.grad_y_pred)

    eps = 1e-6
    for l_idx, (layer, (dW, db)) in enumerate(zip(model.layers, grads)):
        # Check every weight & bias in the finite-difference verification grid
        for i in range(layer.out_dim):
            for j in range(layer.in_dim):
                orig = float(layer.W[i, j])
                layer.W[i, j] = orig + eps
                lp = compute_loss(loss_name, model.forward_batch(xb, False), yb).value
                layer.W[i, j] = orig - eps
                lm = compute_loss(loss_name, model.forward_batch(xb, False), yb).value
                layer.W[i, j] = orig
                num_grad = (lp - lm) / (2.0 * eps)
                assert abs(float(dW[i, j]) - num_grad) < 1e-5, (
                    f"Layer {l_idx} W[{i},{j}] grad mismatch ({loss_name}/{out_act}): "
                    f"analytic={dW[i, j]}, numeric={num_grad}"
                )

            orig_b = float(layer.b[i])
            layer.b[i] = orig_b + eps
            lp = compute_loss(loss_name, model.forward_batch(xb, False), yb).value
            layer.b[i] = orig_b - eps
            lm = compute_loss(loss_name, model.forward_batch(xb, False), yb).value
            layer.b[i] = orig_b
            num_b = (lp - lm) / (2.0 * eps)
            assert abs(float(db[i]) - num_b) < 1e-5


@pytest.mark.parametrize("opt_name", ["sgd", "sgd_momentum", "adam"])
def test_optimizers_learn_and_record_exact_updates(opt_name: str) -> None:
    arch = ArchitectureSpec(
        name="LearnTest",
        preset_key="custom",
        input_size=4,
        layers=[
            LayerSpec("H1", 16, "tanh"),
            LayerSpec("Out", 2, "softmax", is_output=True),
        ],
        weight_init="xavier",
        seed=55,
    )
    lr = 0.015 if opt_name == "adam" else 0.08
    cfg = DNNTrainingConfig(
        dataset_name="clusters",
        loss_name="cce",
        optimizer_name=opt_name,
        learning_rate=lr,
        batch_size=32,
        epochs=18,
    )
    mgr = DNNTrainingManager(arch, cfg)
    pt0 = mgr.step_one_epoch()
    for _ in range(14):
        pt_last = mgr.step_one_epoch()
    assert pt_last.train_loss < pt0.train_loss

    snap = mgr.get_snapshot()
    assert len(snap.last_updates) == len(mgr.model.layers)
    rec0 = snap.last_updates[0]
    np.testing.assert_allclose(rec0.updated_W, mgr.model.layers[0].W)


def test_dnn_save_load_export_roundtrip(tmp_path: Path) -> None:
    arch = build_preset_architecture("medium")
    mgr = DNNTrainingManager(arch, DNNTrainingConfig(epochs=5))
    mgr.step_one_epoch()
    mgr.step_one_epoch()
    trace_before = mgr.run_sample_forward_pass(sample_index=2)

    storage = DNNStorageManager(tmp_path / "models", tmp_path / "exports")
    saved_path = storage.save_model(mgr, "custom_medium")
    md_path = storage.export_architecture_summary(mgr)
    assert saved_path.exists()
    assert md_path.exists()
    assert "9,024" not in md_path.read_text(encoding="utf-8")  # Must reflect medium counts, not hardcoded large counts!

    mgr2 = DNNTrainingManager(build_preset_architecture("small"))
    info = storage.load_model(mgr2, saved_path)
    assert info.dimensions == arch.summarize().dimensions
    assert info.epochs_trained == 2
    trace_after = mgr2.run_sample_forward_pass(sample_index=2)
    np.testing.assert_allclose(trace_before.final_output, trace_after.final_output, rtol=1e-12, atol=1e-12)


def test_dnn_lab_rendering_stepper_hit_test_and_mode_switching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")

    settings = SettingsManager(tmp_path / "settings.json")
    t_cfg = TrainingConfig(
        checkpoint_dir=tmp_path / "checkpoints",
        champion_dir=tmp_path / "champions",
        history_path=tmp_path / "training_history.json",
    )
    app = NeuralPlaygroundApp(settings_manager=settings, training_config=t_cfg)
    app.scores.path = tmp_path / "scores.json"

    try:
        # Mode A (NEAT) -> Mode B (DEEP NN) switch preserves Mode A and activates Mode B
        app._open_neural_network_lab("live_demo")
        assert app.state_manager.state == GameState.NEURAL_NETWORK_LAB
        neat_snap_before = app.viz_manager._cached_snapshot

        app.neural_network_lab._switch_to_dnn()
        assert app.state_manager.state == GameState.DEEP_NN_LAB

        lab = app.deep_nn_lab
        # Default Large Deep Network (220 neurons, 9024 connections) renders cleanly & fast
        t0 = time.perf_counter()
        for _ in range(10):
            app._update(1.0 / 60.0)
            app._render()
        per_frame_ms = ((time.perf_counter() - t0) / 10.0) * 1000.0
        assert per_frame_ms < 250.0  # Even dummy software blit handles 9k cached edges smoothly

        # Test Forward Stepper progression leaves output math unchanged
        lab._on_run_forward()
        full_out = lab.dnn_manager.get_snapshot().forward_trace.final_output.copy()
        lab.stepper.step_next()
        lab.stepper.show_complete()
        np.testing.assert_allclose(
            lab.stepper.neuron_values_for_full_layer(len(lab.dnn_manager.model.layers)),
            full_out,
        )

        # Test Neuron Selection & Search (#+ / #-) and Connection Hit-Testing
        lab._cycle_neuron(1)
        assert lab.renderer.selected_neuron_id == 1
        layout = lab.renderer.get_layout(lab.dnn_manager.model.summarize())
        assert lab.renderer.hit_test_neuron(
            tuple(int(c) for c in lab.camera.world_to_screen((float(layout.positions[1, 0]), float(layout.positions[1, 1])), lab.CANVAS_RECT)),
            lab.CANVAS_RECT,
            lab.camera,
            layout,
        ) == 1

        # Background DNN training starts, progresses, and stops without freezing UI
        lab.dnn_manager.start_training()
        deadline = time.perf_counter() + 10.0
        while lab.dnn_manager.get_snapshot().epoch < 1 and time.perf_counter() < deadline:
            app._update(1.0 / 60.0)
            app._render()
            time.sleep(0.01)
        assert lab.dnn_manager.get_snapshot().epoch >= 1
        lab.dnn_manager.stop_training()

        # Switch back to Mode A: NEAT network untouched!
        lab.on_switch_neat()
        assert app.state_manager.state == GameState.NEURAL_NETWORK_LAB
        neat_snap_after = app.viz_manager.refresh_snapshot(app.neural_network_lab.CANVAS_RECT)
        if neat_snap_before is not None and neat_snap_after is not None:
            assert neat_snap_before.genome_id == neat_snap_after.genome_id
            assert neat_snap_before.enabled_connection_count == neat_snap_after.enabled_connection_count
    finally:
        app.shutdown()


def test_dnn_buttons_presets_during_playback_and_error_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression test for IndexError crash when changing presets/layers while stepper plays."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")

    settings = SettingsManager(tmp_path / "settings.json")
    t_cfg = TrainingConfig(
        checkpoint_dir=tmp_path / "checkpoints",
        champion_dir=tmp_path / "champions",
        history_path=tmp_path / "training_history.json",
    )
    app = NeuralPlaygroundApp(settings_manager=settings, training_config=t_cfg)
    app.scores.path = tmp_path / "scores.json"

    def _click(pos: tuple[int, int]) -> None:
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pos))
        app._process_frame_events()
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=pos))
        app._process_frame_events()
        app._update(1.0 / 60.0)
        app._render()

    try:
        app.open_deep_nn_lab()
        lab = app.deep_nn_lab
        app._update(1.0 / 60.0)
        app._render()

        # Start forward-pass playback (stepper.playing == True), then switch presets rapidly
        _click(lab.btn_run_fwd.rect.center)
        assert lab.stepper.playing is True
        for preset in ("small", "medium", "large", "very_deep", "custom"):
            lab._select_preset(preset)
            app._update(1.0 / 60.0)
            app._render()
            assert lab.stepper.trace_matches_dimensions(lab.dnn_manager.model.summarize().dimensions)

        # Verify CENTER selects Neuron #0 cleanly even when nothing was selected
        lab.renderer.selected_neuron_id = None
        _click(lab.btn_center.rect.center)
        assert lab.renderer.selected_neuron_id == 0

        # Verify SPACE key reaches DeepNeuralNetworkLabScreen instead of being swallowed
        lab.stepper.replay()
        before_stage = lab.stepper.current_stage
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE, repeat=False))
        app._process_frame_events()
        assert lab.stepper.current_stage == before_stage + 1

        # Verify corrupted file load / missing file never crashes app
        _click(lab.btn_ltab_files.rect.center)
        bad_file = lab.storage.models_dir / "corrupt.json"
        bad_file.write_text("{not valid json", encoding="utf-8")
        lab._safe_action(lambda: lab.storage.load_model(lab.dnn_manager, bad_file))()
        assert "Error:" in lab._notice
    finally:
        app.shutdown()
