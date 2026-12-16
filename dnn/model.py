"""Vectorized NumPy DenseLayer and DeepNeuralNetwork with exact forward/backward tracing."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np

from dnn.activations import get_activation_spec, softmax_vjp
from dnn.architecture import ArchitectureSpec, ArchitectureSummary, LayerSpec


@dataclass(frozen=True)
class LayerStats:
    """Exact runtime parameter statistics for one dense layer."""

    layer_index: int
    name: str
    activation: str
    weight_shape: tuple[int, int]
    bias_shape: tuple[int, ...]
    weight_min: float
    weight_max: float
    weight_mean: float
    weight_std: float
    param_count: int


@dataclass(frozen=True)
class LayerForwardTrace:
    """Immutable intermediate computation tensors recorded for one layer during forward_pass."""

    layer_index: int  # 0-based index among dense layers (1-based among full network layers)
    name: str
    activation: str
    inputs: np.ndarray  # shape: (in_dim,)
    weights: np.ndarray  # shape: (out_dim, in_dim)
    biases: np.ndarray  # shape: (out_dim,)
    weighted_sum: np.ndarray  # z = W @ x + b, shape: (out_dim,)
    activations: np.ndarray  # a = f(z), shape: (out_dim,)


@dataclass(frozen=True)
class ForwardTrace:
    """Complete immutable trace of one forward pass through the entire network."""

    input_values: np.ndarray  # shape: (input_dim,)
    layer_traces: tuple[LayerForwardTrace, ...]
    execution_order: tuple[int, ...]
    final_output: np.ndarray  # shape: (output_dim,)
    duration_ms: float
    step_id: int


def _init_weights(
    rng: np.random.Generator,
    in_dim: int,
    out_dim: int,
    mode: str,
) -> np.ndarray:
    if mode == "he":
        std = float(np.sqrt(2.0 / max(1, in_dim)))
        return rng.normal(0.0, std, size=(out_dim, in_dim)).astype(np.float64)
    if mode == "xavier":
        limit = float(np.sqrt(6.0 / max(1, in_dim + out_dim)))
        return rng.uniform(-limit, limit, size=(out_dim, in_dim)).astype(np.float64)
    if mode == "uniform":
        return rng.uniform(-0.35, 0.35, size=(out_dim, in_dim)).astype(np.float64)
    # "normal"
    return rng.normal(0.0, 0.2, size=(out_dim, in_dim)).astype(np.float64)


def _init_biases(rng: np.random.Generator, out_dim: int, mode: str) -> np.ndarray:
    if mode == "small_positive":
        return np.full((out_dim,), 0.05, dtype=np.float64)
    if mode == "uniform":
        return rng.uniform(-0.1, 0.1, size=(out_dim,)).astype(np.float64)
    return np.zeros((out_dim,), dtype=np.float64)


class DenseLayer:
    """Single fully connected layer computing z = W @ x + b and a = activation(z)."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        spec: LayerSpec,
        weight_init: str = "he",
        bias_init: str = "zeros",
        rng: np.random.Generator | None = None,
    ) -> None:
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.spec = spec
        gen = rng or np.random.default_rng()

        self.W: np.ndarray = _init_weights(gen, self.in_dim, self.out_dim, weight_init)
        self.b: np.ndarray = _init_biases(gen, self.out_dim, bias_init)

        # Cached batch tensors for backpropagation
        self._cache_x: np.ndarray | None = None
        self._cache_z: np.ndarray | None = None
        self._cache_a: np.ndarray | None = None

    @property
    def activation_name(self) -> str:
        return self.spec.activation

    def forward_batch(self, x: np.ndarray, record_cache: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Compute batched z = x @ W.T + b and a = activation(z). Expects shape (B, in_dim)."""
        act_spec = get_activation_spec(self.spec.activation)
        z = x @ self.W.T + self.b
        a = act_spec.forward(z)
        if record_cache:
            self._cache_x = x
            self._cache_z = z
            self._cache_a = a
        return z, a

    def backward_batch(self, grad_a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute exact gradients (grad_x, grad_W, grad_b) from upstream dL/da."""
        if self._cache_x is None or self._cache_z is None or self._cache_a is None:
            raise RuntimeError("backward_batch called before forward_batch.")
        x = self._cache_x
        z = self._cache_z
        a = self._cache_a

        if self.spec.activation == "softmax":
            grad_z = softmax_vjp(a, grad_a)
        else:
            act_spec = get_activation_spec(self.spec.activation)
            grad_z = grad_a * act_spec.derivative(z, a)

        grad_W = grad_z.T @ x
        grad_b = np.sum(grad_z, axis=0)
        grad_x = grad_z @ self.W
        return grad_x, grad_W, grad_b

    def get_stats(self, layer_index: int) -> LayerStats:
        return LayerStats(
            layer_index=layer_index,
            name=self.spec.name,
            activation=self.spec.activation,
            weight_shape=(int(self.W.shape[0]), int(self.W.shape[1])),
            bias_shape=(int(self.b.shape[0]),),
            weight_min=float(np.min(self.W)),
            weight_max=float(np.max(self.W)),
            weight_mean=float(np.mean(self.W)),
            weight_std=float(np.std(self.W)),
            param_count=int(self.W.size + self.b.size),
        )


class DeepNeuralNetwork:
    """NumPy-backed multi-layer feed-forward network with exact tracing and backprop."""

    def __init__(self, architecture: ArchitectureSpec) -> None:
        self.architecture = architecture.clone()
        self.architecture.validate()
        self._rng = np.random.default_rng(self.architecture.seed)
        self.layers: list[DenseLayer] = []
        self._forward_counter: int = 0

        in_dim = self.architecture.input_size
        for layer_spec in self.architecture.layers:
            dense = DenseLayer(
                in_dim=in_dim,
                out_dim=layer_spec.neurons,
                spec=layer_spec,
                weight_init=self.architecture.weight_init,
                bias_init=self.architecture.bias_init,
                rng=self._rng,
            )
            self.layers.append(dense)
            in_dim = layer_spec.neurons

        # Precompute exact global neuron indexing (layer_idx, local_idx) -> global_id
        self.layer_offsets: tuple[int, ...] = self._compute_layer_offsets()
        self.total_neurons: int = sum(self.summarize().dimensions)

    def _compute_layer_offsets(self) -> tuple[int, ...]:
        dims = self.summarize().dimensions
        offsets: list[int] = []
        cursor = 0
        for d in dims:
            offsets.append(cursor)
            cursor += d
        return tuple(offsets)

    def neuron_id_for(self, full_layer_idx: int, local_idx: int) -> int:
        return self.layer_offsets[full_layer_idx] + local_idx

    def locate_neuron(self, neuron_id: int) -> tuple[int, int]:
        """Return (full_layer_idx, local_idx) for a global neuron_id."""
        dims = self.summarize().dimensions
        if neuron_id < 0 or neuron_id >= self.total_neurons:
            raise IndexError(f"Neuron ID {neuron_id} out of range [0, {self.total_neurons - 1}].")
        for l_idx, (off, dim) in enumerate(zip(self.layer_offsets, dims)):
            if off <= neuron_id < off + dim:
                return l_idx, neuron_id - off
        raise IndexError(f"Neuron ID {neuron_id} could not be mapped.")

    def summarize(self) -> ArchitectureSummary:
        return self.architecture.summarize()

    def forward_batch(self, x: np.ndarray, record_cache: bool = True) -> np.ndarray:
        """Vectorized batch forward pass returning output array of shape (B, out_dim)."""
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        if arr.shape[1] != self.architecture.input_size:
            raise ValueError(
                f"Expected input dimension {self.architecture.input_size}, got {arr.shape[1]}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Non-finite value in network input batch.")

        cur = arr
        for layer in self.layers:
            _, cur = layer.forward_batch(cur, record_cache=record_cache)
        return cur

    def forward_pass(self, x: np.ndarray | list[float] | tuple[float, ...]) -> ForwardTrace:
        """Run a single-sample forward pass and return complete immutable intermediate trace."""
        vec = np.asarray(x, dtype=np.float64).reshape(-1)
        if vec.shape[0] != self.architecture.input_size:
            raise ValueError(
                f"Expected {self.architecture.input_size} inputs, got {vec.shape[0]}."
            )
        if not np.all(np.isfinite(vec)):
            raise ValueError("Non-finite value detected in input vector.")

        t0 = time.perf_counter()
        cur = vec[np.newaxis, :]
        traces: list[LayerForwardTrace] = []
        for idx, layer in enumerate(self.layers):
            prev_vec = cur[0].copy()
            z_b, a_b = layer.forward_batch(cur, record_cache=True)
            traces.append(
                LayerForwardTrace(
                    layer_index=idx,
                    name=layer.spec.name,
                    activation=layer.activation_name,
                    inputs=prev_vec,
                    weights=layer.W.copy(),
                    biases=layer.b.copy(),
                    weighted_sum=z_b[0].copy(),
                    activations=a_b[0].copy(),
                )
            )
            cur = a_b
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._forward_counter += 1

        return ForwardTrace(
            input_values=vec.copy(),
            layer_traces=tuple(traces),
            execution_order=tuple(range(len(self.layers))),
            final_output=cur[0].copy(),
            duration_ms=elapsed_ms,
            step_id=self._forward_counter,
        )

    def backward_pass(self, grad_output: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """Compute exact parameter gradients [(dW_0, db_0), ..., (dW_L, db_L)]."""
        grad = np.asarray(grad_output, dtype=np.float64)
        if grad.ndim == 1:
            grad = grad[np.newaxis, :]
        layer_grads: list[tuple[np.ndarray, np.ndarray]] = []
        cur_grad = grad
        for layer in reversed(self.layers):
            cur_grad, dW, db = layer.backward_batch(cur_grad)
            layer_grads.append((dW, db))
        layer_grads.reverse()
        return layer_grads

    def all_layer_stats(self) -> tuple[LayerStats, ...]:
        return tuple(layer.get_stats(idx) for idx, layer in enumerate(self.layers))

    def to_weights_dict(self) -> list[dict[str, Any]]:
        return [
            {
                "name": layer.spec.name,
                "W": layer.W.tolist(),
                "b": layer.b.tolist(),
            }
            for layer in self.layers
        ]

    def load_weights_dict(self, weights_list: list[dict[str, Any]]) -> None:
        if len(weights_list) != len(self.layers):
            raise ValueError(
                f"Layer count mismatch: expected {len(self.layers)}, got {len(weights_list)}."
            )
        for idx, (layer, item) in enumerate(zip(self.layers, weights_list)):
            w_arr = np.asarray(item["W"], dtype=np.float64)
            b_arr = np.asarray(item["b"], dtype=np.float64)
            if w_arr.shape != layer.W.shape or b_arr.shape != layer.b.shape:
                raise ValueError(
                    f"Shape mismatch in layer {idx}: expected W={layer.W.shape}, b={layer.b.shape}; "
                    f"got W={w_arr.shape}, b={b_arr.shape}."
                )
            if not (np.all(np.isfinite(w_arr)) and np.all(np.isfinite(b_arr))):
                raise ValueError(f"Non-finite weights loaded in layer {idx}.")
            layer.W = w_arr
            layer.b = b_arr
