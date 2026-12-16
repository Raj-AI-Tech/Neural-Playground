"""Vectorized NumPy activation functions and exact analytical derivatives for DNN layers."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np

SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
GELU_COEFF = 0.044715


@dataclass(frozen=True)
class ActivationSpec:
    """Pairs an activation function name with forward and derivative callables."""

    name: str
    display_name: str
    forward: Callable[[np.ndarray], np.ndarray]
    derivative: Callable[[np.ndarray, np.ndarray], np.ndarray]


def _relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, z)


def _relu_deriv(z: np.ndarray, a: np.ndarray) -> np.ndarray:
    return (z > 0.0).astype(np.float64)


def _leaky_relu(z: np.ndarray, alpha: float = 0.01) -> np.ndarray:
    return np.where(z > 0.0, z, alpha * z)


def _leaky_relu_deriv(z: np.ndarray, a: np.ndarray, alpha: float = 0.01) -> np.ndarray:
    return np.where(z > 0.0, 1.0, alpha).astype(np.float64)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-zc))


def _sigmoid_deriv(z: np.ndarray, a: np.ndarray) -> np.ndarray:
    return a * (1.0 - a)


def _tanh(z: np.ndarray) -> np.ndarray:
    return np.tanh(z)


def _tanh_deriv(z: np.ndarray, a: np.ndarray) -> np.ndarray:
    return 1.0 - a * a


def _linear(z: np.ndarray) -> np.ndarray:
    return z.astype(np.float64, copy=True)


def _linear_deriv(z: np.ndarray, a: np.ndarray) -> np.ndarray:
    return np.ones_like(z, dtype=np.float64)


def _gelu(z: np.ndarray) -> np.ndarray:
    """Hendrycks & Gimpel (2016) Gaussian Error Linear Unit (tanh approximation)."""
    zc = np.clip(z, -20.0, 20.0)
    inner = SQRT_2_OVER_PI * (zc + GELU_COEFF * (zc ** 3))
    return 0.5 * z * (1.0 + np.tanh(inner))


def _gelu_deriv(z: np.ndarray, a: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -20.0, 20.0)
    inner = SQRT_2_OVER_PI * (zc + GELU_COEFF * (zc ** 3))
    t = np.tanh(inner)
    sech2 = 1.0 - t * t
    d_inner = SQRT_2_OVER_PI * (1.0 + 3.0 * GELU_COEFF * (zc ** 2))
    return 0.5 * (1.0 + t) + 0.5 * z * sech2 * d_inner


def _softmax(z: np.ndarray) -> np.ndarray:
    """Numerically stable softmax along last axis."""
    shifted = z - np.max(z, axis=-1, keepdims=True)
    exps = np.exp(np.clip(shifted, -60.0, 60.0))
    sums = np.sum(exps, axis=-1, keepdims=True)
    return exps / np.maximum(sums, 1e-12)


def _softmax_deriv_placeholder(z: np.ndarray, a: np.ndarray) -> np.ndarray:
    # Full Jacobian VJP handled cleanly when propagating upstream gradient dL/da;
    # for diagonal sensitivity display returns a*(1-a).
    return a * (1.0 - a)


def softmax_vjp(a: np.ndarray, grad_a: np.ndarray) -> np.ndarray:
    """Exact Vector-Jacobian Product dL/dz = a * (dL/da - sum(dL/da * a))."""
    dot = np.sum(grad_a * a, axis=-1, keepdims=True)
    return a * (grad_a - dot)


ACTIVATION_REGISTRY: dict[str, ActivationSpec] = {
    "relu": ActivationSpec("relu", "ReLU", _relu, _relu_deriv),
    "leaky_relu": ActivationSpec("leaky_relu", "Leaky ReLU", _leaky_relu, _leaky_relu_deriv),
    "sigmoid": ActivationSpec("sigmoid", "Sigmoid", _sigmoid, _sigmoid_deriv),
    "tanh": ActivationSpec("tanh", "Tanh", _tanh, _tanh_deriv),
    "softmax": ActivationSpec("softmax", "Softmax", _softmax, _softmax_deriv_placeholder),
    "linear": ActivationSpec("linear", "Linear", _linear, _linear_deriv),
    "gelu": ActivationSpec("gelu", "GELU", _gelu, _gelu_deriv),
}

SUPPORTED_ACTIVATIONS: tuple[str, ...] = tuple(ACTIVATION_REGISTRY.keys())


def get_activation_spec(name: str) -> ActivationSpec:
    key = name.strip().lower().replace(" ", "_")
    if key not in ACTIVATION_REGISTRY:
        raise ValueError(
            f"Unsupported activation {name!r}. Valid options: {', '.join(SUPPORTED_ACTIVATIONS)}."
        )
    return ACTIVATION_REGISTRY[key]
