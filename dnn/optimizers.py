"""Gradient-based optimizers (SGD, SGD+Momentum, Adam) with parameter-diff inspection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

SUPPORTED_OPTIMIZERS: tuple[str, ...] = ("adam", "sgd_momentum", "sgd")


@dataclass(frozen=True)
class LayerUpdateRecord:
    """Captures exact parameter updates for one dense layer during the latest optimizer step."""

    layer_index: int
    prev_W: np.ndarray
    grad_W: np.ndarray
    updated_W: np.ndarray
    prev_b: np.ndarray
    grad_b: np.ndarray
    updated_b: np.ndarray
    learning_rate: float


class BaseOptimizer:
    """Base optimizer tracking update records for real backpropagation inspection."""

    name: str = "base"

    def __init__(self, learning_rate: float = 0.01) -> None:
        self.learning_rate = float(learning_rate)
        self.step_count: int = 0
        self.last_updates: list[LayerUpdateRecord] = []

    def reset_state(self) -> None:
        self.step_count = 0
        self.last_updates.clear()

    def step(self, layers: list[Any], grads: list[tuple[np.ndarray, np.ndarray]]) -> list[LayerUpdateRecord]:
        raise NotImplementedError


class SGDOptimizer(BaseOptimizer):
    name = "sgd"

    def step(self, layers: list[Any], grads: list[tuple[np.ndarray, np.ndarray]]) -> list[LayerUpdateRecord]:
        self.step_count += 1
        records: list[LayerUpdateRecord] = []
        lr = self.learning_rate
        for idx, (layer, (dW, db)) in enumerate(zip(layers, grads)):
            prev_W = layer.W.copy()
            prev_b = layer.b.copy()
            layer.W -= lr * dW
            layer.b -= lr * db
            records.append(
                LayerUpdateRecord(
                    layer_index=idx,
                    prev_W=prev_W,
                    grad_W=dW.copy(),
                    updated_W=layer.W.copy(),
                    prev_b=prev_b,
                    grad_b=db.copy(),
                    updated_b=layer.b.copy(),
                    learning_rate=lr,
                )
            )
        self.last_updates = records
        return records


class SGDMomentumOptimizer(BaseOptimizer):
    name = "sgd_momentum"

    def __init__(self, learning_rate: float = 0.02, momentum: float = 0.9) -> None:
        super().__init__(learning_rate=learning_rate)
        self.momentum = float(momentum)
        self._vW: dict[int, np.ndarray] = {}
        self._vb: dict[int, np.ndarray] = {}

    def reset_state(self) -> None:
        super().reset_state()
        self._vW.clear()
        self._vb.clear()

    def step(self, layers: list[Any], grads: list[tuple[np.ndarray, np.ndarray]]) -> list[LayerUpdateRecord]:
        self.step_count += 1
        records: list[LayerUpdateRecord] = []
        lr = self.learning_rate
        mu = self.momentum
        for idx, (layer, (dW, db)) in enumerate(zip(layers, grads)):
            if idx not in self._vW or self._vW[idx].shape != layer.W.shape:
                self._vW[idx] = np.zeros_like(layer.W)
                self._vb[idx] = np.zeros_like(layer.b)
            prev_W = layer.W.copy()
            prev_b = layer.b.copy()
            self._vW[idx] = mu * self._vW[idx] - lr * dW
            self._vb[idx] = mu * self._vb[idx] - lr * db
            layer.W += self._vW[idx]
            layer.b += self._vb[idx]
            records.append(
                LayerUpdateRecord(
                    layer_index=idx,
                    prev_W=prev_W,
                    grad_W=dW.copy(),
                    updated_W=layer.W.copy(),
                    prev_b=prev_b,
                    grad_b=db.copy(),
                    updated_b=layer.b.copy(),
                    learning_rate=lr,
                )
            )
        self.last_updates = records
        return records


class AdamOptimizer(BaseOptimizer):
    name = "adam"

    def __init__(
        self,
        learning_rate: float = 0.005,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        super().__init__(learning_rate=learning_rate)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self._mW: dict[int, np.ndarray] = {}
        self._vW: dict[int, np.ndarray] = {}
        self._mb: dict[int, np.ndarray] = {}
        self._vb: dict[int, np.ndarray] = {}

    def reset_state(self) -> None:
        super().reset_state()
        self._mW.clear()
        self._vW.clear()
        self._mb.clear()
        self._vb.clear()

    def step(self, layers: list[Any], grads: list[tuple[np.ndarray, np.ndarray]]) -> list[LayerUpdateRecord]:
        self.step_count += 1
        records: list[LayerUpdateRecord] = []
        lr = self.learning_rate
        b1, b2, eps = self.beta1, self.beta2, self.eps
        bc1 = 1.0 - (b1 ** self.step_count)
        bc2 = 1.0 - (b2 ** self.step_count)

        for idx, (layer, (dW, db)) in enumerate(zip(layers, grads)):
            if idx not in self._mW or self._mW[idx].shape != layer.W.shape:
                self._mW[idx] = np.zeros_like(layer.W)
                self._vW[idx] = np.zeros_like(layer.W)
                self._mb[idx] = np.zeros_like(layer.b)
                self._vb[idx] = np.zeros_like(layer.b)

            prev_W = layer.W.copy()
            prev_b = layer.b.copy()

            self._mW[idx] = b1 * self._mW[idx] + (1.0 - b1) * dW
            self._vW[idx] = b2 * self._vW[idx] + (1.0 - b2) * (dW * dW)
            mW_hat = self._mW[idx] / bc1
            vW_hat = self._vW[idx] / bc2
            layer.W -= lr * mW_hat / (np.sqrt(vW_hat) + eps)

            self._mb[idx] = b1 * self._mb[idx] + (1.0 - b1) * db
            self._vb[idx] = b2 * self._vb[idx] + (1.0 - b2) * (db * db)
            mb_hat = self._mb[idx] / bc1
            vb_hat = self._vb[idx] / bc2
            layer.b -= lr * mb_hat / (np.sqrt(vb_hat) + eps)

            records.append(
                LayerUpdateRecord(
                    layer_index=idx,
                    prev_W=prev_W,
                    grad_W=dW.copy(),
                    updated_W=layer.W.copy(),
                    prev_b=prev_b,
                    grad_b=db.copy(),
                    updated_b=layer.b.copy(),
                    learning_rate=lr,
                )
            )
        self.last_updates = records
        return records


def build_optimizer(name: str, learning_rate: float) -> BaseOptimizer:
    key = name.strip().lower()
    if key == "sgd":
        return SGDOptimizer(learning_rate=learning_rate)
    if key == "sgd_momentum":
        return SGDMomentumOptimizer(learning_rate=learning_rate)
    if key == "adam":
        return AdamOptimizer(learning_rate=learning_rate)
    raise ValueError(f"Unsupported optimizer {name!r}. Choose from {', '.join(SUPPORTED_OPTIMIZERS)}.")
