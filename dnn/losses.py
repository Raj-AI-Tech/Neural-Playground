"""Loss functions and exact gradients for Deep Neural Network Explorer training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class LossResult:
    """Scalar loss and gradient dL/dy_pred (shape: (batch_size, out_dim))."""

    value: float
    grad_y_pred: np.ndarray


def mse_loss(y_pred: np.ndarray, y_true: np.ndarray) -> LossResult:
    diff = y_pred - y_true
    loss = float(np.mean(diff * diff))
    # d/dy_pred mean((y_pred - y_true)^2) = 2 * (y_pred - y_true) / N_elements
    grad = (2.0 / max(1, diff.size)) * diff
    return LossResult(loss, grad)


def binary_cross_entropy_loss(y_pred: np.ndarray, y_true: np.ndarray) -> LossResult:
    eps = 1e-7
    p = np.clip(y_pred, eps, 1.0 - eps)
    loss = float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))
    grad = (-y_true / p + (1.0 - y_true) / (1.0 - p)) / max(1, y_pred.size)
    return LossResult(loss, grad)


def categorical_cross_entropy_loss(y_pred: np.ndarray, y_true: np.ndarray) -> LossResult:
    """Categorical cross-entropy expecting probability-like outputs and one-hot/soft targets."""
    eps = 1e-7
    p = np.clip(y_pred, eps, 1.0)
    batch = max(1, y_pred.shape[0])
    loss = float(-np.sum(y_true * np.log(p)) / batch)
    grad = -(y_true / p) / batch
    return LossResult(loss, grad)


LOSS_FUNCTIONS: dict[str, tuple[str, Callable[[np.ndarray, np.ndarray], LossResult]]] = {
    "mse": ("Mean Squared Error", mse_loss),
    "bce": ("Binary Cross-Entropy", binary_cross_entropy_loss),
    "cce": ("Categorical Cross-Entropy", categorical_cross_entropy_loss),
}

SUPPORTED_LOSSES: tuple[str, ...] = tuple(LOSS_FUNCTIONS.keys())


def compute_loss(loss_name: str, y_pred: np.ndarray, y_true: np.ndarray) -> LossResult:
    key = loss_name.strip().lower()
    if key not in LOSS_FUNCTIONS:
        raise ValueError(f"Unsupported loss function {loss_name!r}.")
    return LOSS_FUNCTIONS[key][1](y_pred, y_true)
