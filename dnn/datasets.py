"""Synthetic mathematical datasets adapted cleanly to any DNN input/output dimension."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SUPPORTED_DATASETS: tuple[str, ...] = ("clusters", "rings", "waves")


@dataclass(frozen=True)
class SyntheticDataset:
    """Train/validation split for Deep Neural Network Explorer gradient training."""

    name: str
    task_type: str  # "classification" or "regression"
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray


def generate_dataset(
    name: str,
    input_dim: int,
    output_dim: int,
    n_samples: int = 320,
    val_ratio: float = 0.25,
    seed: int = 77,
) -> SyntheticDataset:
    """Generate a reproducible nonlinear classification or regression dataset matching model dims."""
    key = name.strip().lower()
    if key not in SUPPORTED_DATASETS:
        raise ValueError(f"Unknown dataset {name!r}. Options: {', '.join(SUPPORTED_DATASETS)}.")

    rng = np.random.default_rng(seed)
    n_samples = max(40, int(n_samples))
    in_d = max(1, int(input_dim))
    out_d = max(1, int(output_dim))

    if key == "clusters":
        # Nonlinear multi-class radial/angular spiral & Gaussian clusters mapped into R^in_d
        task = "classification"
        X = np.zeros((n_samples, in_d), dtype=np.float64)
        y = np.zeros((n_samples, out_d), dtype=np.float64)
        for i in range(n_samples):
            cls_idx = i % out_d
            t = (i / n_samples) * 2.0 + rng.normal(0.0, 0.14)
            angle = (2.0 * np.pi * cls_idx / max(1, out_d)) + 1.35 * t
            radius = 0.25 + 0.55 * (i // max(1, out_d)) / max(1, n_samples // max(1, out_d))
            X[i, 0] = radius * np.cos(angle)
            if in_d >= 2:
                X[i, 1] = radius * np.sin(angle)
            for j in range(2, in_d):
                # Orthogonal class-correlated higher harmonics + controlled noise
                phase = (j * 0.7 + cls_idx * 1.1)
                X[i, j] = 0.45 * np.sin(phase + radius * 2.5) + rng.normal(0.0, 0.18)
            y[i, cls_idx] = 1.0

    elif key == "rings":
        # Binary or multi-ring radial distance classification
        task = "classification"
        X = rng.uniform(-1.0, 1.0, size=(n_samples, in_d)).astype(np.float64)
        norms = np.linalg.norm(X[:, : min(3, in_d)], axis=1)
        bins = np.quantile(norms, np.linspace(0.0, 1.0, out_d + 1))
        y = np.zeros((n_samples, out_d), dtype=np.float64)
        for i, r in enumerate(norms):
            cls_idx = min(out_d - 1, max(0, int(np.searchsorted(bins[1:-1], r, side="right"))))
            if out_d == 1:
                y[i, 0] = 1.0 if r > np.median(norms) else 0.0
            else:
                y[i, cls_idx] = 1.0

    else:
        # Smooth nonlinear multi-target wave regression in [0, 1]
        task = "regression"
        X = rng.uniform(-1.0, 1.0, size=(n_samples, in_d)).astype(np.float64)
        y = np.zeros((n_samples, out_d), dtype=np.float64)
        for k in range(out_d):
            w_vec = np.cos(np.arange(in_d) * (k + 1) * 0.85) * 1.4
            proj = X @ w_vec / max(1.0, np.sqrt(in_d))
            y[:, k] = 0.5 + 0.42 * np.sin(proj * 1.8 + k * 0.5)

    # Shuffle reproducibly before split
    perm = rng.permutation(n_samples)
    X = X[perm]
    y = y[perm]

    split = max(8, min(n_samples - 8, int(n_samples * (1.0 - val_ratio))))
    return SyntheticDataset(
        name=key,
        task_type=task,
        X_train=X[:split],
        y_train=y[:split],
        X_val=X[split:],
        y_val=y[split:],
    )
