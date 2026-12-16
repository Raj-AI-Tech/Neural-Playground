"""Thread-safe gradient training manager & snapshot state for Deep Neural Network Lab."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import threading
import time
from typing import Any

import numpy as np

from dnn.architecture import ArchitectureSpec, ArchitectureSummary
from dnn.datasets import SyntheticDataset, generate_dataset
from dnn.losses import compute_loss
from dnn.model import DeepNeuralNetwork, ForwardTrace, LayerStats
from dnn.optimizers import BaseOptimizer, LayerUpdateRecord, build_optimizer


class DNNTrainingState(str, Enum):
    """Lifecycle states of the independent DNN Explorer trainer."""

    IDLE = "READY"
    RUNNING = "TRAINING"
    PAUSED = "PAUSED"
    COMPLETED = "COMPLETED"
    ERROR = "ERROR"


@dataclass(frozen=True)
class DNNTrainingConfig:
    """Hyperparameters for gradient-based DNN experimentation."""

    dataset_name: str = "clusters"
    loss_name: str = "cce"
    optimizer_name: str = "adam"
    learning_rate: float = 0.006
    batch_size: int = 32
    epochs: int = 40
    val_ratio: float = 0.25
    seed: int = 77


@dataclass(frozen=True)
class DNNLossPoint:
    """One epoch's actual recorded training and validation metrics."""

    epoch: int
    train_loss: float
    val_loss: float
    train_acc: float | None
    val_acc: float | None


@dataclass(frozen=True)
class DNNTrainingSnapshot:
    """Immutable snapshot consumed safely by the Deep Neural Network Lab UI thread."""

    state: DNNTrainingState
    summary: ArchitectureSummary
    layer_stats: tuple[LayerStats, ...]
    config: DNNTrainingConfig
    epoch: int
    total_epochs: int
    step_count: int
    train_loss: float | None
    val_loss: float | None
    train_acc: float | None
    val_acc: float | None
    loss_history: tuple[DNNLossPoint, ...]
    forward_trace: ForwardTrace | None
    last_target: np.ndarray | None
    last_updates: tuple[LayerUpdateRecord, ...]
    status_message: str
    last_error: str | None


class DNNTrainingManager:
    """Coordinates forward passes, manual/background backpropagation, and architecture edits."""

    def __init__(
        self,
        architecture: ArchitectureSpec,
        config: DNNTrainingConfig | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.architecture = architecture.clone()
        self.config = config or DNNTrainingConfig()
        self.model = DeepNeuralNetwork(self.architecture)
        self.optimizer: BaseOptimizer = build_optimizer(
            self.config.optimizer_name,
            self.config.learning_rate,
        )
        self.dataset: SyntheticDataset = self._build_dataset()

        self._state: DNNTrainingState = DNNTrainingState.IDLE
        self._epoch: int = 0
        self._train_loss: float | None = None
        self._val_loss: float | None = None
        self._train_acc: float | None = None
        self._val_acc: float | None = None
        self._history: list[DNNLossPoint] = []
        self._last_updates: tuple[LayerUpdateRecord, ...] = ()
        self._last_target: np.ndarray | None = None
        self._last_forward_trace: ForwardTrace | None = None
        self._status_message: str = "Ready. Press FORWARD PASS or TRAIN."
        self._last_error: str | None = None

        self._worker: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._pause_event.set()
        self._batch_cursor: int = 0

        # Run a real initial sample forward pass so neurons hold genuine initial values
        self.run_sample_forward_pass(sample_index=0)

    def _build_dataset(self) -> SyntheticDataset:
        summary = self.model.summarize()
        return generate_dataset(
            name=self.config.dataset_name,
            input_dim=summary.input_dim,
            output_dim=summary.output_dim,
            seed=self.config.seed,
        )

    def get_snapshot(self) -> DNNTrainingSnapshot:
        with self._lock:
            return DNNTrainingSnapshot(
                state=self._state,
                summary=self.model.summarize(),
                layer_stats=self.model.all_layer_stats(),
                config=self.config,
                epoch=self._epoch,
                total_epochs=self.config.epochs,
                step_count=self.optimizer.step_count,
                train_loss=self._train_loss,
                val_loss=self._val_loss,
                train_acc=self._train_acc,
                val_acc=self._val_acc,
                loss_history=tuple(self._history),
                forward_trace=self._last_forward_trace,
                last_target=self._last_target.copy() if self._last_target is not None else None,
                last_updates=self._last_updates,
                status_message=self._status_message,
                last_error=self._last_error,
            )

    def set_architecture(self, architecture: ArchitectureSpec, rebuild_dataset: bool = True) -> None:
        self.stop_training()
        with self._lock:
            self.architecture = architecture.clone()
            self.architecture.validate()
            self.model = DeepNeuralNetwork(self.architecture)
            self.optimizer = build_optimizer(
                self.config.optimizer_name,
                self.config.learning_rate,
            )
            if rebuild_dataset:
                self.dataset = self._build_dataset()
            self._state = DNNTrainingState.IDLE
            self._epoch = 0
            self._train_loss = None
            self._val_loss = None
            self._train_acc = None
            self._val_acc = None
            self._history.clear()
            self._last_updates = ()
            self._batch_cursor = 0
            self._last_error = None
            self._status_message = f"Built '{self.architecture.name}'."
            self.run_sample_forward_pass(sample_index=0)

    def update_config(
        self,
        *,
        dataset_name: str | None = None,
        loss_name: str | None = None,
        optimizer_name: str | None = None,
        learning_rate: float | None = None,
        epochs: int | None = None,
        batch_size: int | None = None,
    ) -> None:
        was_running = self._state == DNNTrainingState.RUNNING
        if was_running:
            self.pause_training()
        with self._lock:
            ds_changed = dataset_name is not None and dataset_name != self.config.dataset_name
            self.config = DNNTrainingConfig(
                dataset_name=dataset_name or self.config.dataset_name,
                loss_name=loss_name or self.config.loss_name,
                optimizer_name=optimizer_name or self.config.optimizer_name,
                learning_rate=max(1e-5, min(1.0, float(learning_rate if learning_rate is not None else self.config.learning_rate))),
                batch_size=max(4, min(256, int(batch_size if batch_size is not None else self.config.batch_size))),
                epochs=max(1, min(500, int(epochs if epochs is not None else self.config.epochs))),
                val_ratio=self.config.val_ratio,
                seed=self.config.seed,
            )
            self.optimizer = build_optimizer(self.config.optimizer_name, self.config.learning_rate)
            if ds_changed:
                self.dataset = self._build_dataset()
                self._history.clear()
                self._epoch = 0
                self._train_loss = None
                self._val_loss = None
                self.run_sample_forward_pass(sample_index=0)
            self._status_message = (
                f"Config: {self.config.dataset_name.upper()} | {self.config.loss_name.upper()} | "
                f"{self.config.optimizer_name.upper()} lr={self.config.learning_rate:.4f}"
            )
        if was_running:
            self.resume_training()

    def run_sample_forward_pass(
        self,
        custom_input: np.ndarray | list[float] | None = None,
        sample_index: int = 0,
    ) -> ForwardTrace:
        """Execute a genuine forward pass on either custom input or a validation sample."""
        with self._lock:
            if custom_input is not None:
                vec = np.asarray(custom_input, dtype=np.float64).reshape(-1)
                target = None
            else:
                idx = int(sample_index) % len(self.dataset.X_val)
                vec = self.dataset.X_val[idx]
                target = self.dataset.y_val[idx]

            trace = self.model.forward_pass(vec)
            self._last_forward_trace = trace
            self._last_target = target.copy() if target is not None else None
            if target is not None:
                loss_res = compute_loss(
                    self.config.loss_name,
                    trace.final_output[np.newaxis, :],
                    target[np.newaxis, :],
                )
                self._status_message = (
                    f"Forward pass #{trace.step_id} complete ({trace.duration_ms:.2f} ms, "
                    f"sample loss={loss_res.value:.4f})."
                )
            else:
                self._status_message = f"Forward pass #{trace.step_id} complete ({trace.duration_ms:.2f} ms)."
            return trace

    def step_one_batch(self) -> tuple[float, tuple[LayerUpdateRecord, ...]]:
        """Execute one genuine forward -> loss -> backward -> optimizer update batch."""
        with self._lock:
            X = self.dataset.X_train
            y = self.dataset.y_train
            n = len(X)
            bs = min(n, self.config.batch_size)
            start = self._batch_cursor % n
            end = start + bs
            if end <= n:
                xb, yb = X[start:end], y[start:end]
            else:
                wrap = end - n
                xb = np.vstack((X[start:], X[:wrap]))
                yb = np.vstack((y[start:], y[:wrap]))
            self._batch_cursor = (start + bs) % n

            pred = self.model.forward_batch(xb, record_cache=True)
            loss_res = compute_loss(self.config.loss_name, pred, yb)
            if not math.isfinite(loss_res.value):
                raise FloatingPointError(
                    f"Non-finite loss {loss_res.value!r} encountered. Try lower learning rate."
                )
            grads = self.model.backward_pass(loss_res.grad_y_pred)
            updates = self.optimizer.step(self.model.layers, grads)

            # Evaluate val loss & keep forward trace synchronized with a validation sample
            val_pred = self.model.forward_batch(self.dataset.X_val, record_cache=False)
            val_res = compute_loss(self.config.loss_name, val_pred, self.dataset.y_val)
            self._train_loss = loss_res.value
            self._val_loss = val_res.value
            self._train_acc = self._compute_acc(pred, yb)
            self._val_acc = self._compute_acc(val_pred, self.dataset.y_val)
            self._last_updates = tuple(updates)
            self._last_forward_trace = self.model.forward_pass(self.dataset.X_val[0])
            self._last_target = self.dataset.y_val[0].copy()
            self._status_message = (
                f"Batch #{self.optimizer.step_count}: train_loss={loss_res.value:.4f}, val_loss={val_res.value:.4f}"
            )
            return loss_res.value, self._last_updates

    def _compute_acc(self, y_pred: np.ndarray, y_true: np.ndarray) -> float | None:
        if self.dataset.task_type != "classification":
            return None
        if y_true.shape[1] == 1:
            pred_cls = (y_pred[:, 0] >= 0.5).astype(np.int64)
            true_cls = (y_true[:, 0] >= 0.5).astype(np.int64)
        else:
            pred_cls = np.argmax(y_pred, axis=1)
            true_cls = np.argmax(y_true, axis=1)
        return float(np.mean(pred_cls == true_cls))

    def step_one_epoch(self, rng: np.random.Generator | None = None) -> DNNLossPoint:
        """Run one full mini-batch epoch over the training split and evaluate validation metrics."""
        with self._lock:
            X = self.dataset.X_train
            y = self.dataset.y_train
            n = len(X)
            gen = rng or np.random.default_rng(self.config.seed + self._epoch)
            perm = gen.permutation(n)
            bs = min(n, self.config.batch_size)
            batch_losses: list[float] = []
            last_updates: list[LayerUpdateRecord] = []

            for i in range(0, n, bs):
                idx = perm[i : i + bs]
                xb, yb = X[idx], y[idx]
                pred = self.model.forward_batch(xb, record_cache=True)
                loss_res = compute_loss(self.config.loss_name, pred, yb)
                if not math.isfinite(loss_res.value):
                    raise FloatingPointError("Non-finite loss encountered during epoch.")
                grads = self.model.backward_pass(loss_res.grad_y_pred)
                last_updates = self.optimizer.step(self.model.layers, grads)
                batch_losses.append(loss_res.value)

            tr_pred = self.model.forward_batch(X, record_cache=False)
            tr_loss = compute_loss(self.config.loss_name, tr_pred, y).value
            val_pred = self.model.forward_batch(self.dataset.X_val, record_cache=False)
            val_loss = compute_loss(self.config.loss_name, val_pred, self.dataset.y_val).value

            tr_acc = self._compute_acc(tr_pred, y)
            val_acc = self._compute_acc(val_pred, self.dataset.y_val)

            self._epoch += 1
            self._train_loss = tr_loss
            self._val_loss = val_loss
            self._train_acc = tr_acc
            self._val_acc = val_acc
            self._last_updates = tuple(last_updates)

            point = DNNLossPoint(
                epoch=self._epoch,
                train_loss=tr_loss,
                val_loss=val_loss,
                train_acc=tr_acc,
                val_acc=val_acc,
            )
            self._history.append(point)
            self._last_forward_trace = self.model.forward_pass(self.dataset.X_val[0])
            self._last_target = self.dataset.y_val[0].copy()
            self._status_message = (
                f"Epoch {self._epoch}/{self.config.epochs}: train={tr_loss:.4f} val={val_loss:.4f}"
                + (f" acc={val_acc * 100:.1f}%" if val_acc is not None else "")
            )
            return point

    def start_training(self) -> bool:
        with self._lock:
            if self._state == DNNTrainingState.RUNNING and self._worker is not None and self._worker.is_alive():
                return False
            self._stop_event.clear()
            self._pause_event.set()
            if self._epoch >= self.config.epochs:
                # Start an additional epoch window cleanly
                self.config = DNNTrainingConfig(
                    dataset_name=self.config.dataset_name,
                    loss_name=self.config.loss_name,
                    optimizer_name=self.config.optimizer_name,
                    learning_rate=self.config.learning_rate,
                    batch_size=self.config.batch_size,
                    epochs=self._epoch + 25,
                    val_ratio=self.config.val_ratio,
                    seed=self.config.seed,
                )
            self._state = DNNTrainingState.RUNNING
            self._last_error = None
            self._status_message = f"Gradient training active ({self.config.optimizer_name.upper()})..."
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="DNN-Trainer-Worker",
                daemon=True,
            )
            self._worker.start()
            return True

    def pause_training(self) -> bool:
        with self._lock:
            if self._state != DNNTrainingState.RUNNING:
                return False
            self._pause_event.clear()
            self._state = DNNTrainingState.PAUSED
            self._status_message = f"Training paused at epoch {self._epoch}."
            return True

    def resume_training(self) -> bool:
        with self._lock:
            if self._state != DNNTrainingState.PAUSED:
                return False
            self._pause_event.set()
            self._state = DNNTrainingState.RUNNING
            self._status_message = "Resumed gradient training."
            return True

    def stop_training(self, timeout: float = 2.0) -> None:
        with self._lock:
            self._stop_event.set()
            self._pause_event.set()
            worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=timeout)
        with self._lock:
            self._worker = None
            if self._state in (DNNTrainingState.RUNNING, DNNTrainingState.PAUSED):
                self._state = DNNTrainingState.IDLE
                self._status_message = f"Training stopped at epoch {self._epoch}."

    def load_saved_state(
        self,
        architecture: ArchitectureSpec,
        weights: list[dict[str, Any]],
        config: DNNTrainingConfig,
        history: list[DNNLossPoint],
    ) -> None:
        self.stop_training()
        with self._lock:
            self.config = config
            self.architecture = architecture.clone()
            self.architecture.validate()
            self.model = DeepNeuralNetwork(self.architecture)
            self.model.load_weights_dict(weights)
            self.optimizer = build_optimizer(self.config.optimizer_name, self.config.learning_rate)
            self.dataset = self._build_dataset()
            self._history = list(history)
            self._epoch = history[-1].epoch if history else 0
            self._train_loss = history[-1].train_loss if history else None
            self._val_loss = history[-1].val_loss if history else None
            self._train_acc = history[-1].train_acc if history else None
            self._val_acc = history[-1].val_acc if history else None
            self._last_updates = ()
            self._last_error = None
            self._state = DNNTrainingState.IDLE
            self.run_sample_forward_pass(sample_index=0)
            self._status_message = f"Loaded model '{self.architecture.name}' (epoch {self._epoch})."

    def shutdown(self) -> None:
        self.stop_training(timeout=3.0)

    def _worker_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                if not self._pause_event.is_set():
                    self._pause_event.wait(timeout=0.02)
                    continue
                with self._lock:
                    done = self._epoch >= self.config.epochs
                if done:
                    with self._lock:
                        self._state = DNNTrainingState.COMPLETED
                        self._status_message = f"Completed {self._epoch} epochs cleanly."
                    break
                self.step_one_epoch()
                time.sleep(0.03)  # Yield cleanly for responsive 60 FPS rendering
        except Exception as exc:
            with self._lock:
                self._state = DNNTrainingState.ERROR
                self._last_error = str(exc)
                self._status_message = f"Training error: {exc}"
