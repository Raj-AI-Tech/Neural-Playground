"""Layer-by-layer forward propagation & backpropagation visualization timeline stepper."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dnn.model import ForwardTrace


@dataclass(frozen=True)
class StepperStage:
    """One discrete computational event in the forward or backward pass sequence."""

    stage_index: int
    phase: str  # "INPUT", "WEIGHTED_SUM", "ACTIVATE", "OUTPUT", or backprop stages
    dense_layer_index: int | None  # 0-based dense index, or None for input
    full_layer_index: int  # 0..num_layers
    title: str
    formula: str


class ComputationStepper:
    """Drives layer-by-layer visual stepping over a real recorded ForwardTrace.

    Animation timing never modifies any mathematical computation in ForwardTrace.
    """

    BACKPROP_STAGES: tuple[tuple[str, str], ...] = (
        ("INPUT DATA", "Load batch X_b and target Y_b"),
        ("FORWARD PASS", "Compute z = Wx + b, a = f(z) across all layers"),
        ("PREDICTION", "Evaluate output activations y_hat"),
        ("LOSS CALCULATION", "Compute scalar L(y_hat, y) & dL/dy_hat"),
        ("GRADIENTS", "Compute dL/dz, dL/dW = dL/dz^T * x, dL/db"),
        ("BACKWARD PROP", "Propagate dL/dx = dL/dz * W toward input"),
        ("WEIGHT UPDATES", "Apply optimizer rule: W_new = W_old - step(dL/dW)"),
        ("NEXT ITERATION", "Advance mini-batch cursor / epoch counter"),
    )

    def __init__(self) -> None:
        self.trace: ForwardTrace | None = None
        self.stages: tuple[StepperStage, ...] = ()
        self.current_stage: int = 0
        self.stage_progress: float = 1.0  # 0..1 within active stage
        self.playing: bool = False
        self.paused: bool = False
        self.speed: float = 1.0
        self.backprop_mode: bool = False
        self.backprop_stage_index: int = 0

    def load_trace(self, trace: ForwardTrace | None, auto_play: bool = False, show_all: bool = True) -> None:
        self.trace = trace
        if trace is None:
            self.stages = ()
            self.current_stage = 0
            self.stage_progress = 1.0
            self.playing = False
            return

        stages: list[StepperStage] = [
            StepperStage(
                stage_index=0,
                phase="INPUT",
                dense_layer_index=None,
                full_layer_index=0,
                title="Input Layer Loaded",
                formula=f"x shape=({len(trace.input_values)},)",
            )
        ]
        for l_trace in trace.layer_traces:
            idx = l_trace.layer_index
            stages.append(
                StepperStage(
                    stage_index=len(stages),
                    phase="WEIGHTED_SUM",
                    dense_layer_index=idx,
                    full_layer_index=idx + 1,
                    title=f"{l_trace.name}: Weighted Sum",
                    formula=f"z = W{idx + 1}*a{idx} + b{idx + 1}",
                )
            )
            is_last = idx == len(trace.layer_traces) - 1
            stages.append(
                StepperStage(
                    stage_index=len(stages),
                    phase="OUTPUT" if is_last else "ACTIVATE",
                    dense_layer_index=idx,
                    full_layer_index=idx + 1,
                    title=f"{l_trace.name}: {l_trace.activation.upper()}",
                    formula=f"a{idx + 1} = {l_trace.activation}(z)",
                )
            )

        self.stages = tuple(stages)
        if auto_play:
            self.current_stage = 0
            self.stage_progress = 0.0
            self.playing = True
            self.paused = False
        elif show_all:
            self.current_stage = max(0, len(self.stages) - 1)
            self.stage_progress = 1.0
            self.playing = False
            self.paused = False
        else:
            self.current_stage = 0
            self.stage_progress = 1.0
            self.playing = False
            self.paused = False

    def replay(self) -> None:
        if not self.stages:
            return
        self.current_stage = 0
        self.stage_progress = 0.0
        self.playing = True
        self.paused = False

    def pause(self) -> None:
        self.paused = True

    def resume(self) -> None:
        if self.stages:
            if self.current_stage >= len(self.stages) - 1:
                self.current_stage = 0
                self.stage_progress = 0.0
            self.paused = False
            self.playing = True

    def toggle_pause(self) -> None:
        if self.backprop_mode:
            return
        if self.paused or (not self.playing and self.current_stage >= max(0, len(self.stages) - 1)):
            self.resume()
        elif self.playing:
            self.pause()
        else:
            self.resume()

    def step_next(self) -> None:
        if self.backprop_mode:
            self.backprop_stage_index = (self.backprop_stage_index + 1) % len(self.BACKPROP_STAGES)
            return
        if not self.stages:
            return
        self.playing = False
        self.paused = False
        if self.current_stage < len(self.stages) - 1:
            self.current_stage += 1
        self.stage_progress = 1.0

    def step_prev(self) -> None:
        if self.backprop_mode:
            self.backprop_stage_index = (self.backprop_stage_index - 1) % len(self.BACKPROP_STAGES)
            return
        if not self.stages:
            return
        self.playing = False
        self.paused = False
        if self.current_stage > 0:
            self.current_stage -= 1
        self.stage_progress = 1.0

    def show_complete(self) -> None:
        if not self.stages:
            return
        self.current_stage = len(self.stages) - 1
        self.stage_progress = 1.0
        self.playing = False
        self.paused = False

    def update(self, dt: float) -> None:
        if not self.playing or self.paused or not self.stages:
            return
        stage_duration = 0.55 / max(0.25, self.speed)
        self.stage_progress += dt / stage_duration
        while self.stage_progress >= 1.0:
            if self.current_stage < len(self.stages) - 1:
                self.current_stage += 1
                self.stage_progress -= 1.0
            else:
                self.stage_progress = 1.0
                self.playing = False
                break

    @property
    def active_stage(self) -> StepperStage | None:
        if not self.stages or not (0 <= self.current_stage < len(self.stages)):
            return None
        return self.stages[self.current_stage]

    def is_layer_activated(self, full_layer_idx: int) -> bool:
        """Whether full_layer_idx (0=input, 1..L=dense) has completed activation."""
        if self.trace is None or not self.stages:
            return False
        if full_layer_idx == 0:
            return True
        # Activation stage for dense layer (full_layer_idx - 1) is stage index 2 * full_layer_idx
        act_stage_idx = 2 * full_layer_idx
        if self.current_stage > act_stage_idx:
            return True
        if self.current_stage == act_stage_idx and self.stage_progress >= 0.15:
            return True
        return False

    def is_layer_summing(self, dense_layer_idx: int) -> bool:
        st = self.active_stage
        return st is not None and st.phase == "WEIGHTED_SUM" and st.dense_layer_index == dense_layer_idx

    def trace_matches_dimensions(self, dimensions: tuple[int, ...]) -> bool:
        """Check whether the loaded ForwardTrace matches a model's layer dimensions."""
        if self.trace is None or len(dimensions) < 2:
            return False
        if len(self.trace.input_values) != dimensions[0]:
            return False
        if len(self.trace.layer_traces) != len(dimensions) - 1:
            return False
        return all(
            len(lt.activations) == dim
            for lt, dim in zip(self.trace.layer_traces, dimensions[1:])
        )

    def neuron_values_for_full_layer(self, full_layer_idx: int) -> np.ndarray | None:
        if self.trace is None:
            return None
        if full_layer_idx == 0:
            return self.trace.input_values
        if full_layer_idx - 1 >= len(self.trace.layer_traces):
            return None
        if not self.is_layer_activated(full_layer_idx):
            return None
        return self.trace.layer_traces[full_layer_idx - 1].activations

    def weighted_sums_for_dense_layer(self, dense_layer_idx: int) -> np.ndarray | None:
        if self.trace is None or not self.stages:
            return None
        if dense_layer_idx < 0 or dense_layer_idx >= len(self.trace.layer_traces):
            return None
        sum_stage_idx = 2 * dense_layer_idx + 1
        if self.current_stage >= sum_stage_idx:
            return self.trace.layer_traces[dense_layer_idx].weighted_sum
        return None
