"""Layer specification, presets, builder operations, and parameter analytics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from dnn.activations import SUPPORTED_ACTIVATIONS

SUPPORTED_WEIGHT_INITS: tuple[str, ...] = ("he", "xavier", "normal", "uniform")
SUPPORTED_BIAS_INITS: tuple[str, ...] = ("zeros", "small_positive", "uniform")


@dataclass
class LayerSpec:
    """Configuration for a single dense feed-forward layer (hidden or output)."""

    name: str
    neurons: int
    activation: str = "relu"
    is_output: bool = False

    def validate(self) -> None:
        if int(self.neurons) < 1:
            raise ValueError(f"Layer {self.name!r} must have at least 1 neuron (got {self.neurons}).")
        if int(self.neurons) > 512:
            raise ValueError(f"Layer {self.name!r} exceeds maximum 512 neurons (got {self.neurons}).")
        act = self.activation.strip().lower()
        if act not in SUPPORTED_ACTIVATIONS:
            raise ValueError(f"Layer {self.name!r} has invalid activation {self.activation!r}.")
        self.neurons = int(self.neurons)
        self.activation = act

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "neurons": int(self.neurons),
            "activation": self.activation,
            "is_output": bool(self.is_output),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LayerSpec:
        spec = cls(
            name=str(data.get("name", "Hidden")),
            neurons=int(data["neurons"]),
            activation=str(data.get("activation", "relu")),
            is_output=bool(data.get("is_output", False)),
        )
        spec.validate()
        return spec


@dataclass(frozen=True)
class ArchitectureSummary:
    """Exact counts and dimensions calculated directly from ArchitectureSpec."""

    architecture_name: str
    total_layers: int  # Input + hidden + output
    hidden_layer_count: int
    input_dim: int
    output_dim: int
    dimensions: tuple[int, ...]
    total_neurons: int
    total_connections: int
    weight_count: int
    bias_count: int
    trainable_parameters: int
    estimated_memory_bytes: int  # float64 (8 bytes per parameter)


@dataclass
class ArchitectureSpec:
    """Mutable builder specification for an independent multi-layer feed-forward DNN."""

    name: str
    preset_key: str
    input_size: int
    layers: list[LayerSpec] = field(default_factory=list)
    weight_init: str = "he"
    bias_init: str = "zeros"
    seed: int = 1234

    def validate(self) -> None:
        if int(self.input_size) < 1 or int(self.input_size) > 256:
            raise ValueError(f"input_size must be in [1, 256], got {self.input_size}.")
        self.input_size = int(self.input_size)
        if not self.layers:
            raise ValueError("Architecture must contain at least one output layer.")
        if self.weight_init not in SUPPORTED_WEIGHT_INITS:
            raise ValueError(f"Unsupported weight_init {self.weight_init!r}.")
        if self.bias_init not in SUPPORTED_BIAS_INITS:
            raise ValueError(f"Unsupported bias_init {self.bias_init!r}.")
        for i, layer in enumerate(self.layers):
            layer.is_output = i == len(self.layers) - 1
            layer.validate()

    def summarize(self) -> ArchitectureSummary:
        """Compute exact neuron, connection, parameter, and memory counts."""
        self.validate()
        dims = [self.input_size] + [layer.neurons for layer in self.layers]
        total_neurons = sum(dims)
        weight_count = sum(dims[i] * dims[i + 1] for i in range(len(dims) - 1))
        bias_count = sum(layer.neurons for layer in self.layers)
        trainable = weight_count + bias_count
        return ArchitectureSummary(
            architecture_name=self.name,
            total_layers=len(dims),
            hidden_layer_count=max(0, len(self.layers) - 1),
            input_dim=self.input_size,
            output_dim=self.layers[-1].neurons,
            dimensions=tuple(dims),
            total_neurons=total_neurons,
            total_connections=weight_count,
            weight_count=weight_count,
            bias_count=bias_count,
            trainable_parameters=trainable,
            estimated_memory_bytes=trainable * 8,
        )

    def add_hidden_layer(
        self,
        neurons: int = 32,
        activation: str = "relu",
        index: int | None = None,
    ) -> None:
        hidden_count = max(0, len(self.layers) - 1)
        new_layer = LayerSpec(
            name=f"Hidden {hidden_count + 1}",
            neurons=neurons,
            activation=activation,
            is_output=False,
        )
        new_layer.validate()
        insert_at = max(0, len(self.layers) - 1) if index is None else max(0, min(len(self.layers) - 1, index))
        self.layers.insert(insert_at, new_layer)
        self._renumber_hidden_names()
        self.preset_key = "custom"

    def remove_hidden_layer(self, layer_index: int) -> bool:
        """Remove a hidden layer (0-indexed among dense layers); never removes output layer."""
        if len(self.layers) <= 1 or layer_index < 0 or layer_index >= len(self.layers) - 1:
            return False
        self.layers.pop(layer_index)
        self._renumber_hidden_names()
        self.preset_key = "custom"
        return True

    def resize_layer(self, full_layer_index: int, delta_or_value: int, relative: bool = True) -> None:
        """Resize input layer (index 0) or any dense layer (index 1..N)."""
        if full_layer_index == 0:
            new_val = self.input_size + delta_or_value if relative else delta_or_value
            self.input_size = max(1, min(128, int(new_val)))
        else:
            dense_idx = full_layer_index - 1
            if 0 <= dense_idx < len(self.layers):
                cur = self.layers[dense_idx].neurons
                new_val = cur + delta_or_value if relative else delta_or_value
                self.layers[dense_idx].neurons = max(1, min(256, int(new_val)))
        self.preset_key = "custom"

    def cycle_layer_activation(self, dense_index: int, step: int = 1) -> str:
        layer = self.layers[dense_index]
        idx = SUPPORTED_ACTIVATIONS.index(layer.activation)
        layer.activation = SUPPORTED_ACTIVATIONS[(idx + step) % len(SUPPORTED_ACTIVATIONS)]
        self.preset_key = "custom"
        return layer.activation

    def _renumber_hidden_names(self) -> None:
        for i, layer in enumerate(self.layers[:-1]):
            if layer.name.startswith("Hidden"):
                layer.name = f"Hidden {i + 1}"
        if self.layers:
            self.layers[-1].is_output = True
            self.layers[-1].name = "Output"

    def clone(self) -> ArchitectureSpec:
        return ArchitectureSpec(
            name=self.name,
            preset_key=self.preset_key,
            input_size=self.input_size,
            layers=[LayerSpec(l.name, l.neurons, l.activation, l.is_output) for l in self.layers],
            weight_init=self.weight_init,
            bias_init=self.bias_init,
            seed=self.seed,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "preset_key": self.preset_key,
            "input_size": self.input_size,
            "layers": [l.to_dict() for l in self.layers],
            "weight_init": self.weight_init,
            "bias_init": self.bias_init,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ArchitectureSpec:
        spec = cls(
            name=str(data.get("name", "Custom Network")),
            preset_key=str(data.get("preset_key", "custom")),
            input_size=int(data["input_size"]),
            layers=[LayerSpec.from_dict(item) for item in data["layers"]],
            weight_init=str(data.get("weight_init", "he")),
            bias_init=str(data.get("bias_init", "zeros")),
            seed=int(data.get("seed", 1234)),
        )
        spec.validate()
        return spec


PRESET_ORDER: tuple[str, ...] = ("small", "medium", "large", "very_deep", "custom")


def build_preset_architecture(preset_key: str) -> ArchitectureSpec:
    """Construct one of the standard Deep Neural Network Explorer architectures."""
    key = preset_key.strip().lower()
    if key == "small":
        return ArchitectureSpec(
            name="Small Neural Network",
            preset_key="small",
            input_size=4,
            layers=[
                LayerSpec("Hidden 1", 8, "relu"),
                LayerSpec("Hidden 2", 8, "tanh"),
                LayerSpec("Output", 2, "softmax", is_output=True),
            ],
            weight_init="he",
        )
    if key == "medium":
        return ArchitectureSpec(
            name="Medium Deep Network",
            preset_key="medium",
            input_size=8,
            layers=[
                LayerSpec("Hidden 1", 16, "relu"),
                LayerSpec("Hidden 2", 32, "gelu"),
                LayerSpec("Hidden 3", 16, "relu"),
                LayerSpec("Output", 4, "softmax", is_output=True),
            ],
            weight_init="he",
        )
    if key == "large":
        # Default advanced architecture requested: 8 -> 32 -> 64 -> 64 -> 32 -> 16 -> 4
        return ArchitectureSpec(
            name="Large Deep Network",
            preset_key="large",
            input_size=8,
            layers=[
                LayerSpec("Hidden 1", 32, "relu"),
                LayerSpec("Hidden 2", 64, "relu"),
                LayerSpec("Hidden 3", 64, "gelu"),
                LayerSpec("Hidden 4", 32, "relu"),
                LayerSpec("Hidden 5", 16, "tanh"),
                LayerSpec("Output", 4, "softmax", is_output=True),
            ],
            weight_init="he",
        )
    if key == "very_deep":
        return ArchitectureSpec(
            name="Very Deep Network",
            preset_key="very_deep",
            input_size=8,
            layers=[
                LayerSpec("Hidden 1", 32, "relu"),
                LayerSpec("Hidden 2", 64, "relu"),
                LayerSpec("Hidden 3", 64, "gelu"),
                LayerSpec("Hidden 4", 64, "relu"),
                LayerSpec("Hidden 5", 64, "leaky_relu"),
                LayerSpec("Hidden 6", 32, "relu"),
                LayerSpec("Hidden 7", 16, "tanh"),
                LayerSpec("Output", 4, "softmax", is_output=True),
            ],
            weight_init="he",
        )
    if key == "custom":
        return ArchitectureSpec(
            name="Custom Architecture",
            preset_key="custom",
            input_size=8,
            layers=[
                LayerSpec("Hidden 1", 24, "relu"),
                LayerSpec("Hidden 2", 24, "gelu"),
                LayerSpec("Output", 4, "softmax", is_output=True),
            ],
            weight_init="xavier",
        )
    raise ValueError(f"Unknown architecture preset {preset_key!r}.")
