"""Independent NumPy Deep Neural Network Explorer engine and backpropagation trainer."""

from dnn.activations import (
    ACTIVATION_REGISTRY,
    SUPPORTED_ACTIVATIONS,
    ActivationSpec,
    get_activation_spec,
)
from dnn.architecture import (
    PRESET_ORDER,
    SUPPORTED_BIAS_INITS,
    SUPPORTED_WEIGHT_INITS,
    ArchitectureSpec,
    ArchitectureSummary,
    LayerSpec,
    build_preset_architecture,
)
from dnn.datasets import SUPPORTED_DATASETS, SyntheticDataset, generate_dataset
from dnn.losses import LOSS_FUNCTIONS, SUPPORTED_LOSSES, LossResult, compute_loss
from dnn.model import (
    DeepNeuralNetwork,
    DenseLayer,
    ForwardTrace,
    LayerForwardTrace,
    LayerStats,
)
from dnn.optimizers import (
    SUPPORTED_OPTIMIZERS,
    AdamOptimizer,
    BaseOptimizer,
    LayerUpdateRecord,
    SGDMomentumOptimizer,
    SGDOptimizer,
    build_optimizer,
)
from dnn.trainer import (
    DNNLossPoint,
    DNNTrainingConfig,
    DNNTrainingManager,
    DNNTrainingSnapshot,
    DNNTrainingState,
)

__all__ = [
    "ACTIVATION_REGISTRY",
    "AdamOptimizer",
    "ArchitectureSpec",
    "ArchitectureSummary",
    "BaseOptimizer",
    "DNNLossPoint",
    "DNNTrainingConfig",
    "DNNTrainingManager",
    "DNNTrainingSnapshot",
    "DNNTrainingState",
    "DeepNeuralNetwork",
    "DenseLayer",
    "ForwardTrace",
    "LOSS_FUNCTIONS",
    "LayerForwardTrace",
    "LayerSpec",
    "LayerStats",
    "LayerUpdateRecord",
    "LossResult",
    "PRESET_ORDER",
    "SGDMomentumOptimizer",
    "SGDOptimizer",
    "SUPPORTED_ACTIVATIONS",
    "SUPPORTED_BIAS_INITS",
    "SUPPORTED_DATASETS",
    "SUPPORTED_LOSSES",
    "SUPPORTED_OPTIMIZERS",
    "SUPPORTED_WEIGHT_INITS",
    "SyntheticDataset",
    "build_optimizer",
    "build_preset_architecture",
    "compute_loss",
    "generate_dataset",
    "get_activation_spec",
]
