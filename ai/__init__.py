"""NEAT-Python neuroevolution engine and training management package."""

from ai.champion_manager import ChampionManager, ChampionRecord
from ai.evolution import (
    EvolutionReporter,
    GenerationStats,
    MutationActivitySummary,
    OffspringMutationDetail,
    SpeciesSummary,
)
from ai.fitness import FitnessTracker
from ai.genome_controller import GenomeController
from ai.live_demo import DemoGenomeCandidate, LiveAIDemoSession, LiveDemoTelemetry
from ai.neat_engine import NeatEngine
from ai.network_adapter import ConnectionInfo, NetworkAdapter, NetworkSnapshot, NodeInfo
from ai.population_manager import PopulationManager
from ai.training_config import (
    NeatConfigValidationError,
    TrainingConfig,
    load_and_validate_neat_config,
)
from ai.training_manager import TrainingManager
from ai.training_statistics import (
    EvolutionEvent,
    FailureRecord,
    GenomeTelemetry,
    TrainingSnapshot,
    TrainingState,
    TrainingStatisticsStore,
)

__all__ = [
    "ChampionManager",
    "ChampionRecord",
    "ConnectionInfo",
    "DemoGenomeCandidate",
    "EvolutionEvent",
    "EvolutionReporter",
    "FailureRecord",
    "FitnessTracker",
    "GenerationStats",
    "GenomeController",
    "GenomeTelemetry",
    "LiveAIDemoSession",
    "LiveDemoTelemetry",
    "MutationActivitySummary",
    "NeatConfigValidationError",
    "NeatEngine",
    "NetworkAdapter",
    "NetworkSnapshot",
    "NodeInfo",
    "OffspringMutationDetail",
    "PopulationManager",
    "SpeciesSummary",
    "TrainingConfig",
    "TrainingManager",
    "TrainingSnapshot",
    "TrainingState",
    "TrainingStatisticsStore",
    "load_and_validate_neat_config",
]
