"""Small public contracts for project-local SAGEflex algorithms."""

from .api import (
    AlgorithmCapabilities,
    AlgorithmDefinition,
    PolicyEpisodeContext,
    DifferentiabilityRequirements,
    EnvironmentMetadata,
    EpisodeBatch,
    Learner,
    Policy,
    PolicyArtifact,
    PolicyDiagnostics,
    MetricsToTrack,
    TrainingMetrics,
    align_constraint_weights,
    build_environment_metadata,
    validate_capabilities,
)
from .config import BaseTrainingConfig
from .primal_dual import (
    ConstraintSchedule,
    resolve_constraint_schedule,
    reward_penalties,
    update_multipliers,
)

__all__ = (
    "AlgorithmCapabilities",
    "AlgorithmDefinition",
    "BaseTrainingConfig",
    "ConstraintSchedule",
    "PolicyEpisodeContext",
    "DifferentiabilityRequirements",
    "EnvironmentMetadata",
    "EpisodeBatch",
    "Learner",
    "Policy",
    "PolicyArtifact",
    "PolicyDiagnostics",
    "MetricsToTrack",
    "TrainingMetrics",
    "align_constraint_weights",
    "build_environment_metadata",
    "resolve_constraint_schedule",
    "reward_penalties",
    "update_multipliers",
    "validate_capabilities",
)
