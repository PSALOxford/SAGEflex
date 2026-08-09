"""Small public contracts for project-local SAGEflex algorithms."""

from .api import (
    AlgorithmCapabilities,
    AlgorithmEntry,
    ControllerContext,
    DifferentiabilityRequirements,
    EnvMetadata,
    EpisodeBatch,
    Learner,
    Policy,
    PolicyArtifact,
    PolicyInfo,
    TrackingMetrics,
    TrainMetrics,
    align_constraint_weights,
    build_env_metadata,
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
    "AlgorithmEntry",
    "BaseTrainingConfig",
    "ConstraintSchedule",
    "ControllerContext",
    "DifferentiabilityRequirements",
    "EnvMetadata",
    "EpisodeBatch",
    "Learner",
    "Policy",
    "PolicyArtifact",
    "PolicyInfo",
    "TrackingMetrics",
    "TrainMetrics",
    "align_constraint_weights",
    "build_env_metadata",
    "resolve_constraint_schedule",
    "reward_penalties",
    "update_multipliers",
    "validate_capabilities",
)
