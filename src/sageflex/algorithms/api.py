"""Small static contracts shared by algorithms and experiment shells."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any, Literal, Protocol, TypeAlias

import chex
from flax import struct
import numpy as np

from ..envs.tools.differentiability import DifferentiabilitySignature
from ..envs.tools.interface import SAGEflexEnv, validate_env
from ..envs.types import ArraySpec, TimeStep


EpisodeBatch: TypeAlias = Mapping[str, Mapping[str, chex.Array]]
AgentActions: TypeAlias = dict[str, chex.Array]
LearnerState: TypeAlias = Any
PolicyState: TypeAlias = Any


@dataclass(frozen=True, slots=True)
class DifferentiabilityRequirements:
    """Certified derivative paths required before building a learner."""

    directions: tuple[str, ...] = ()
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    parameters: tuple[str, ...] = ()

    @property
    def is_required(self) -> bool:
        """Whether the learner differentiates through the environment."""
        return bool(
            self.directions or self.inputs or self.outputs or self.parameters
        )


@dataclass(frozen=True, slots=True)
class AlgorithmCapabilities:
    """Static environment shapes and modes supported by one algorithm."""

    action_types: tuple[str, ...]
    observation_rank: int
    action_rank: int
    requires_homogeneous_observations: bool
    requires_homogeneous_actions: bool
    uses_global_observation: bool = False
    uses_recurrent_policy: bool = False
    max_discrete_action_components: int | None = None
    constraint_mode: Literal["soft", "hard"] | None = None
    differentiability: DifferentiabilityRequirements = (
        DifferentiabilityRequirements()
    )
    # An update that must cover exactly one episode cannot report partial
    # returns, so the config resolver rejects a shorter rollout before build.
    requires_full_episode_updates: bool = False


@dataclass(frozen=True, slots=True)
class EnvironmentMetadata:
    """Ordered names and array specs needed to construct a learner or policy."""

    environment_name: str
    network_name: str
    agent_names: tuple[str, ...]
    observation_specs: tuple[ArraySpec, ...]
    action_specs: tuple[ArraySpec, ...]
    global_observation_spec: ArraySpec
    action_type: str
    action_cardinalities: tuple[tuple[int, ...], ...]
    agent_constraint_names: tuple[str, ...]
    global_constraint_names: tuple[str, ...]
    differentiability: DifferentiabilitySignature


@struct.dataclass
class PolicyEpisodeContext:
    """Causal episode identity available before the first policy action.

    Both leaves have ``batch_shape`` and dtype ``int32``. Forecast data is not
    exposed implicitly; a controller that needs forecasts must declare a
    separate information-set contract.
    """

    episode_index: chex.Array
    source_block_id: chex.Array


@struct.dataclass
class PolicyDiagnostics:
    """Agent-major diagnostics in the policy's static name order."""

    agent_diagnostics: chex.Array  # float32 ``(A, *batch_shape, I)``


@struct.dataclass
class TrainingMetrics:
    """Reduced values in the learner's declared static metric order."""

    metric_values: chex.Array  # float32 (M,)


class Policy(Protocol):
    """JAX-PyTree controller independent of optimizer and learner internals.

    Parameter leaves are dynamic JAX values; architecture and metadata fields
    are static PyTree fields. This lets one compiled evaluator accept updated
    parameters without recompiling at every validation boundary.
    """

    diagnostic_names: tuple[str, ...]

    def initial_state(self, batch_shape: tuple[int, ...]) -> PolicyState: ...

    def prepare_episode(
        self,
        policy_state: PolicyState,
        context: PolicyEpisodeContext,
    ) -> PolicyState: ...

    def reset(
        self,
        policy_state: PolicyState,
        episode_start: chex.Array,
    ) -> PolicyState: ...

    def act(
        self,
        policy_state: PolicyState,
        time_step: TimeStep,
        key: chex.PRNGKey,
        *,
        deterministic: bool,
    ) -> tuple[AgentActions, PolicyState, PolicyDiagnostics]: ...


@dataclass(frozen=True, slots=True)
class PolicyArtifact:
    """Inference policy stored as parameter bytes plus its network config."""

    algorithm: str
    parameter_bytes: bytes
    policy_config: Any

    def __post_init__(self) -> None:
        if not self.algorithm:
            raise ValueError("PolicyArtifact.algorithm must be non-empty.")
        if not isinstance(self.parameter_bytes, bytes) or not self.parameter_bytes:
            raise ValueError(
                "PolicyArtifact.parameter_bytes must contain parameter bytes."
            )


@dataclass(frozen=True, slots=True)
class Learner:
    """Algorithm-local functions called at explicit experiment boundaries."""

    total_updates: int
    steps_per_environment_per_update: int
    metric_names: tuple[str, ...]
    initialize: Callable[[chex.PRNGKey], LearnerState]
    update: Callable[
        [LearnerState, EpisodeBatch],
        tuple[LearnerState, TrainingMetrics],
    ]
    build_policy: Callable[[LearnerState], Policy]
    export_policy: Callable[[LearnerState, EnvironmentMetadata], PolicyArtifact]
    serialize_state: Callable[[LearnerState], bytes]
    restore_state: Callable[[LearnerState, bytes], LearnerState]

    def __post_init__(self) -> None:
        if type(self.total_updates) is not int or self.total_updates <= 0:
            raise ValueError("Learner.total_updates must be a positive integer.")
        if (
            type(self.steps_per_environment_per_update) is not int
            or self.steps_per_environment_per_update <= 0
        ):
            raise ValueError(
                "Learner.steps_per_environment_per_update must be a positive "
                "integer."
            )
        if not self.metric_names or len(set(self.metric_names)) != len(
            self.metric_names
        ):
            raise ValueError("Learner.metric_names must be non-empty and unique.")


@dataclass(frozen=True, slots=True)
class TrainingResult:
    """Small host result pointing to the authoritative local run bundle."""

    run_directory: Path
    completed_updates: int
    metric_summary: Mapping[str, float]
    interrupted: bool


@dataclass(frozen=True, slots=True)
class MetricsToTrack:
    """Scalar names an algorithm sends to an optional experiment tracker.

    Leaving both tuples empty sends every learner metric to the optional
    tracker. This is the useful default while an algorithm's metrics change.
    """

    required: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()

    def select(self, metrics: Mapping[str, float]) -> dict[str, float]:
        """Return the declared subset, or every metric when nothing is declared."""
        if not self.required and not self.optional:
            return {name: float(value) for name, value in metrics.items()}
        missing = tuple(name for name in self.required if name not in metrics)
        if missing:
            raise ValueError(
                f"Training metrics are missing tracked fields: {missing}."
            )
        names = (
            *self.required,
            *(name for name in self.optional if name in metrics),
        )
        return {name: float(metrics[name]) for name in names}


@dataclass(frozen=True, slots=True)
class AlgorithmDefinition:
    """One explicit learner construction and policy-loading boundary."""

    name: str
    config_class: type[Any]
    capabilities: AlgorithmCapabilities
    build_learner: Callable[[Any, SAGEflexEnv], Learner]
    load_policy: Callable[[PolicyArtifact, EnvironmentMetadata], Policy]
    decode_policy_config: Callable[[str, Mapping[str, Any]], Any]
    metrics_to_track: MetricsToTrack = MetricsToTrack()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("AlgorithmDefinition.name must be non-empty text.")
        if not isinstance(self.config_class, type):
            raise TypeError("AlgorithmDefinition.config_class must be a class.")
        if not isinstance(self.capabilities, AlgorithmCapabilities):
            raise TypeError(
                "AlgorithmDefinition.capabilities must be AlgorithmCapabilities."
            )
        for field_name in (
            "build_learner",
            "load_policy",
            "decode_policy_config",
        ):
            if not callable(getattr(self, field_name)):
                raise TypeError(f"AlgorithmDefinition.{field_name} must be callable.")
        if not isinstance(self.metrics_to_track, MetricsToTrack):
            raise TypeError(
                "AlgorithmDefinition.metrics_to_track must be MetricsToTrack."
            )


def align_constraint_weights(
    weights: Mapping[str, Any],
    constraint_names: tuple[str, ...],
    *,
    field_name: str,
) -> tuple[float, ...]:
    """Validate named non-negative weights and align missing entries to zero."""
    if not isinstance(weights, Mapping):
        raise TypeError(f"{field_name} must be a mapping.")
    unknown = sorted(set(weights) - set(constraint_names))
    if unknown:
        raise ValueError(f"Unknown {field_name} constraint names: {unknown}.")
    aligned: list[float] = []
    for name in constraint_names:
        value = weights.get(name, 0.0)
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not np.isfinite(float(value))
            or float(value) < 0.0
        ):
            raise ValueError(
                f"{field_name}[{name!r}] must be finite and non-negative."
            )
        aligned.append(float(value))
    return tuple(aligned)


def build_environment_metadata(env: SAGEflexEnv) -> EnvironmentMetadata:
    """Freeze ordered public specs without resetting or sampling the env."""
    validate_env(env)
    signature = env.differentiability_signature

    agent_names = tuple(env.agents)
    observation_by_name = env.observation_spec()
    action_by_name = env.action_spec()
    if tuple(observation_by_name) != agent_names:
        raise ValueError("observation_spec keys must match configured agent order.")
    if tuple(action_by_name) != agent_names:
        raise ValueError("action_spec keys must match configured agent order.")

    if env.action_type == "continuous":
        action_cardinalities = tuple(() for _ in agent_names)
    elif env.action_type == "discrete":
        action_cardinalities = tuple(
            _discrete_cardinalities(env, name, action_by_name[name])
            for name in agent_names
        )
    else:
        raise ValueError(
            f"Unsupported environment action_type={env.action_type!r}."
        )

    return EnvironmentMetadata(
        environment_name=signature.environment,
        network_name=signature.network,
        agent_names=agent_names,
        observation_specs=tuple(
            observation_by_name[name] for name in agent_names
        ),
        action_specs=tuple(action_by_name[name] for name in agent_names),
        global_observation_spec=env.time_step_spec().global_observation,
        action_type=env.action_type,
        action_cardinalities=action_cardinalities,
        agent_constraint_names=tuple(env.agent_constraint_names),
        global_constraint_names=tuple(env.global_constraint_names),
        differentiability=signature,
    )


def _discrete_cardinalities(
    env: SAGEflexEnv,
    agent_name: str,
    action_spec: ArraySpec,
) -> tuple[int, ...]:
    values = np.asarray(env.action_spaces[agent_name].num_categories)
    if values.shape != action_spec.shape or not np.issubdtype(
        values.dtype,
        np.integer,
    ):
        raise ValueError(
            f"Discrete action space for {agent_name!r} must expose integer "
            f"num_categories with shape {action_spec.shape}."
        )
    if values.ndim == 0:
        cardinalities = (int(values.item()),)
    else:
        cardinalities = tuple(int(value) for value in values.tolist())
    if any(value < 2 for value in cardinalities):
        raise ValueError(
            f"Discrete action categories for {agent_name!r} must be >= 2."
        )
    return cardinalities


def validate_capabilities(
    algorithm_name: str,
    capabilities: AlgorithmCapabilities,
    metadata: EnvironmentMetadata,
) -> None:
    """Reject unsupported specs and derivative paths before model tracing."""
    errors: list[str] = []
    if metadata.action_type not in capabilities.action_types:
        errors.append(
            f"action_type={metadata.action_type!r} is unsupported; expected "
            f"one of {capabilities.action_types}"
        )

    for name, spec in zip(
        metadata.agent_names,
        metadata.observation_specs,
        strict=True,
    ):
        if len(spec.shape) != capabilities.observation_rank:
            errors.append(
                f"agent {name!r} observation shape {spec.shape} has rank "
                f"{len(spec.shape)}, expected {capabilities.observation_rank}"
            )
        if np.dtype(spec.dtype) != np.dtype(np.float32):
            errors.append(
                f"agent {name!r} observation dtype is {spec.dtype}, expected float32"
            )

    for name, spec in zip(
        metadata.agent_names,
        metadata.action_specs,
        strict=True,
    ):
        if len(spec.shape) != capabilities.action_rank:
            errors.append(
                f"agent {name!r} action shape {spec.shape} has rank "
                f"{len(spec.shape)}, expected {capabilities.action_rank}"
            )
        expected_dtype = (
            np.float32
            if metadata.action_type == "continuous"
            else np.int32
        )
        if np.dtype(spec.dtype) != np.dtype(expected_dtype):
            errors.append(
                f"agent {name!r} action dtype is {spec.dtype}, expected "
                f"{np.dtype(expected_dtype)}"
            )

    if capabilities.uses_global_observation:
        global_spec = metadata.global_observation_spec
        if len(global_spec.shape) != 1:
            errors.append(
                "global observation must be rank one, got "
                f"shape {global_spec.shape}"
            )
        if np.dtype(global_spec.dtype) != np.dtype(np.float32):
            errors.append(
                "global observation dtype is "
                f"{global_spec.dtype}, expected float32"
            )

    observation_shapes = tuple(spec.shape for spec in metadata.observation_specs)
    action_descriptors = tuple(
        (
            spec.shape,
            np.dtype(spec.dtype).name,
            cardinalities,
        )
        for spec, cardinalities in zip(
            metadata.action_specs,
            metadata.action_cardinalities,
            strict=True,
        )
    )
    if capabilities.requires_homogeneous_observations and len(set(observation_shapes)) > 1:
        errors.append(
            "homogeneous observations are required: "
            + _format_agent_shapes(metadata.agent_names, observation_shapes)
        )
    if capabilities.requires_homogeneous_actions and len(set(action_descriptors)) > 1:
        errors.append(
            "homogeneous action specifications are required: "
            + ", ".join(
                f"{name}={descriptor}"
                for name, descriptor in zip(
                    metadata.agent_names,
                    action_descriptors,
                    strict=True,
                )
            )
        )

    max_components = capabilities.max_discrete_action_components
    if metadata.action_type == "discrete" and max_components is not None:
        offending = tuple(
            f"{name}={spec.shape[0]}"
            for name, spec in zip(
                metadata.agent_names,
                metadata.action_specs,
                strict=True,
            )
            if len(spec.shape) == 1 and spec.shape[0] > max_components
        )
        if offending:
            errors.append(
                f"discrete action components exceed {max_components}: "
                + ", ".join(offending)
            )

    requirements = capabilities.differentiability
    if requirements.is_required:
        signature = metadata.differentiability
        if signature.status != "certified":
            errors.append(
                f"differentiability certificate {signature.certification_id!r} "
                f"is pending: {signature.reason}"
            )
        _append_missing_derivative_requirements(
            errors,
            "directions",
            requirements.directions,
            signature.derivative_directions,
        )
        _append_missing_derivative_requirements(
            errors,
            "inputs",
            requirements.inputs,
            signature.derivative_inputs,
        )
        _append_missing_derivative_requirements(
            errors,
            "outputs",
            requirements.outputs,
            signature.derivative_outputs,
        )
        _append_missing_derivative_requirements(
            errors,
            "parameters",
            requirements.parameters,
            signature.derivative_parameters,
        )

    if errors:
        details = "\n".join(f"- {error}" for error in errors)
        raise ValueError(
            f"Algorithm {algorithm_name!r} is incompatible with environment "
            f"{metadata.environment_name!r}:\n{details}"
        )


def _append_missing_derivative_requirements(
    errors: list[str],
    requirement_kind: str,
    required: tuple[str, ...],
    available: tuple[str, ...],
) -> None:
    missing = tuple(name for name in required if name not in available)
    if missing:
        errors.append(f"missing derivative {requirement_kind} {missing}")


def _format_agent_shapes(
    names: tuple[str, ...],
    shapes: tuple[tuple[int, ...], ...],
) -> str:
    return ", ".join(
        f"{name}={shape}"
        for name, shape in zip(names, shapes, strict=True)
    )
