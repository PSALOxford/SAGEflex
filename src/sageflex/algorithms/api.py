"""Static contracts shared by algorithms and the experiment runner."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
import re
from typing import Any, Literal, Protocol, TypeAlias, cast

import chex
from flax import struct
import numpy as np

from ..envs.tools.interface import SAGEflexEnv, validate_env
from ..envs.types import ArraySpec, TimeStep


EpisodeBatch: TypeAlias = Mapping[str, Mapping[str, chex.Array]]
AgentActions: TypeAlias = dict[str, chex.Array]
LearnerState: TypeAlias = Any
PolicyState: TypeAlias = Any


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
    """One update's values in static metric order; JAX transforms add axes."""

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
    """Algorithm-local functions called at explicit experiment boundaries.

    ``initialize(key)`` and ``update(state, profiles)`` are pure JAX functions.
    The runner calls updates from Python and uses ``vmap`` for parallel seeds.
    State structure, shapes and dtypes stay fixed across updates. Store RNG keys,
    optimizer state and any replay buffer in the state, not in mutable Python
    attributes. Initialization
    uses the supplied key rather than a seed captured during construction.

    ``build_policy`` and ``export_policy`` receive the current learner state
    without a runner-wide host copy. It may contain host arrays after checkpoint
    restoration. Select inference parameters before serializing a policy;
    only resumable checkpoints need the full state on the host.
    """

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
    build_learner: Callable[[Any, SAGEflexEnv], Learner]
    load_policy: Callable[[PolicyArtifact, EnvironmentMetadata], Policy]
    decode_policy_config: Callable[[str, Mapping[str, Any]], Any]
    constraint_mode: Literal["soft", "hard"]
    requires_complete_episodes: bool = True
    metrics_to_track: MetricsToTrack = MetricsToTrack()

    def __post_init__(self) -> None:
        if (
            not isinstance(self.name, str)
            or re.fullmatch(r"[a-z][a-z0-9_-]*", self.name) is None
        ):
            raise ValueError(
                "AlgorithmDefinition.name must match '[a-z][a-z0-9_-]*'."
            )
        if not isinstance(self.config_class, type):
            raise TypeError("AlgorithmDefinition.config_class must be a class.")
        if self.constraint_mode not in ("soft", "hard"):
            raise ValueError(
                "AlgorithmDefinition.constraint_mode must be 'soft' or 'hard'."
            )
        if type(self.requires_complete_episodes) is not bool:
            raise TypeError(
                "AlgorithmDefinition.requires_complete_episodes must be bool."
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


def require_algorithm_definition(value: Any) -> AlgorithmDefinition:
    """Validate one directly referenced, reproducible algorithm definition."""
    if not isinstance(value, AlgorithmDefinition):
        raise TypeError("config.algorithm must be an AlgorithmDefinition.")
    for field_name in (
        "config_class",
        "build_learner",
        "load_policy",
        "decode_policy_config",
    ):
        callable_value = getattr(value, field_name)
        module = getattr(callable_value, "__module__", "")
        qualified_name = getattr(callable_value, "__qualname__", "")
        if not module or not qualified_name or "<locals>" in qualified_name:
            raise TypeError(
                f"config.algorithm.{field_name} must be defined at module "
                "level so its source can be reproduced."
            )
    return value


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
        environment_name=type(env).__name__,
        network_name=env.network_name,
        agent_names=agent_names,
        observation_specs=tuple(
            observation_by_name[name] for name in agent_names
        ),
        action_specs=tuple(action_by_name[name] for name in agent_names),
        global_observation_spec=cast(
            ArraySpec,
            env.time_step_spec().global_observation,
        ),
        action_type=env.action_type,
        action_cardinalities=action_cardinalities,
        agent_constraint_names=tuple(env.agent_constraint_names),
        global_constraint_names=tuple(env.global_constraint_names),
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
