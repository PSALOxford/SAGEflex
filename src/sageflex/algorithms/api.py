"""Static contracts shared by algorithms and the experiment runner."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TypeAlias, cast

import chex
from flax import struct
import numpy as np

from sageflex.env_tools.interface import SAGEflexEnv
from ..envs.types import ArraySpec, ArrayTimeStep, TimeStep

if TYPE_CHECKING:
    from sageflex.evaluation.validation import ValidationSelection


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

    def act_arrays(
        self,
        policy_state: PolicyState,
        time_step: ArrayTimeStep,
        key: chex.PRNGKey,
        *,
        deterministic: bool,
    ) -> tuple[chex.Array, PolicyState, PolicyDiagnostics]:
        """Return flat agent-order actions, next policy state and diagnostics.

        Actions have shape ``(*batch, sum(U_agent))``. Continuous components
        are float32; categorical components are int32. This is the numerical
        inference path used by evaluation. ``act`` only formats dictionaries.
        """
        ...


@dataclass(frozen=True, slots=True)
class PolicyArtifact:
    """Inference policy stored as parameter bytes plus its network config."""

    algorithm: str
    parameter_bytes: bytes
    policy_config: Any


@dataclass(frozen=True, slots=True)
class Learner:
    """Algorithm-local functions called at explicit experiment boundaries.

    ``initialize(key)`` and ``update(state, profiles)`` are pure JAX functions.
    The algorithm learning loop calls updates and may vmap independent seeds.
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

    episode_batch_size: int | None = None
    """Episode batch size for gradient accumulation; None uses num_parallel_envs.

    This is the resolved value of the algorithm config's episode_batch_size.
    Algorithms may process episodes in smaller parallel groups. The runner
    supplies one complete batch for accumulation and advances one update counter. The config
    remains the source for saved-run input shapes during evaluation.
    """

    rollout_episode_length: int | None = None
    """Horizon for algorithms that carry short rollouts across updates.

    A profile batch is consumed only after this horizon. ``None`` means each
    update consumes a new batch. The runner excludes padded tail steps from
    its sample counter.
    """


@dataclass(frozen=True, slots=True)
class TrainingResult:
    """Host-side summary returned by ``sageflex.train``.

    Attributes
    ----------
    run_directory : pathlib.Path
        Saved config, checkpoints, selected policy, metrics and provenance.
    completed_updates : int
        Number of completed learner updates, not optimizer steps or episodes.
    metric_summary : mapping of str to float
        Final recorded training metrics in the algorithm's declared names.
    interrupted : bool
        Whether the learning loop marked the run as interrupted. This field
        does not promise recovery from arbitrary process interruption.
    selected_step : int
        Learner update of the policy used by evaluation, including update zero.
    aggregate : ValidationSelection or None
        Validation means for the selected policy. The common metrics have
        the same names as in evaluation.aggregate. None without validation.
    wall_time_seconds : float
        Elapsed time for this training segment, including validation.
    validation_score : float or None
        Selected policy's mean validation return for reward ranking or mean
        economic cost for constraint ranking. None without validation.
    constraint_violation : float or None
        Selected policy's normalized validation violation, averaged across
        seeds for reward or maximized across seed means for constraint.
        None without validation.
    """

    run_directory: Path
    completed_updates: int
    metric_summary: Mapping[str, float]
    interrupted: bool
    selected_step: int
    aggregate: ValidationSelection | None
    wall_time_seconds: float

    @property
    def validation_score(self) -> float | None:
        return self.aggregate.score if self.aggregate is not None else None

    @property
    def constraint_violation(self) -> float | None:
        if self.aggregate is None:
            return None
        return self.aggregate.normalized_constraint_violation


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
        names = (
            *self.required,
            *(name for name in self.optional if name in metrics),
        )
        return {name: float(metrics[name]) for name in names}


@dataclass(frozen=True, slots=True)
class AlgorithmDefinition:
    """Algorithm-owned learning, learner construction and policy loading."""

    name: str
    config_class: type[Any]
    learn: Callable[..., tuple[TrainingResult, ...]]
    build_learner: Callable[[Any, SAGEflexEnv], Learner]
    load_policy: Callable[[PolicyArtifact, EnvironmentMetadata], Policy]
    decode_policy_config: Callable[[str, Mapping[str, Any]], Any]
    primal_dual: bool
    requires_complete_episodes: bool = True
    metrics_to_track: MetricsToTrack = MetricsToTrack()


def align_constraint_weights(
    weights: Mapping[str, Any],
    constraint_names: tuple[str, ...],
) -> tuple[float, ...]:
    """Align configured weights to constraint order; missing entries are zero."""
    return tuple(float(weights.get(name, 0.0)) for name in constraint_names)


def build_environment_metadata(env: SAGEflexEnv) -> EnvironmentMetadata:
    """Freeze ordered specs from a built environment without resetting it.

    Read specs in agent order and record categorical action sizes.
    """
    agent_names = tuple(env.agents)
    observation_by_name = env.observation_spec()
    action_by_name = env.action_spec()
    if env.action_type == "continuous":
        action_cardinalities = tuple(() for _ in agent_names)
    elif env.action_type == "discrete":
        action_cardinalities = tuple(
            tuple(
                int(value)
                for value in np.atleast_1d(env.action_spaces[name].num_categories)
            )
            for name in agent_names
        )
    else:
        raise ValueError(f"Unsupported environment action_type={env.action_type!r}.")

    return EnvironmentMetadata(
        environment_name=type(env).__name__,
        network_name=env.network_name,
        agent_names=agent_names,
        observation_specs=tuple(observation_by_name[name] for name in agent_names),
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
