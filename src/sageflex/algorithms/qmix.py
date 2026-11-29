"""Feed-forward QMIX with exact-shape local policies and JAX replay.

Reading order: local Q networks and monotonic mixer, rollout, replay, Bellman
loss, update, inference policy, and algorithm definitions.

References
----------
Rashid et al. (2018), QMIX:
https://proceedings.mlr.press/v80/rashid18a.html.
This implementation uses feed-forward agents, not the recurrent agent networks
used in the paper's StarCraft experiments.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from numbers import Real
from typing import Any, ClassVar

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization, struct
from flax.linen.initializers import constant, orthogonal

from collections.abc import Sequence
from contextlib import ExitStack
from functools import partial
import time
from typing import TYPE_CHECKING, cast
from sageflex.algorithms.api import TrainingResult

if TYPE_CHECKING:
    from sageflex.algorithm_tools.training import TrainingRun

from sageflex.algorithms.api import (
    AlgorithmDefinition,
    PolicyEpisodeContext,
    EnvironmentMetadata,
    EpisodeBatch,
    Learner,
    PolicyArtifact,
    PolicyDiagnostics,
    MetricsToTrack,
    TrainingMetrics,
    build_environment_metadata,
)
from sageflex.algorithms.config import BaseTrainingConfig
from sageflex.env_tools.parallel import environment_batch_functions
from sageflex.algorithms.primal_dual import (
    resolve_constraint_schedule,
    reward_penalties,
    update_multipliers,
)

from sageflex.algorithm_tools.checkpoints import (
    restore_learner_state,
    serialize_learner_state,
)
from sageflex.agents.batching import (
    array_policy_time_step,
    agent_action_dict,
    ExecutionGroup,
    build_execution_groups,
    flatten_group_actions,
    group_component_indices,
    group_observations,
    group_rngs,
    parameter_group_labels,
    stack_group_scalars_in_agent_order,
)
from sageflex.algorithm_tools.rollout import (
    episode_next_time_indices,
    masked_mean,
    select_environment_rows,
    slice_episode_step,
    zero_inactive_rows,
)


ALGORITHM_NAME = "qmix"
PRIMAL_DUAL_ALGORITHM_NAME = "prdl-qmix"

QMIX_METRICS_TO_TRACK = MetricsToTrack(
    required=(
        "cost",
        "normalized_constraint_violation_mean",
        "td_loss",
        "epsilon",
        "replay_size",
    ),
    optional=("episode_return_mean", "rollout_return_mean", "q_tot_mean"),
)


@dataclass(frozen=True)
class _QMixConfig(BaseTrainingConfig):
    """Neural, exploration, replay, and target-network choices."""

    network_name: str = "hems"
    steps_per_environment_per_update: int = 96
    """Maximum steps per environment per update; continue until episode end."""
    gamma: float = 0.9999
    """Bellman-target discount factor."""
    hidden_dims: tuple[int, ...] = field(kw_only=True)
    """Ordered agent Q-network hidden widths; does not change the mixer."""
    mixer_embedding_dim: int = 32
    mixer_hypernet_hidden_dim: int = 64
    agent_parameter_groups: dict[str, str] = field(default_factory=dict)
    max_joint_actions: int = 256
    replay_capacity: int = 98_304
    replay_batch_size: int = 4096
    learning_starts: int = 4096
    gradient_steps_per_update: int = 4
    n_step: int = 1
    """Maximum transitions per Bellman target, capped at the rollout boundary.

    A nonterminal tail bootstraps from its last available next observation;
    environment termination or truncation still suppresses bootstrapping.
    """
    target_update_interval: int = 20
    target_tau: float = 1.0
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_anneal_updates: int = 400
    evaluation_epsilon: float = 0.05


@dataclass(frozen=True)
class TrainingConfig(_QMixConfig):
    """Fixed-penalty QMIX experiment configuration."""

    training_updates: int = 500


@dataclass(frozen=True)
class PrimalDualTrainingConfig(_QMixConfig):
    """QMIX with projected dual-ascent constraint multipliers."""

    dual_updates: int = 20
    policy_updates_per_dual_update: int = 25
    dual_learning_rates: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class QMixPolicyConfig:
    """Architecture and explicit sharing needed for inference."""

    hidden_dims: tuple[int, ...]
    evaluation_epsilon: float
    parameter_group_labels: tuple[str | None, ...]


# Networks -------------------------------------------------------------------


def _bounded_features(values: jax.Array) -> jax.Array:
    """Keep physical urgency features from amplifying mixer products."""
    return jnp.tanh(values)


class AgentQNetwork(nn.Module):
    """One decentralized local action-value network."""

    num_joint_actions: int
    hidden_dims: tuple[int, ...]

    @nn.compact
    def __call__(self, observation: jax.Array) -> jax.Array:
        features = _bounded_features(observation)
        hidden = features
        for width in self.hidden_dims:
            hidden = nn.Dense(
                width,
                kernel_init=orthogonal(jnp.sqrt(2.0)),
                bias_init=constant(0.0),
            )(hidden)
            hidden = nn.relu(hidden)
        return nn.Dense(
            self.num_joint_actions,
            kernel_init=orthogonal(0.01),
            bias_init=constant(0.0),
        )(hidden)


class HyperNetwork(nn.Module):
    """Generate one state-conditioned mixer weight tensor."""

    hidden_width: int
    output_dim: int

    @nn.compact
    def __call__(self, global_observation: jax.Array) -> jax.Array:
        hidden = nn.Dense(
            self.hidden_width,
            kernel_init=orthogonal(1.0),
            bias_init=constant(0.0),
        )(global_observation)
        hidden = nn.relu(hidden)
        return nn.Dense(
            self.output_dim,
            kernel_init=orthogonal(0.1),
            bias_init=constant(0.0),
        )(hidden)


class QMixer(nn.Module):
    """Monotonic state-conditioned mapping from local Q values to Q_tot."""

    num_agents: int
    embedding_dim: int
    hypernet_hidden_dim: int

    @nn.compact
    def __call__(
        self,
        agent_q_values: jax.Array,
        global_observation: jax.Array,
    ) -> jax.Array:
        leading_shape = agent_q_values.shape[:-1]
        state_features = _bounded_features(global_observation)
        w1 = jnp.abs(
            HyperNetwork(
                self.hypernet_hidden_dim,
                self.num_agents * self.embedding_dim,
            )(state_features)
        ).reshape(leading_shape + (self.num_agents, self.embedding_dim))
        b1 = nn.Dense(
            self.embedding_dim,
            kernel_init=orthogonal(0.1),
            bias_init=constant(0.0),
        )(state_features)
        hidden = nn.elu(jnp.einsum("...a,...ae->...e", agent_q_values, w1) + b1)

        w2 = jnp.abs(
            HyperNetwork(
                self.hypernet_hidden_dim,
                self.embedding_dim,
            )(state_features)
        )
        baseline_hidden = nn.Dense(
            self.embedding_dim,
            kernel_init=orthogonal(1.0),
            bias_init=constant(0.0),
        )(state_features)
        baseline_hidden = nn.relu(baseline_hidden)
        baseline = nn.Dense(
            1,
            kernel_init=orthogonal(0.01),
            bias_init=constant(0.0),
        )(baseline_hidden)
        return jnp.einsum("...e,...e->...", hidden, w2) + jnp.squeeze(baseline, axis=-1)


def _joint_action_count(cardinalities: tuple[int, ...]) -> int:
    return math.prod(cardinalities)


def _encode_joint_action(
    actions: jax.Array,
    cardinalities: tuple[int, ...],
) -> jax.Array:
    """Encode ``(..., D)`` factored categories as one local joint action."""
    index = jnp.zeros(actions.shape[:-1], dtype=jnp.int32)
    for component, cardinality in enumerate(cardinalities):
        index = index * cardinality + actions[..., component].astype(jnp.int32)
    return index


def _decode_joint_action(
    joint_action: jax.Array,
    cardinalities: tuple[int, ...],
) -> jax.Array:
    """Decode one local joint action into the environment's exact vector."""
    remaining = joint_action.astype(jnp.int32)
    components: list[jax.Array] = []
    for cardinality in reversed(cardinalities):
        components.append(remaining % cardinality)
        remaining = remaining // cardinality
    return jnp.stack(tuple(reversed(components)), axis=-1).astype(jnp.int32)


def _build_agent_network(
    hidden_dims: tuple[int, ...],
    group: ExecutionGroup,
) -> AgentQNetwork:
    return AgentQNetwork(
        num_joint_actions=_joint_action_count(group.action_cardinalities),
        hidden_dims=hidden_dims,
    )


def _initial_agent_parameters(
    network: AgentQNetwork,
    group: ExecutionGroup,
    key: jax.Array,
) -> Any:
    keys = jax.random.split(key, group.num_parameter_sets)
    dummy = jnp.zeros((group.observation_dim,), dtype=jnp.float32)
    return jax.vmap(network.init, in_axes=(0, None))(keys, dummy)


def _apply_agent_network(
    network: AgentQNetwork,
    parameters: Any,
    observations: jax.Array,
    parameter_set_indices: tuple[int, ...],
) -> jax.Array:
    """Return ``(A_group, ..., J_group)`` local Q values."""
    # Shared occurrences contribute through the exact chain-rule gradient of
    # the single team Bellman loss; unlike PPO, there are no per-agent losses.
    if len(parameter_set_indices) > 1 and len(set(parameter_set_indices)) == 1:
        shared = jax.tree.map(lambda value: value[0], parameters)
        return network.apply(shared, observations)
    indices = jnp.asarray(parameter_set_indices, dtype=jnp.int32)
    # Flax restores NumPy leaves; keep indexing JAX-native when JIT captures them.
    by_agent = jax.tree.map(lambda value: jnp.asarray(value)[indices], parameters)
    return jax.vmap(network.apply)(by_agent, observations)


def _epsilon_greedy(
    q_values: jax.Array,
    key: jax.Array,
    epsilon: jax.Array,
) -> jax.Array:
    random_key, explore_key = jax.random.split(key)
    greedy = jnp.argmax(q_values, axis=-1).astype(jnp.int32)
    random_actions = jax.random.randint(
        random_key,
        greedy.shape,
        minval=0,
        maxval=q_values.shape[-1],
        dtype=jnp.int32,
    )
    explore = jax.random.uniform(explore_key, greedy.shape) < epsilon
    return jnp.where(explore, random_actions, greedy)


# Rollout and replay ---------------------------------------------------------


@struct.dataclass
class QMixRolloutState:
    env_state: Any
    observations: dict[str, jax.Array]  # group -> float32 (A_group, B, O)
    global_observation: jax.Array  # float32 (B, S)
    active: jax.Array  # bool (B,)
    rng: jax.Array


@struct.dataclass
class QMixTransition:
    observations: dict[str, jax.Array]  # group -> (T, A_group, B, O)
    next_observations: dict[str, jax.Array]
    actions: dict[str, jax.Array]  # group -> int32 (T, A_group, B)
    global_observation: jax.Array  # (T, B, S)
    next_global_observation: jax.Array
    base_reward: jax.Array  # mean agent base reward, (T, B)
    penalty_features: jax.Array  # mean-agent then global violations, (T, B, C)
    dual_violations: jax.Array  # summed-agent then global violations, (T, B, C)
    discount: jax.Array  # (T, B)
    valid: jax.Array  # bool (T, B)
    cost: jax.Array  # physical system cost, (T, B)


def _shift_time(values: jax.Array, offset: int) -> jax.Array:
    """Shift a rollout leaf toward the current transition and zero its tail."""
    if offset == 0:
        return values
    padding = jnp.zeros((offset,) + values.shape[1:], dtype=values.dtype)
    return jnp.concatenate((values[offset:], padding), axis=0)


def _n_step_transition(
    trajectory: QMixTransition,
    *,
    gamma: float,
    n_step: int,
) -> QMixTransition:
    """Replace one-step replay targets by the explicit n-step Bellman terms."""
    discounted_base_reward = jnp.zeros_like(trajectory.base_reward)
    discounted_penalties = jnp.zeros_like(trajectory.penalty_features)
    continuation = jnp.ones_like(trajectory.discount)
    gamma_value = jnp.asarray(gamma, dtype=jnp.float32)
    time_indices = jnp.arange(trajectory.discount.shape[0])
    target_steps = jnp.minimum(n_step, trajectory.discount.shape[0] - time_indices)
    last_indices = time_indices + target_steps - 1

    for offset in range(n_step):
        weight = continuation * gamma_value**offset
        discounted_base_reward += weight * _shift_time(trajectory.base_reward, offset)
        discounted_penalties += weight[..., None] * _shift_time(
            trajectory.penalty_features, offset
        )
        # Missing future samples are not terminal transitions. Retain the
        # discount accumulated over the available part of this rollout.
        available = (offset < target_steps)[:, None]
        continuation *= jnp.where(
            available, _shift_time(trajectory.discount, offset), 1.0
        )

    return trajectory.replace(
        next_observations=jax.tree.map(
            lambda value: value[last_indices],
            trajectory.next_observations,
        ),
        next_global_observation=trajectory.next_global_observation[last_indices],
        base_reward=discounted_base_reward,
        penalty_features=discounted_penalties,
        # _bellman_loss contributes the remaining leading factor of gamma.
        discount=continuation * gamma_value ** (target_steps[:, None] - 1),
    )


@struct.dataclass
class QMixReplayState:
    observations: dict[str, jax.Array]  # group -> (R, A_group, O)
    next_observations: dict[str, jax.Array]
    actions: dict[str, jax.Array]  # group -> int32 (R, A_group)
    global_observation: jax.Array  # (R, S)
    next_global_observation: jax.Array
    base_reward: jax.Array  # (R,)
    penalty_features: jax.Array  # (R, C)
    discount: jax.Array  # (R,)
    valid: jax.Array  # bool (R,)
    position: jax.Array  # int32 scalar
    size: jax.Array  # int32 scalar


@struct.dataclass
class QMixReplayBatch:
    observations: dict[str, jax.Array]
    next_observations: dict[str, jax.Array]
    actions: dict[str, jax.Array]
    global_observation: jax.Array
    next_global_observation: jax.Array
    base_reward: jax.Array
    penalty_features: jax.Array
    discount: jax.Array
    valid: jax.Array


@struct.dataclass
class QMixLearnerState:
    params: Any
    target_params: Any
    opt_state: Any
    replay: QMixReplayState
    constraint_multipliers: jax.Array
    rng: jax.Array
    update_count: jax.Array
    rollout_state: QMixRolloutState | None = None


def _flatten_time_and_environment_axes(values: jax.Array) -> jax.Array:
    """Convert ``(T, B, ...)`` to ``(B*T, ...)``."""
    swapped = jnp.swapaxes(values, 0, 1)
    return swapped.reshape((swapped.shape[0] * swapped.shape[1],) + swapped.shape[2:])


def _flatten_time_agent_and_environment_axes(values: jax.Array) -> jax.Array:
    """Convert ``(T, A, B, ...)`` to ``(B*T, A, ...)``."""
    axes = (2, 0, 1, *range(3, values.ndim))
    transposed = jnp.transpose(values, axes)
    return transposed.reshape(
        (transposed.shape[0] * transposed.shape[1],) + transposed.shape[2:]
    )


def _replay_add(
    replay: QMixReplayState,
    trajectory: QMixTransition,
    capacity: int,
) -> QMixReplayState:
    observations = jax.tree.map(
        _flatten_time_agent_and_environment_axes, trajectory.observations
    )
    count = next(iter(observations.values())).shape[0]
    positions = (replay.position + jnp.arange(count, dtype=jnp.int32)) % capacity

    def write(storage, values):
        return storage.at[positions].set(values)

    return replay.replace(
        observations=jax.tree.map(write, replay.observations, observations),
        next_observations=jax.tree.map(
            write,
            replay.next_observations,
            jax.tree.map(
                _flatten_time_agent_and_environment_axes,
                trajectory.next_observations,
            ),
        ),
        actions=jax.tree.map(
            write,
            replay.actions,
            jax.tree.map(_flatten_time_agent_and_environment_axes, trajectory.actions),
        ),
        global_observation=write(
            replay.global_observation,
            _flatten_time_and_environment_axes(trajectory.global_observation),
        ),
        next_global_observation=write(
            replay.next_global_observation,
            _flatten_time_and_environment_axes(trajectory.next_global_observation),
        ),
        base_reward=write(
            replay.base_reward,
            _flatten_time_and_environment_axes(trajectory.base_reward),
        ),
        penalty_features=write(
            replay.penalty_features,
            _flatten_time_and_environment_axes(trajectory.penalty_features),
        ),
        discount=write(
            replay.discount,
            _flatten_time_and_environment_axes(trajectory.discount),
        ),
        valid=write(
            replay.valid,
            _flatten_time_and_environment_axes(trajectory.valid),
        ),
        position=(replay.position + count) % capacity,
        size=jnp.minimum(capacity, replay.size + count),
    )


def _replay_sample(
    replay: QMixReplayState,
    key: jax.Array,
    batch_size: int,
) -> QMixReplayBatch:
    indices = jax.random.randint(
        key,
        (batch_size,),
        minval=0,
        maxval=replay.size,
        dtype=jnp.int32,
    )
    return QMixReplayBatch(
        observations=jax.tree.map(lambda value: value[indices], replay.observations),
        next_observations=jax.tree.map(
            lambda value: value[indices], replay.next_observations
        ),
        actions=jax.tree.map(lambda value: value[indices], replay.actions),
        global_observation=replay.global_observation[indices],
        next_global_observation=replay.next_global_observation[indices],
        base_reward=replay.base_reward[indices],
        penalty_features=replay.penalty_features[indices],
        discount=replay.discount[indices],
        valid=replay.valid[indices],
    )


# Learner --------------------------------------------------------------------


class QMixLearner:
    """Collect a rollout, store its transitions, and update feed-forward QMIX."""

    def __init__(self, config: _QMixConfig, env: Any):
        self.config = config
        self.env = env
        self.rollouts_per_episode = (
            env.episode_length + config.steps_per_environment_per_update - 1
        ) // config.steps_per_environment_per_update
        self.env_state_spec = env.state_spec() if self.rollouts_per_episode > 1 else None
        self.metadata = build_environment_metadata(env)
        self.algorithm_name = config.algorithm_name
        if self.metadata.action_type != "discrete":
            raise ValueError(
                f"{self.algorithm_name} requires a discrete-action environment."
            )
        if config.action_type != self.metadata.action_type:
            raise ValueError(
                "config.action_type must match the built environment: "
                f"{config.action_type!r} != {self.metadata.action_type!r}."
            )
        self._validate_config()

        self.agent_names = self.metadata.agent_names
        self.num_agents = len(self.agent_names)
        self.parameter_group_labels = parameter_group_labels(
            self.agent_names,
            config.agent_parameter_groups,
        )
        self.execution_groups = build_execution_groups(
            self.metadata,
            self.parameter_group_labels,
        )
        for group in self.execution_groups:
            count = _joint_action_count(group.action_cardinalities)
            if count > config.max_joint_actions:
                raise ValueError(
                    f"Agent group {group.key!r} has {count} local joint actions; "
                    f"max_joint_actions={config.max_joint_actions}. Reduce action "
                    "components/bins or raise the explicit experiment limit."
                )

        self.agent_networks = tuple(
            _build_agent_network(config.hidden_dims, group)
            for group in self.execution_groups
        )
        self.mixer = QMixer(
            num_agents=self.num_agents,
            embedding_dim=config.mixer_embedding_dim,
            hypernet_hidden_dim=config.mixer_hypernet_hidden_dim,
        )
        self.observation_component_indices = group_component_indices(
            self.metadata.observation_specs, self.execution_groups
        )
        self.action_component_indices = group_component_indices(
            self.metadata.action_specs, self.execution_groups
        )
        self.agent_constraint_names = self.metadata.agent_constraint_names
        self.global_constraint_names = self.metadata.global_constraint_names
        self.all_constraint_names = (
            *self.agent_constraint_names,
            *self.global_constraint_names,
        )
        self.constraint_denoms = jnp.asarray(
            [env.agent_constraint_denoms[name] for name in self.agent_constraint_names]
            + [1.0] * len(self.global_constraint_names),
            dtype=jnp.float32,
        )
        self.constraint_schedule = resolve_constraint_schedule(
            config,
            self.all_constraint_names,
        )
        self.optimizer = optax.chain(
            optax.clip_by_global_norm(config.max_gradient_norm),
            optax.adam(config.learning_rate, eps=1e-5),
        )
        return_metric = (
            "episode_return_mean"
            if config.steps_per_environment_per_update == env.episode_length
            else "rollout_return_mean"
        )
        self.metric_names = (
            return_metric,
            "cost",
            "normalized_constraint_violation_mean",
            "td_loss",
            "q_tot_mean",
            "epsilon",
            "replay_size",
            *(f"vio_{name}" for name in self.all_constraint_names),
            *(
                (f"lam_{name}" for name in self.all_constraint_names)
                if self.constraint_schedule.mode == "hard"
                else ()
            ),
        )
        self._reset_environments, self._step_environments, jit_shardings = (
            environment_batch_functions(env, config.training_device_ids)
        )
        self._compiled_update = jax.jit(self._update, **jit_shardings)

    def _validate_config(self) -> None:
        config = self.config
        for name in (
            "mixer_embedding_dim",
            "mixer_hypernet_hidden_dim",
            "max_joint_actions",
            "replay_capacity",
            "replay_batch_size",
            "learning_starts",
            "gradient_steps_per_update",
            "n_step",
            "target_update_interval",
            "epsilon_anneal_updates",
        ):
            _validate_positive_int(getattr(config, name), name)
        transitions_per_rollout = (
            config.num_parallel_envs * config.steps_per_environment_per_update
        )
        if transitions_per_rollout > config.replay_capacity:
            raise ValueError(
                "replay_capacity must hold one complete rollout: "
                "num_parallel_envs * steps_per_environment_per_update."
            )
        if config.learning_starts > config.replay_capacity:
            raise ValueError("learning_starts must not exceed replay_capacity.")
        if config.n_step > config.steps_per_environment_per_update:
            raise ValueError("n_step must not exceed steps_per_environment_per_update.")
        if config.action_type != "discrete":
            raise ValueError("QMIX requires config.action_type='discrete'.")
        _validate_probability(config.gamma, "gamma")
        _validate_probability(config.target_tau, "target_tau")
        if float(config.target_tau) == 0.0:
            raise ValueError("target_tau must be in (0, 1].")
        _validate_probability(config.epsilon_start, "epsilon_start")
        _validate_probability(config.epsilon_end, "epsilon_end")
        _validate_probability(config.evaluation_epsilon, "evaluation_epsilon")
        if config.epsilon_end > config.epsilon_start:
            raise ValueError("epsilon_end must not exceed epsilon_start.")

    def _initial_parameters(self, key: jax.Array) -> Any:
        keys = jax.random.split(key, len(self.execution_groups) + 1)
        agent_params = {
            group.key: _initial_agent_parameters(network, group, group_key)
            for group, network, group_key in zip(
                self.execution_groups,
                self.agent_networks,
                keys[:-1],
                strict=True,
            )
        }
        dummy_agent_q = jnp.zeros((self.num_agents,), dtype=jnp.float32)
        dummy_global = jnp.zeros(
            self.metadata.global_observation_spec.shape,
            dtype=jnp.float32,
        )
        mixer_params = self.mixer.init(keys[-1], dummy_agent_q, dummy_global)
        return {"agents": agent_params, "mixer": mixer_params}

    def _initial_replay(self) -> QMixReplayState:
        capacity = self.config.replay_capacity
        observations = {
            group.key: jnp.zeros(
                (capacity, len(group.agent_names), group.observation_dim),
                dtype=jnp.float32,
            )
            for group in self.execution_groups
        }
        actions = {
            group.key: jnp.zeros((capacity, len(group.agent_names)), dtype=jnp.int32)
            for group in self.execution_groups
        }
        global_shape = self.metadata.global_observation_spec.shape
        constraint_count = len(self.all_constraint_names)
        return QMixReplayState(
            observations=observations,
            next_observations=jax.tree.map(jnp.zeros_like, observations),
            actions=actions,
            global_observation=jnp.zeros((capacity,) + global_shape, dtype=jnp.float32),
            next_global_observation=jnp.zeros(
                (capacity,) + global_shape, dtype=jnp.float32
            ),
            base_reward=jnp.zeros((capacity,), dtype=jnp.float32),
            penalty_features=jnp.zeros((capacity, constraint_count), dtype=jnp.float32),
            discount=jnp.zeros((capacity,), dtype=jnp.float32),
            valid=jnp.zeros((capacity,), dtype=jnp.bool_),
            position=jnp.asarray(0, dtype=jnp.int32),
            size=jnp.asarray(0, dtype=jnp.int32),
        )

    def initialize(self, key: jax.Array) -> QMixLearnerState:
        next_key, parameter_key = jax.random.split(key)
        params = self._initial_parameters(parameter_key)
        rollout_state = None
        if self.env_state_spec is not None:
            batch_size = self.config.num_parallel_envs
            # Shape-only buffers are replaced by reset on the first update.
            rollout_state = QMixRolloutState(
                env_state=jax.tree.map(
                    lambda spec: jnp.zeros((batch_size, *spec.shape), spec.dtype),
                    self.env_state_spec,
                ),
                observations={
                    group.key: jnp.zeros(
                        (len(group.agent_names), batch_size, group.observation_dim), jnp.float32
                    )
                    for group in self.execution_groups
                },
                global_observation=jnp.zeros(
                    (batch_size, *self.metadata.global_observation_spec.shape), jnp.float32
                ),
                active=jnp.zeros((batch_size,), jnp.bool_),
                rng=next_key,
            )
        return QMixLearnerState(
            params=params,
            target_params=params,
            opt_state=self.optimizer.init(params),
            replay=self._initial_replay(),
            constraint_multipliers=jnp.zeros(
                (len(self.all_constraint_names),), dtype=jnp.float32
            ),
            rng=next_key,
            update_count=jnp.asarray(0, dtype=jnp.int32),
            rollout_state=rollout_state,
        )

    def _epsilon(self, update_count: jax.Array) -> jax.Array:
        fraction = jnp.minimum(
            update_count.astype(jnp.float32) / self.config.epsilon_anneal_updates,
            jnp.float32(1.0),
        )
        return jnp.asarray(self.config.epsilon_start, dtype=jnp.float32) + fraction * (
            jnp.asarray(self.config.epsilon_end, dtype=jnp.float32)
            - jnp.asarray(self.config.epsilon_start, dtype=jnp.float32)
        )

    def _agent_q_values(
        self,
        agent_parameters: Any,
        observations: dict[str, jax.Array],
    ) -> dict[str, jax.Array]:
        return {
            group.key: _apply_agent_network(
                network,
                agent_parameters[group.key],
                observations[group.key],
                group.parameter_set_indices,
            )
            for group, network in zip(
                self.execution_groups,
                self.agent_networks,
                strict=True,
            )
        }

    def _initialize_rollout_state(
        self,
        key: jax.Array,
        episode_batch: EpisodeBatch,
    ) -> QMixRolloutState:
        reset_key, next_key = jax.random.split(key)
        reset_keys = jax.random.split(reset_key, int(self.config.num_parallel_envs))
        initial_steps = slice_episode_step(episode_batch, 0)
        env_state, time_step = self._reset_environments(reset_keys, initial_steps)
        return QMixRolloutState(
            env_state=env_state,
            observations=group_observations(
                time_step.observations, self.observation_component_indices,
            ),
            global_observation=jnp.asarray(
                time_step.global_observation, dtype=jnp.float32
            ),
            active=jnp.ones((int(self.config.num_parallel_envs),), dtype=jnp.bool_),
            rng=next_key,
        )

    def _constraint_signals(
        self,
        time_step: Any,
    ) -> tuple[jax.Array, jax.Array]:
        batch_size = int(self.config.num_parallel_envs)
        penalty_parts: list[jax.Array] = []
        dual_parts: list[jax.Array] = []
        if self.agent_constraint_names:
            agent_values = jnp.stack(
                tuple(
                    jnp.where(
                        jnp.asarray(
                            time_step.constraints.agent_applicability[name],
                            dtype=jnp.bool_,
                        ),
                        jnp.asarray(
                            time_step.constraints.normalised_agent_violations[name],
                            dtype=jnp.float32,
                        ),
                        jnp.float32(0.0),
                    )
                    for name in self.agent_constraint_names
                ),
                axis=-1,
            )  # (B, A, C_agent)
            penalty_parts.append(jnp.mean(agent_values, axis=1))
            dual_parts.append(jnp.sum(agent_values, axis=1))
        if self.global_constraint_names:
            global_values = jnp.stack(
                tuple(
                    jnp.where(
                        jnp.asarray(
                            time_step.constraints.global_applicability[name],
                            dtype=jnp.bool_,
                        ),
                        jnp.asarray(
                            time_step.constraints.normalised_global_violations[name],
                            dtype=jnp.float32,
                        ),
                        jnp.float32(0.0),
                    )
                    for name in self.global_constraint_names
                ),
                axis=-1,
            )
            penalty_parts.append(global_values)
            dual_parts.append(global_values)
        empty = jnp.zeros((batch_size, 0), dtype=jnp.float32)
        return (
            jnp.concatenate(tuple(penalty_parts), axis=-1) if penalty_parts else empty,
            jnp.concatenate(tuple(dual_parts), axis=-1) if dual_parts else empty,
        )

    def _collect_trajectories(
        self,
        params: Any,
        rollout_state: QMixRolloutState,
        episode_batch: EpisodeBatch,
        epsilon: jax.Array,
        start_step: jax.Array | int = 0,
    ) -> tuple[QMixRolloutState, QMixTransition]:
        def step_function(carry, next_time_index):
            current = carry
            next_key, action_key, env_key = jax.random.split(current.rng, 3)
            active = current.active
            policy_observations = {
                group.key: zero_inactive_rows(
                    current.observations[group.key], active, env_axis=1
                )
                for group in self.execution_groups
            }
            q_values = self._agent_q_values(params["agents"], policy_observations)
            group_keys = group_rngs(action_key, len(self.execution_groups))
            joint_actions = {
                group.key: _epsilon_greedy(q_values[group.key], key, epsilon)
                for group, key in zip(self.execution_groups, group_keys, strict=True)
            }
            component_actions = {
                group.key: _decode_joint_action(
                    joint_actions[group.key], group.action_cardinalities
                )
                for group in self.execution_groups
            }
            env_actions = flatten_group_actions(
                component_actions, self.action_component_indices,
            )
            step_keys = jax.random.split(env_key, int(self.config.num_parallel_envs))
            next_episode_step = slice_episode_step(episode_batch, next_time_index)
            candidate_state, time_step, _ = self._step_environments(
                step_keys,
                current.env_state,
                env_actions,
                next_episode_step,
            )
            ended = time_step.terminated | time_step.truncated
            continuing = active & ~ended
            bootstrap = active & (time_step.discount != 0.0)
            candidate_observations = group_observations(
                time_step.observations, self.observation_component_indices,
            )
            safe_next_observations = {
                group.key: jnp.where(
                    bootstrap[None, :, None],
                    candidate_observations[group.key],
                    jnp.zeros_like(candidate_observations[group.key]),
                )
                for group in self.execution_groups
            }
            next_observations = {
                group.key: jnp.where(
                    continuing[None, :, None],
                    candidate_observations[group.key],
                    current.observations[group.key],
                )
                for group in self.execution_groups
            }
            safe_next_global = jnp.where(
                bootstrap[:, None],
                time_step.global_observation,
                jnp.zeros_like(time_step.global_observation),
            )
            next_global = jnp.where(
                continuing[:, None],
                time_step.global_observation,
                current.global_observation,
            )

            base_rewards = time_step.rewards  # (B, A)
            base_reward = jnp.mean(base_rewards, axis=1)
            penalty_features, dual_violations = self._constraint_signals(time_step)
            cost = jnp.sum(
                jnp.asarray(time_step.costs.raw_agent, dtype=jnp.float32),
                axis=-1,
            ) + jnp.asarray(time_step.costs.raw_global_extra, dtype=jnp.float32)
            base_reward = jnp.where(active, base_reward, 0.0)
            penalty_features = jnp.where(active[:, None], penalty_features, 0.0)
            dual_violations = jnp.where(active[:, None], dual_violations, 0.0)
            cost = jnp.where(active, cost, 0.0)
            discount = jnp.where(
                active,
                jnp.asarray(time_step.discount, dtype=jnp.float32),
                jnp.float32(0.0),
            )
            stored_actions = {
                group.key: jnp.where(
                    active[None, :],
                    joint_actions[group.key],
                    jnp.zeros_like(joint_actions[group.key]),
                )
                for group in self.execution_groups
            }
            transition = QMixTransition(
                observations=policy_observations,
                next_observations=safe_next_observations,
                actions=stored_actions,
                global_observation=jnp.where(
                    active[:, None],
                    current.global_observation,
                    jnp.zeros_like(current.global_observation),
                ),
                next_global_observation=safe_next_global,
                base_reward=base_reward,
                penalty_features=penalty_features,
                dual_violations=dual_violations,
                discount=discount,
                valid=active,
                cost=cost,
            )
            next_rollout = current.replace(
                env_state=select_environment_rows(
                    active, candidate_state, current.env_state
                ),
                observations=next_observations,
                global_observation=next_global,
                active=continuing,
                rng=next_key,
            )
            return next_rollout, transition

        next_indices = episode_next_time_indices(
            num_steps=self.config.steps_per_environment_per_update,
            episode_length=self.env.episode_length,
            start_step=start_step,
        )
        return jax.lax.scan(step_function, rollout_state, next_indices)

    def _selected_agent_q(
        self,
        q_values: dict[str, jax.Array],  # group -> (A_group, M, J)
        actions: dict[str, jax.Array],  # group -> (M, A_group)
    ) -> jax.Array:
        selected_by_group = {
            group.key: jnp.take_along_axis(
                q_values[group.key],
                jnp.swapaxes(actions[group.key], 0, 1)[..., None],
                axis=-1,
            ).squeeze(-1)
            for group in self.execution_groups
        }
        by_agent = stack_group_scalars_in_agent_order(
            selected_by_group,
            self.execution_groups,
        )
        return jnp.swapaxes(by_agent, 0, 1)  # (M, A)

    def _bellman_loss(
        self,
        params: Any,
        target_params: Any,
        batch: QMixReplayBatch,
        penalties: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        observations = jax.tree.map(
            lambda value: jnp.swapaxes(value, 0, 1), batch.observations
        )
        next_observations = jax.tree.map(
            lambda value: jnp.swapaxes(value, 0, 1), batch.next_observations
        )
        online_q = self._agent_q_values(params["agents"], observations)
        chosen_agent_q = self._selected_agent_q(online_q, batch.actions)
        q_tot = self.mixer.apply(
            params["mixer"], chosen_agent_q, batch.global_observation
        )

        online_next_q = self._agent_q_values(params["agents"], next_observations)
        greedy_next_actions = {
            key: jnp.swapaxes(jnp.argmax(values, axis=-1).astype(jnp.int32), 0, 1)
            for key, values in online_next_q.items()
        }
        target_next_q = self._agent_q_values(target_params["agents"], next_observations)
        selected_target_q = self._selected_agent_q(target_next_q, greedy_next_actions)
        target_q_tot = self.mixer.apply(
            target_params["mixer"],
            selected_target_q,
            batch.next_global_observation,
        )
        reward = batch.base_reward - (batch.penalty_features @ penalties) / jnp.float32(
            1000.0
        )
        td_target = reward + (
            jnp.asarray(self.config.gamma, dtype=jnp.float32)
            * batch.discount
            * target_q_tot
        )
        td_error = optax.huber_loss(
            q_tot,
            jax.lax.stop_gradient(td_target),
            delta=1.0,
        )
        loss = masked_mean(td_error, batch.valid)
        return loss, masked_mean(q_tot, batch.valid)

    def _gradient_updates(
        self,
        params: Any,
        target_params: Any,
        opt_state: Any,
        replay: QMixReplayState,
        key: jax.Array,
        penalties: jax.Array,
    ) -> tuple[Any, Any, jax.Array, jax.Array]:
        def learn(carry):
            current_parameters, current_optimizer_state, current_key = carry

            def gradient_step(inner_carry, _):
                step_params, step_opt_state, step_key = inner_carry
                next_key, sample_key = jax.random.split(step_key)
                batch = _replay_sample(
                    replay, sample_key, self.config.replay_batch_size
                )

                def apply_update(update_carry):
                    update_params, update_opt_state = update_carry
                    gradient_function = jax.value_and_grad(
                        self._bellman_loss, has_aux=True
                    )
                    (loss_and_q, gradients) = gradient_function(
                        update_params,
                        target_params,
                        batch,
                        penalties,
                    )
                    loss, q_mean = loss_and_q
                    updates, updated_optimizer_state = self.optimizer.update(
                        gradients, update_opt_state, update_params
                    )
                    updated_parameters = optax.apply_updates(update_params, updates)
                    return (updated_parameters, updated_optimizer_state), (loss, q_mean)

                def skip_update(update_carry):
                    zero = jnp.asarray(0.0, dtype=jnp.float32)
                    return update_carry, (zero, zero)

                (updated_parameters, updated_optimizer_state), metrics = jax.lax.cond(
                    jnp.any(batch.valid),
                    apply_update,
                    skip_update,
                    (step_params, step_opt_state),
                )
                return (updated_parameters, updated_optimizer_state, next_key), metrics

            (updated_parameters, updated_optimizer_state, next_key), metrics = (
                jax.lax.scan(
                    gradient_step,
                    (current_parameters, current_optimizer_state, current_key),
                    None,
                    length=self.config.gradient_steps_per_update,
                )
            )
            return (
                updated_parameters,
                updated_optimizer_state,
                jnp.mean(metrics[0]),
                jnp.mean(metrics[1]),
            )

        def wait(carry):
            current_parameters, current_optimizer_state, current_key = carry
            zero = jnp.asarray(0.0, dtype=jnp.float32)
            return current_parameters, current_optimizer_state, zero, zero

        ready = replay.size >= self.config.learning_starts
        return jax.lax.cond(
            ready,
            learn,
            wait,
            (params, opt_state, key),
        )

    def update(
        self,
        learner_state: QMixLearnerState,
        episode_batch: EpisodeBatch,
    ) -> tuple[QMixLearnerState, TrainingMetrics]:
        return self._compiled_update(learner_state, episode_batch)

    def _update(
        self,
        learner_state: QMixLearnerState,
        episode_batch: EpisodeBatch,
    ) -> tuple[QMixLearnerState, TrainingMetrics]:
        next_key, rollout_key, update_key = jax.random.split(learner_state.rng, 3)
        epsilon = self._epsilon(learner_state.update_count)
        start_step = (
            learner_state.update_count % self.rollouts_per_episode
        ) * self.config.steps_per_environment_per_update
        if learner_state.rollout_state is None:
            rollout_state = self._initialize_rollout_state(rollout_key, episode_batch)
        else:
            rollout_state = jax.lax.cond(
                start_step == 0,
                lambda: self._initialize_rollout_state(rollout_key, episode_batch),
                lambda: learner_state.rollout_state,
            )
        final_rollout, trajectory = self._collect_trajectories(
            learner_state.params,
            rollout_state,
            episode_batch,
            epsilon,
            start_step=start_step,
        )
        replay_trajectory = _n_step_transition(
            trajectory,
            gamma=self.config.gamma,
            n_step=self.config.n_step,
        )
        replay = _replay_add(
            learner_state.replay,
            replay_trajectory,
            self.config.replay_capacity,
        )
        penalties = reward_penalties(
            self.constraint_schedule,
            learner_state.constraint_multipliers,
        )
        params, opt_state, td_loss, q_tot_mean = self._gradient_updates(
            learner_state.params,
            learner_state.target_params,
            learner_state.opt_state,
            replay,
            update_key,
            penalties,
        )
        update_count = learner_state.update_count + jnp.asarray(1, dtype=jnp.int32)
        update_target = update_count % self.config.target_update_interval == 0
        target_params = jax.lax.cond(
            update_target,
            lambda current: optax.incremental_update(
                params, current, self.config.target_tau
            ),
            lambda current: current,
            learner_state.target_params,
        )

        mean_violations = (
            jnp.mean(jnp.sum(trajectory.dual_violations, axis=0), axis=0)
            / self.constraint_denoms
        )
        multipliers = update_multipliers(
            self.constraint_schedule,
            learner_state.constraint_multipliers,
            mean_violations,
            update_count,
        )
        training_reward = trajectory.base_reward - jnp.einsum(
            "tbc,c->tb", trajectory.penalty_features, penalties
        ) / jnp.float32(1000.0)
        mean_return = jnp.mean(jnp.sum(training_reward, axis=0))
        mean_cost = jnp.mean(jnp.sum(trajectory.cost, axis=0))
        metric_values = (
            mean_return,
            mean_cost,
            jnp.sum(mean_violations),
            td_loss,
            q_tot_mean,
            epsilon,
            replay.size.astype(jnp.float32),
            *tuple(mean_violations),
            *(
                tuple(learner_state.constraint_multipliers)
                if self.constraint_schedule.mode == "hard"
                else ()
            ),
        )
        next_state = learner_state.replace(
            params=params,
            target_params=target_params,
            opt_state=opt_state,
            replay=replay,
            constraint_multipliers=multipliers,
            rng=next_key,
            update_count=update_count,
            rollout_state=final_rollout if self.rollouts_per_episode > 1 else None,
        )
        return next_state, TrainingMetrics(
            metric_values=jnp.stack(metric_values).astype(jnp.float32)
        )

    def build_policy(self, learner_state: QMixLearnerState) -> "QMixInferencePolicy":
        return QMixInferencePolicy(
            parameters=learner_state.params["agents"],
            networks=self.agent_networks,
            execution_groups=self.execution_groups,
            metadata=self.metadata,
            evaluation_epsilon=float(self.config.evaluation_epsilon),
        )

    def export_policy(
        self,
        learner_state: QMixLearnerState,
        metadata: EnvironmentMetadata,
    ) -> PolicyArtifact:
        if metadata != self.metadata:
            raise ValueError("QMIX export metadata must match the built environment.")
        return PolicyArtifact(
            algorithm=self.algorithm_name,
            parameter_bytes=serialization.to_bytes(learner_state.params["agents"]),
            policy_config=QMixPolicyConfig(
                hidden_dims=self.config.hidden_dims,
                evaluation_epsilon=float(self.config.evaluation_epsilon),
                parameter_group_labels=self.parameter_group_labels,
            ),
        )


# Inference and entries ------------------------------------------------------


class QMixInferencePolicy(struct.PyTreeNode):
    parameters: Any
    networks: tuple[AgentQNetwork, ...] = struct.field(pytree_node=False)
    execution_groups: tuple[ExecutionGroup, ...] = struct.field(pytree_node=False)
    metadata: EnvironmentMetadata = struct.field(pytree_node=False)
    evaluation_epsilon: float = struct.field(pytree_node=False)
    diagnostic_names: ClassVar[tuple[str, ...]] = ("q_value",)

    def initial_state(self, batch_shape: tuple[int, ...]) -> tuple[()]:
        del batch_shape
        return ()

    def prepare_episode(
        self,
        policy_state: tuple[()],
        context: PolicyEpisodeContext,
    ) -> tuple[()]:
        del context
        return policy_state

    def reset(
        self,
        policy_state: tuple[()],
        episode_start: jax.Array,
    ) -> tuple[()]:
        del episode_start
        return policy_state

    def act(
        self,
        policy_state: tuple[()],
        time_step: Any,
        key: jax.Array,
        *,
        deterministic: bool,
    ) -> tuple[dict[str, jax.Array], tuple[()], PolicyDiagnostics]:
        actions, policy_state, diagnostics = self.act_arrays(
            policy_state,
            array_policy_time_step(time_step, self.metadata.agent_names),
            key,
            deterministic=deterministic,
        )
        return agent_action_dict(actions, self.metadata), policy_state, diagnostics

    def act_arrays(
        self,
        policy_state: tuple[()],
        time_step: Any,
        key: jax.Array,
        *,
        deterministic: bool,
    ) -> tuple[jax.Array, tuple[()], PolicyDiagnostics]:
        observations = group_observations(
            time_step.observations,
            group_component_indices(
                self.metadata.observation_specs, self.execution_groups
            ),
        )
        q_values = {
            group.key: _apply_agent_network(
                network,
                self.parameters[group.key],
                observations[group.key],
                group.parameter_set_indices,
            )
            for group, network in zip(
                self.execution_groups,
                self.networks,
                strict=True,
            )
        }
        group_keys = group_rngs(key, len(self.execution_groups))
        joint_actions = {
            group.key: (
                jnp.argmax(q_values[group.key], axis=-1).astype(jnp.int32)
                if deterministic
                else _epsilon_greedy(
                    q_values[group.key],
                    group_key,
                    jnp.asarray(self.evaluation_epsilon, dtype=jnp.float32),
                )
            )
            for group, group_key in zip(self.execution_groups, group_keys, strict=True)
        }
        selected = {
            group.key: jnp.take_along_axis(
                q_values[group.key],
                joint_actions[group.key][..., None],
                axis=-1,
            ).squeeze(-1)
            for group in self.execution_groups
        }
        component_actions = {
            group.key: _decode_joint_action(
                joint_actions[group.key], group.action_cardinalities
            )
            for group in self.execution_groups
        }
        info_values = stack_group_scalars_in_agent_order(
            selected,
            self.execution_groups,
        )[..., None].astype(jnp.float32)
        return (
            flatten_group_actions(
                component_actions,
                group_component_indices(
                    self.metadata.action_specs, self.execution_groups
                ),
            ),
            policy_state,
            PolicyDiagnostics(agent_diagnostics=info_values),
        )


def _build_learner(config: _QMixConfig, env: Any) -> Learner:
    implementation = QMixLearner(config, env)
    return Learner(
        total_updates=implementation.constraint_schedule.total_updates,
        steps_per_environment_per_update=config.steps_per_environment_per_update,
        metric_names=implementation.metric_names,
        initialize=implementation.initialize,
        update=implementation.update,
        build_policy=implementation.build_policy,
        export_policy=implementation.export_policy,
        serialize_state=serialize_learner_state,
        restore_state=restore_learner_state,
        rollout_episode_length=env.episode_length,
    )


def _decode_policy_config(
    type_name: str,
    fields: Mapping[str, Any],
) -> QMixPolicyConfig:
    expected = f"{QMixPolicyConfig.__module__}:{QMixPolicyConfig.__qualname__}"
    if type_name != expected:
        raise ValueError(
            f"QMIX policy config type must be {expected!r}, found {type_name!r}."
        )
    decoded = dict(fields)
    labels = decoded.get("parameter_group_labels")
    if not isinstance(labels, (list, tuple)):
        raise TypeError("QMIX policy config parameter_group_labels must be a sequence.")
    decoded["parameter_group_labels"] = tuple(labels)
    if decoded.get("hidden_dims") is not None:
        decoded["hidden_dims"] = tuple(decoded["hidden_dims"])
    config = QMixPolicyConfig(**decoded)
    _validate_probability(config.evaluation_epsilon, "evaluation_epsilon")
    for label in config.parameter_group_labels:
        if label is not None and (not isinstance(label, str) or not label):
            raise ValueError(
                "QMIX parameter-group labels must be non-empty strings or null."
            )
    return config


def _load_policy_for_algorithm(
    artifact: PolicyArtifact,
    metadata: EnvironmentMetadata,
    expected_algorithm: str,
) -> QMixInferencePolicy:
    if metadata.action_type != "discrete":
        raise ValueError(f"{expected_algorithm} requires discrete actions.")
    if artifact.algorithm != expected_algorithm:
        raise ValueError(
            f"{expected_algorithm} cannot load algorithm={artifact.algorithm!r}."
        )
    if not isinstance(artifact.policy_config, QMixPolicyConfig):
        raise TypeError("QMIX artifact policy_config must be QMixPolicyConfig.")
    groups = build_execution_groups(
        metadata,
        artifact.policy_config.parameter_group_labels,
    )
    networks = tuple(
        _build_agent_network(
            artifact.policy_config.hidden_dims, group,
        )
        for group in groups
    )
    keys = jax.random.split(jax.random.PRNGKey(0), len(groups))
    template = {
        group.key: _initial_agent_parameters(network, group, key)
        for group, network, key in zip(groups, networks, keys, strict=True)
    }
    parameters = serialization.from_bytes(template, artifact.parameter_bytes)
    return QMixInferencePolicy(
        parameters=parameters,
        networks=networks,
        execution_groups=groups,
        metadata=metadata,
        evaluation_epsilon=artifact.policy_config.evaluation_epsilon,
    )


def _load_policy(
    artifact: PolicyArtifact,
    metadata: EnvironmentMetadata,
) -> QMixInferencePolicy:
    return _load_policy_for_algorithm(artifact, metadata, ALGORITHM_NAME)


def _load_primal_dual_policy(
    artifact: PolicyArtifact,
    metadata: EnvironmentMetadata,
) -> QMixInferencePolicy:
    return _load_policy_for_algorithm(artifact, metadata, PRIMAL_DUAL_ALGORITHM_NAME)


def _validate_positive_int(value: Any, name: str) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")


def _validate_probability(value: Any, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not np.isfinite(float(value))
        or not 0.0 <= float(value) <= 1.0
    ):
        raise ValueError(f"{name} must be a finite number in [0, 1].")


def _update_chunk(
    runs: Sequence["TrainingRun"],
    update_count: int,
    compiled_updates: dict[tuple[int, bool], Any],
) -> tuple[tuple[list[jax.Array], tuple[int, ...]], ...]:
    """Carry each profile batch to its episode boundary across learner updates."""
    from sageflex.algorithm_tools.training import print_metrics, update_seeds

    single_seed = len(runs) == 1
    steps = runs[0].learner.steps_per_environment_per_update
    horizon = runs[0].runtime.environment.episode_length
    rollouts_per_episode = (horizon + steps - 1) // steps
    snapshots = tuple(run.iterator.snapshot() for run in runs)
    shared_profiles = all(
        run.runtime.episode_provider is runs[0].runtime.episode_provider
        and snapshot == snapshots[0]
        and run.completed_updates % rollouts_per_episode
        == runs[0].completed_updates % rollouts_per_episode
        for run, snapshot in zip(runs[1:], snapshots[1:], strict=True)
    )
    state = (
        runs[0].learner_state
        if single_seed
        else tuple(run.learner_state for run in runs)
    )
    metric_rows: list[list[jax.Array]] = [[] for _ in runs]
    episode_ids: list[list[int]] = [[] for _ in runs]
    signature = (len(runs), shared_profiles)
    update = runs[0].learner.update
    if not single_seed:
        update = compiled_updates.get(signature)
    for offset in range(update_count):
        if shared_profiles:
            batch = runs[0].iterator.peek()
            profiles = batch.profiles
            batches = (batch,) * len(runs)
        else:
            batches = tuple(
                run.iterator.peek()
                for run in runs
            )
            profiles = jax.tree.map(
                lambda *arrays: jnp.stack(arrays),
                *(batch.profiles for batch in batches),
            )
        if update is None:
            compile_start = time.perf_counter()
            batched_update = jax.jit(
                partial(
                    update_seeds,
                    runs[0].learner.update,
                    shared_profiles=shared_profiles,
                )
            )
            update = batched_update.lower(state, profiles).compile()
            compiled_updates[signature] = update
            seconds_per_seed = (time.perf_counter() - compile_start) / len(runs)
            for run in runs:
                run.compile_seconds += seconds_per_seed
        state, metrics = update(state, profiles)
        # Advance data only after the final fragment, including a short tail.
        for run in runs[:1] if shared_profiles else runs:
            if (run.completed_updates + offset + 1) % rollouts_per_episode == 0:
                next(run.iterator)
        metric_values = cast(jax.Array, metrics.metric_values)
        rows = (metric_values,) if single_seed else metric_values
        for index, (run, batch, row) in enumerate(
            zip(runs, batches, rows, strict=True)
        ):
            metric_rows[index].append(row)
            episode_ids[index].extend(
                episode.source_block_id for episode in batch.metadata
            )
            if run.runtime.config.log_each_update:
                print_metrics(
                    f"Debug seed={run.runtime.config.seed} update",
                    run.completed_updates + offset + 1,
                    run.learner.metric_names,
                    jax.device_get(row),
                )
    jax.block_until_ready((state, metric_rows))
    if shared_profiles:
        next_snapshot = runs[0].iterator.snapshot()
        for run in runs[1:]:
            run.iterator.close()
            run.iterator = run.runtime.episode_provider.restore_batches(next_snapshot)

    states = (state,) if single_seed else state
    for run, next_state in zip(runs, states, strict=True):
        run.learner_state = next_state
    return tuple(
        (rows, tuple(ids)) for rows, ids in zip(metric_rows, episode_ids, strict=True)
    )


def learn(
    runs: Sequence["TrainingRun"],
    *,
    sweep_id: str | None = None,
) -> tuple[TrainingResult, ...]:
    """Train with complete profile batches and persistent short rollouts."""
    from sageflex.algorithm_tools.training import (
        finish_training_runs,
        record_training_chunk,
        start_training_run,
    )

    compiled_updates: dict[tuple[int, bool], Any] = {}
    with ExitStack() as trackers:
        with ExitStack() as iterators:
            for run in runs:
                # Shared-profile batches can replace a seed iterator.
                iterators.callback(lambda run=run: run.iterator.close())
            for run in runs:
                run.execution_seed_count = len(runs)
                start_training_run(run, sweep_id, trackers, multiple_runs=len(runs) > 1)
            while True:
                groups: dict[int, list[TrainingRun]] = {}
                for run in runs:
                    if run.completed_updates == run.learner.total_updates:
                        continue
                    requested = min(
                        run.runtime.config.updates_per_chunk,
                        run.learner.total_updates - run.completed_updates,
                    )
                    groups.setdefault(requested, []).append(run)
                if not groups:
                    break
                for requested, group in groups.items():
                    for run in group:
                        if len(group) not in run.seed_batch_sizes:
                            run.seed_batch_sizes += (len(group),)
                    previous_compile_seconds = sum(run.compile_seconds for run in group)
                    started = time.perf_counter()
                    chunks = _update_chunk(group, requested, compiled_updates)
                    record_training_chunk(
                        group, chunks, started, previous_compile_seconds
                    )
        return finish_training_runs(runs)


QMIX = AlgorithmDefinition(
    name=ALGORITHM_NAME,
    config_class=TrainingConfig,
    learn=learn,
    build_learner=_build_learner,
    load_policy=_load_policy,
    decode_policy_config=_decode_policy_config,
    constraint_mode="soft",
    requires_complete_episodes=False,
    metrics_to_track=QMIX_METRICS_TO_TRACK,
)

PRDL_QMIX = AlgorithmDefinition(
    name=PRIMAL_DUAL_ALGORITHM_NAME,
    config_class=PrimalDualTrainingConfig,
    learn=learn,
    build_learner=_build_learner,
    load_policy=_load_primal_dual_policy,
    decode_policy_config=_decode_policy_config,
    constraint_mode="hard",
    requires_complete_episodes=False,
    metrics_to_track=QMIX_METRICS_TO_TRACK,
)
