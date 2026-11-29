"""MAPPO with exact-shape agent batching and explicit parameter sharing.

References
----------
Schulman et al. (2017), PPO: https://arxiv.org/abs/1707.06347.

Yu et al. (2022), MAPPO: https://arxiv.org/abs/2103.01955.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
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
from sageflex.agents.networks import get_activation
from sageflex.algorithm_tools.distributions import (
    gaussian_entropy,
    gaussian_log_prob,
    sample_gaussian,
)
from sageflex.algorithm_tools.advantages import gae
from sageflex.algorithm_tools.rollout import (
    PPO_DIAGNOSTIC_METRICS,
    episode_next_time_indices,
    masked_mean,
    select_environment_rows,
    slice_episode_step,
    zero_inactive_rows,
)

ALGORITHM_NAME = "mappo"
PRIMAL_DUAL_ALGORITHM_NAME = "prdl-mappo"
CRITIC_INPUT_MODES = ("joint_obs_plus_local", "global_state_plus_local")

MAPPO_METRICS_TO_TRACK = MetricsToTrack(
    required=(
        "cost",
        "normalized_constraint_violation_mean",
        *PPO_DIAGNOSTIC_METRICS,
    ),
    optional=("episode_return_mean", "rollout_return_mean", "policy_std_mean"),
)


def _policy_hyperparameters(config: Any) -> tuple[str, float]:
    """Validate values required to rebuild a MAPPO inference network."""
    if not isinstance(config.activation, str):
        raise TypeError("activation must be a string.")
    get_activation(config.activation)

    log_std = np.asarray(config.initial_log_std)
    if (
        log_std.shape
        or not np.issubdtype(log_std.dtype, np.number)
        or np.issubdtype(log_std.dtype, np.complexfloating)
    ):
        raise TypeError("initial_log_std must be a real numeric scalar.")
    with np.errstate(over="ignore", invalid="ignore"):
        runtime_log_std = np.float32(log_std)
    if not np.isfinite(runtime_log_std):
        raise ValueError("initial_log_std must remain finite in float32.")
    return config.activation, float(runtime_log_std)


@struct.dataclass
class MAPPORolloutState:
    """Batched environment state carried through one fixed-length rollout."""

    env_state: object
    observations: dict[str, jax.Array]  # each float32 (A_group, B, O_group)
    critic_observations: dict[str, jax.Array]
    active: jax.Array  # bool (B,): rows that may emit one more transition
    rng: jax.Array  # typed scalar key or legacy uint32 key


@struct.dataclass
class MAPPOLearnerState:
    """Optimizer state and the optional in-progress environment rollout."""

    params: Any  # execution-group PyTree; leaves start with parameter-set count
    opt_state: Any
    constraint_multipliers: jax.Array  # float32 (C,)
    rng: jax.Array  # typed scalar key or legacy uint32 key
    update_count: jax.Array  # int32 scalar
    rollout_state: MAPPORolloutState | None = None


@dataclass(frozen=True)
class _MAPPOConfig(BaseTrainingConfig):
    """Neural, rollout, and critic choices shared by MAPPO methods.

    Inherits all fields from :class:`~sageflex.algorithms.config.BaseTrainingConfig`.
    """

    network_name: str = "hems"
    """Environment network to load (e.g. ``"hems"``)."""

    steps_per_environment_per_update: int = 96
    """Maximum steps per environment per update; continue until episode end."""

    num_minibatches: int = 1
    """Number of environment minibatches per PPO epoch."""

    ppo_epochs: int = 4
    """Optimisation passes over each collected rollout."""

    gamma: float = 0.9999
    """Reward discount factor."""

    gae_lambda: float = 0.95
    """Generalised Advantage Estimation trace factor."""

    clip_epsilon: float = 0.2
    """PPO probability-ratio clipping radius."""

    entropy_coefficient: float = 0.003
    """Entropy bonus coefficient."""

    value_loss_coefficient: float = 0.25
    """Value-loss coefficient."""

    initial_log_std: float = 0.0
    """Initial Gaussian policy log standard deviation."""

    activation: str = "tanh"
    """Activation function for hidden layers — ``"tanh"`` or ``"relu"``."""

    hidden_dims: tuple[int, ...] = field(kw_only=True)
    """Required ordered hidden-layer widths, for example (128, 64, 32)."""

    actor_hidden_dims: tuple[int, ...] | None = None
    """Actor hidden widths; overrides hidden_dims when specified."""

    critic_hidden_dims: tuple[int, ...] | None = None
    """Critic hidden widths; overrides hidden_dims when specified."""

    anneal_learning_rate: bool = False
    """Whether to linearly anneal the learning rate to zero over training."""

    agent_parameter_groups: dict[str, str] = field(default_factory=dict)
    """Optional agent-to-label mapping for explicit policy-parameter sharing.

    Agents omitted from this mapping keep independent parameters. Agents with
    the same non-empty label share one parameter set and must have compatible
    observation, action, and network execution signatures.
    """

    critic_input_mode: str = "joint_obs_plus_local"
    """Centralized value input: all local observations plus the current
    agent's observation, or environment global state plus local observation."""


@dataclass(frozen=True)
class TrainingConfig(_MAPPOConfig):
    """Fixed-penalty MAPPO experiment configuration."""

    training_updates: int = 10
    """Number of PPO updates."""


@dataclass(frozen=True)
class PrimalDualTrainingConfig(_MAPPOConfig):
    """MAPPO policy optimisation with projected dual-ascent constraints."""

    dual_updates: int = 40
    """Number of projected dual-ascent steps."""

    policy_updates_per_dual_update: int = 30
    """PPO updates between projected dual-ascent steps."""

    dual_learning_rates: dict[str, float] = field(default_factory=dict)
    """Named dual learning rates."""


@dataclass(frozen=True, slots=True)
class MAPPOPolicyConfig:
    """Minimal architecture needed to decode an inference artifact."""

    hidden_dims: tuple[int, ...]
    activation: str
    initial_log_std: float
    parameter_group_labels: tuple[str | None, ...]
    critic_input_mode: str
    actor_hidden_dims: tuple[int, ...] | None = None
    critic_hidden_dims: tuple[int, ...] | None = None


def _validate_critic_input_mode(mode: str) -> str:
    if not isinstance(mode, str):
        raise TypeError("critic_input_mode must be a string.")
    if mode not in CRITIC_INPUT_MODES:
        raise ValueError(
            f"critic_input_mode must be one of {CRITIC_INPUT_MODES}, got {mode!r}."
        )
    return mode


def _policy_config(
    config: _MAPPOConfig,
    parameter_group_labels: tuple[str | None, ...],
) -> MAPPOPolicyConfig:
    activation, initial_log_std = _policy_hyperparameters(config)
    return MAPPOPolicyConfig(
        activation=activation,
        initial_log_std=initial_log_std,
        parameter_group_labels=parameter_group_labels,
        critic_input_mode=_validate_critic_input_mode(config.critic_input_mode),
        hidden_dims=config.hidden_dims,
        actor_hidden_dims=config.actor_hidden_dims,
        critic_hidden_dims=config.critic_hidden_dims,
    )


@struct.dataclass
class MAPPOTransition:
    """Grouped policy tensors (T, A_group, B, ...) plus rollout diagnostics."""

    discount: dict[str, jax.Array]
    valid: dict[str, jax.Array]
    action: dict[str, jax.Array]
    value: dict[str, jax.Array]
    reward: dict[str, jax.Array]
    log_prob: dict[str, jax.Array]
    obs: dict[str, jax.Array]
    critic_obs: dict[str, jax.Array]
    info: dict[str, jax.Array]


@struct.dataclass
class MAPPOBatch:
    """Learning tensors with separate local actor and centralized critic inputs.

    Axes are (agents, samples, ...); rollout telemetry is not part of a batch.
    """

    valid: jax.Array
    action: jax.Array
    value: jax.Array
    log_prob: jax.Array
    obs: jax.Array
    critic_obs: jax.Array


class MAPPOPolicy(nn.Module):
    """Continuous actor-critic network for one execution signature."""

    action_dim: int
    hidden_dims: tuple[int, ...]
    activation: str = "tanh"
    initial_log_std: float = 0.0

    actor_hidden_dims: tuple[int, ...] | None = None
    critic_hidden_dims: tuple[int, ...] | None = None

    @nn.compact
    def __call__(self, actor_obs, critic_obs):
        activation_function = get_activation(self.activation)

        actor = actor_obs
        actor_dims = self.hidden_dims if self.actor_hidden_dims is None else self.actor_hidden_dims
        for width in actor_dims:
            actor = nn.Dense(
                width,
                kernel_init=orthogonal(jnp.sqrt(2.0)),
                bias_init=constant(0.0),
            )(actor)
            actor = activation_function(actor)
        action_mean = nn.Dense(
            self.action_dim,
            kernel_init=orthogonal(0.01),
            bias_init=constant(0.0),
        )(actor)
        log_std = self.param(
            "log_std",
            nn.initializers.constant(self.initial_log_std, dtype=jnp.float32),
            (self.action_dim,),
        )

        critic = critic_obs
        critic_dims = self.hidden_dims if self.critic_hidden_dims is None else self.critic_hidden_dims
        for width in critic_dims:
            critic = nn.Dense(
                width,
                kernel_init=orthogonal(jnp.sqrt(2.0)),
                bias_init=constant(0.0),
            )(critic)
            critic = activation_function(critic)
        value = nn.Dense(
            1,
            kernel_init=orthogonal(1.0),
            bias_init=constant(0.0),
        )(critic)
        return action_mean, jnp.squeeze(value, axis=-1), log_std


class MAPPODiscretePolicy(nn.Module):
    """Factored-categorical actor-critic: each action dimension is sampled independently."""

    action_dim: int
    discrete_action_bins: int
    hidden_dims: tuple[int, ...]
    activation: str = "tanh"

    actor_hidden_dims: tuple[int, ...] | None = None
    critic_hidden_dims: tuple[int, ...] | None = None

    @nn.compact
    def __call__(self, actor_obs, critic_obs):
        activation_function = get_activation(self.activation)

        actor = actor_obs
        actor_dims = self.hidden_dims if self.actor_hidden_dims is None else self.actor_hidden_dims
        for width in actor_dims:
            actor = nn.Dense(
                width,
                kernel_init=orthogonal(jnp.sqrt(2.0)),
                bias_init=constant(0.0),
            )(actor)
            actor = activation_function(actor)
        logits_flat = nn.Dense(
            self.action_dim * self.discrete_action_bins,
            kernel_init=orthogonal(0.01),
            bias_init=constant(0.0),
        )(actor)
        # Works for both single obs (obs_dim,) and batched (batch, obs_dim).
        logits = logits_flat.reshape(
            logits_flat.shape[:-1] + (self.action_dim, self.discrete_action_bins)
        )

        critic = critic_obs
        critic_dims = self.hidden_dims if self.critic_hidden_dims is None else self.critic_hidden_dims
        for width in critic_dims:
            critic = nn.Dense(
                width,
                kernel_init=orthogonal(jnp.sqrt(2.0)),
                bias_init=constant(0.0),
            )(critic)
            critic = activation_function(critic)
        value = nn.Dense(
            1,
            kernel_init=orthogonal(1.0),
            bias_init=constant(0.0),
        )(critic)
        return logits, jnp.squeeze(value, axis=-1)


def _flatten_time_and_environment_axes(x: jax.Array) -> jax.Array:
    x = jnp.swapaxes(x, 0, 1)
    return x.reshape((x.shape[0], x.shape[1] * x.shape[2]) + x.shape[3:])


def _build_network(
    config: _MAPPOConfig | MAPPOPolicyConfig,
    group: ExecutionGroup,
    action_type: str,
) -> MAPPOPolicy | MAPPODiscretePolicy:
    """Build one network for an exact execution signature."""
    activation, initial_log_std = _policy_hyperparameters(config)
    if action_type == "discrete":
        if len(set(group.action_cardinalities)) != 1:
            raise ValueError(
                "MAPPO requires one category count within each agent's "
                f"factored discrete action; group has {group.action_cardinalities}."
            )
        return MAPPODiscretePolicy(
            action_dim=group.action_dim,
            discrete_action_bins=group.action_cardinalities[0],
            hidden_dims=config.hidden_dims,
            actor_hidden_dims=config.actor_hidden_dims,
            critic_hidden_dims=config.critic_hidden_dims,
            activation=activation,
        )
    return MAPPOPolicy(
        action_dim=group.action_dim,
        hidden_dims=config.hidden_dims,
        actor_hidden_dims=config.actor_hidden_dims,
        critic_hidden_dims=config.critic_hidden_dims,
        activation=activation,
        initial_log_std=initial_log_std,
    )


def _critic_input_dim(
    metadata: EnvironmentMetadata,
    group: ExecutionGroup,
    mode: str,
) -> int:
    mode = _validate_critic_input_mode(mode)
    if mode == "joint_obs_plus_local":
        central_dim = sum(spec.shape[0] for spec in metadata.observation_specs)
    else:
        central_dim = metadata.global_observation_spec.shape[0]
    return central_dim + group.observation_dim


def build_critic_inputs(
    observations: Mapping[str, jax.Array],
    global_observation: jax.Array,
    joint_observation: jax.Array,
    groups: tuple[ExecutionGroup, ...],
    mode: str,
) -> dict[str, jax.Array]:
    """Build ``c_i`` explicitly at the centralized critic boundary.

    Local group leaves have shape ``(A_group, *batch, O_group)``. Central
    inputs have shape ``(*batch, S)``. Output leaves are agent-major and
    exact-size; the local observation remains repeated at the end.
    """
    mode = _validate_critic_input_mode(mode)
    central = (
        joint_observation
        if mode == "joint_obs_plus_local"
        else global_observation
    )
    return {
        group.key: jnp.concatenate(
            (
                jnp.broadcast_to(
                    central[None, ...],
                    (len(group.agent_names), *central.shape),
                ),
                observations[group.key],
            ),
            axis=-1,
        )
        for group in groups
    }


def _initial_parameters(
    network: MAPPOPolicy | MAPPODiscretePolicy,
    group: ExecutionGroup,
    critic_input_dim: int,
    key: jax.Array,
) -> Any:
    """Initialise one parameter set per resolved ownership group."""
    dummy_observation = jnp.zeros((group.observation_dim,), dtype=jnp.float32)
    dummy_critic_observation = jnp.zeros((critic_input_dim,), dtype=jnp.float32)
    parameter_keys = jax.random.split(key, group.num_parameter_sets)
    return jax.vmap(network.init, in_axes=(0, None, None))(
        parameter_keys,
        dummy_observation,
        dummy_critic_observation,
    )


def _apply_policy(
    network: MAPPOPolicy | MAPPODiscretePolicy,
    parameters: Any,
    observations: jax.Array,
    critic_observations: jax.Array,
    parameter_set_indices: tuple[int, ...],
) -> tuple[jax.Array, ...]:
    """Apply shared or independent parameters to one exact-shape agent batch."""
    if len(parameter_set_indices) > 1 and len(set(parameter_set_indices)) == 1:
        shared_parameters = jax.tree.map(lambda value: value[0], parameters)
        outputs = network.apply(
            shared_parameters,
            observations,
            critic_observations,
        )
        if len(outputs) == 3:
            action_mean, values, log_std = outputs
            log_std = jnp.broadcast_to(
                log_std,
                (observations.shape[0], log_std.shape[-1]),
            )
            return action_mean, values, log_std
        return outputs

    indices = jnp.asarray(parameter_set_indices, dtype=jnp.int32)
    # Flax restores NumPy leaves; keep indexing JAX-native when JIT captures them.
    parameters_by_agent = jax.tree.map(
        lambda value: jnp.asarray(value)[indices],
        parameters,
    )
    return jax.vmap(network.apply)(
        parameters_by_agent,
        observations,
        critic_observations,
    )


class MAPPOLearner:
    """One explicit MAPPO state transition over a caller-owned episode batch."""

    def __init__(self, config: _MAPPOConfig, env: Any):
        self.config = config
        self.env = env
        self.rollouts_per_episode = (
            env.episode_length + config.steps_per_environment_per_update - 1
        ) // config.steps_per_environment_per_update
        self.env_state_spec = env.state_spec() if self.rollouts_per_episode > 1 else None
        self.metadata = build_environment_metadata(env)
        self.algorithm_name = config.algorithm_name
        if config.action_type != self.metadata.action_type:
            raise ValueError(
                "config.action_type must match the built environment: "
                f"{config.action_type!r} != {self.metadata.action_type!r}."
            )
        if type(config.num_parallel_envs) is not int or config.num_parallel_envs <= 0:
            raise ValueError("num_parallel_envs must be a positive integer.")
        if (
            type(config.steps_per_environment_per_update) is not int
            or not 0 < config.steps_per_environment_per_update <= env.episode_length
        ):
            raise ValueError(
                "steps_per_environment_per_update must be a positive integer "
                "no larger than the environment episode length."
            )
        if type(config.ppo_epochs) is not int or config.ppo_epochs <= 0:
            raise ValueError("ppo_epochs must be a positive integer.")
        rollout_size = (
            config.steps_per_environment_per_update * config.num_parallel_envs
        )
        if (
            type(config.num_minibatches) is not int
            or config.num_minibatches <= 0
            or rollout_size % config.num_minibatches != 0
        ):
            raise ValueError(
                "num_minibatches must be a positive divisor of "
                "steps_per_environment_per_update * num_parallel_envs."
            )

        self.num_agents = len(self.metadata.agent_names)
        self.agent_names = self.metadata.agent_names
        self.parameter_group_labels = parameter_group_labels(
            self.agent_names,
            config.agent_parameter_groups,
        )
        self.execution_groups = build_execution_groups(
            self.metadata,
            self.parameter_group_labels,
        )
        self.critic_input_mode = _validate_critic_input_mode(config.critic_input_mode)
        self.critic_input_dims = tuple(
            _critic_input_dim(self.metadata, group, self.critic_input_mode)
            for group in self.execution_groups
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
        self.agent_constraint_count = len(self.agent_constraint_names)

        self.is_discrete = self.metadata.action_type == "discrete"
        self.networks = tuple(
            _build_network(config, group, self.metadata.action_type)
            for group in self.execution_groups
        )

        learning_rate = float(config.learning_rate)
        if config.anneal_learning_rate:
            schedule = optax.linear_schedule(
                init_value=learning_rate,
                end_value=0.0,
                transition_steps=max(
                    1,
                    self.constraint_schedule.total_updates
                    * int(config.ppo_epochs)
                    * int(config.num_minibatches),
                ),
            )
            optimizer = optax.adam(schedule, eps=1e-5)
        else:
            optimizer = optax.adam(learning_rate, eps=1e-5)

        self.optimizer = optax.chain(
            optax.clip_by_global_norm(config.max_gradient_norm),
            optimizer,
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
            "actor_loss",
            "critic_loss",
            "entropy",
            "ratio",
            "approx_kl",
            "clip_fraction",
            *(("policy_std_mean",) if not self.is_discrete else ()),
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

    def initialize(self, key: jax.Array) -> MAPPOLearnerState:
        """Create parameters, optimizer state, and RNG without reading data."""
        split_keys = jax.random.split(key, len(self.execution_groups) + 1)
        next_key = split_keys[0]
        params = {
            group.key: _initial_parameters(
                network,
                group,
                critic_input_dim,
                parameter_key,
            )
            for group, network, critic_input_dim, parameter_key in zip(
                self.execution_groups,
                self.networks,
                self.critic_input_dims,
                split_keys[1:],
                strict=True,
            )
        }
        rollout_state = None
        if self.env_state_spec is not None:
            batch_size = self.config.num_parallel_envs
            # Shape-only buffers are replaced by reset on the first update.
            rollout_state = MAPPORolloutState(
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
                critic_observations={
                    group.key: jnp.zeros(
                        (len(group.agent_names), batch_size, width), jnp.float32
                    )
                    for group, width in zip(self.execution_groups, self.critic_input_dims, strict=True)
                },
                active=jnp.zeros((batch_size,), jnp.bool_),
                rng=next_key,
            )
        return MAPPOLearnerState(
            params=params,
            opt_state=self.optimizer.init(params),
            constraint_multipliers=jnp.zeros(
                (len(self.all_constraint_names),), dtype=jnp.float32
            ),
            rng=next_key,
            update_count=jnp.asarray(0, dtype=jnp.int32),
            rollout_state=rollout_state,
        )

    def _sample_actions(self, policy_output, rng: jax.Array):
        if self.is_discrete:
            # (num_agents, num_environments, action_dim, discrete_action_bins)
            logits, _ = policy_output
            num_agents, num_environments, action_dim, num_action_bins = logits.shape
            num_action_components = num_agents * num_environments * action_dim
            action_keys = jax.random.split(rng, num_action_components)
            flat_logits = logits.reshape(num_action_components, num_action_bins)
            flat_actions = jax.vmap(
                lambda action_logits, action_key: jax.random.categorical(
                    action_key, action_logits
                )
            )(flat_logits, action_keys).astype(jnp.int32)
            flat_log_probabilities = jax.nn.log_softmax(flat_logits, axis=-1)
            selected_log_probabilities = flat_log_probabilities[
                jnp.arange(num_action_components), flat_actions
            ]
            actions = flat_actions.reshape(num_agents, num_environments, action_dim)
            log_probabilities = selected_log_probabilities.reshape(
                num_agents, num_environments, action_dim
            ).sum(axis=-1)
            return actions, log_probabilities
        else:
            action_means, _, log_stds = policy_output
            agent_rngs = jax.random.split(rng, action_means.shape[0])
            return jax.vmap(sample_gaussian)(action_means, log_stds, agent_rngs)

    def _initialize_rollout_state(
        self,
        rng: jax.Array,
        episode_batch: dict[str, dict[str, jax.Array]],
    ) -> MAPPORolloutState:
        rng, reset_rng = jax.random.split(rng)
        batch_size = int(self.config.num_parallel_envs)
        reset_keys = jax.random.split(reset_rng, batch_size)
        initial_steps = slice_episode_step(episode_batch, 0)
        env_state, time_step = self._reset_environments(
            reset_keys,
            initial_steps,
        )
        observations = group_observations(
            time_step.observations, self.observation_component_indices,
        )
        critic_observations = build_critic_inputs(
            observations,
            time_step.global_observation,
            time_step.observations,
            self.execution_groups,
            self.critic_input_mode,
        )
        return MAPPORolloutState(
            env_state=env_state,
            observations=observations,
            critic_observations=critic_observations,
            active=jnp.ones((batch_size,), dtype=jnp.bool_),
            rng=rng,
        )

    def _constraint_penalty_and_violations(
        self,
        time_step,
        agent_constraint_penalties: jax.Array,
        global_constraint_penalties: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Apply penalties only where constraints apply.

        Return penalties (environment, agent) and violations (environment,
        constraint). Global penalties apply to each agent; logged device
        violations sum across agents. Reward scaling stays in the rollout.
        """
        constraint_penalty = jnp.zeros_like(
            time_step.costs.normalised_agent, dtype=jnp.float32
        )

        if self.agent_constraint_names:
            agent_constraints = jnp.stack(
                [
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
                ],
                axis=-1,
            )
            constraint_penalty = constraint_penalty + jnp.tensordot(
                agent_constraints,
                agent_constraint_penalties,
                axes=([-1], [0]),
            )

        if self.global_constraint_names:
            global_constraints = jnp.stack(
                [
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
                ],
                axis=-1,
            )
            global_penalty = global_constraints @ global_constraint_penalties
            constraint_penalty = constraint_penalty + global_penalty[:, None]

        all_vio_parts = []
        if self.agent_constraint_names:
            all_vio_parts.append(jnp.sum(agent_constraints, axis=1))
        if self.global_constraint_names:
            all_vio_parts.append(global_constraints)
        all_vio = (
            jnp.concatenate(all_vio_parts, axis=-1)
            if all_vio_parts
            else jnp.zeros(
                (int(self.config.num_parallel_envs), 0),
                dtype=jnp.float32,
            )
        )
        return constraint_penalty, all_vio

    def _collect_trajectories(
        self,
        params,
        rollout_state: MAPPORolloutState,
        episode_batch: dict[str, dict[str, jax.Array]],
        constraint_penalties: jax.Array,
        start_step: jax.Array | int = 0,
    ):

        agent_constraint_penalties = constraint_penalties[: self.agent_constraint_count]
        global_constraint_penalties = constraint_penalties[
            self.agent_constraint_count :
        ]

        def step_function(carry, next_time_index):
            current_rollout_state = carry
            next_rng, sample_rng, step_rng = jax.random.split(
                current_rollout_state.rng, 3
            )
            active = current_rollout_state.active  # bool (B,)
            policy_obs = {
                group.key: zero_inactive_rows(
                    current_rollout_state.observations[group.key],
                    active,
                    env_axis=1,
                )
                for group in self.execution_groups
            }
            policy_critic_obs = {
                group.key: zero_inactive_rows(
                    current_rollout_state.critic_observations[group.key],
                    active,
                    env_axis=1,
                )
                for group in self.execution_groups
            }
            policy_output = {
                group.key: _apply_policy(
                    network,
                    params[group.key],
                    policy_obs[group.key],
                    policy_critic_obs[group.key],
                    group.parameter_set_indices,
                )
                for group, network in zip(
                    self.execution_groups,
                    self.networks,
                    strict=True,
                )
            }
            values = {
                group.key: zero_inactive_rows(
                    policy_output[group.key][1],
                    active,
                    env_axis=1,
                )
                for group in self.execution_groups
            }
            sample_keys = group_rngs(sample_rng, len(self.execution_groups))
            sampled = {
                group.key: self._sample_actions(
                    policy_output[group.key],
                    group_key,
                )
                for group, group_key in zip(
                    self.execution_groups,
                    sample_keys,
                    strict=True,
                )
            }
            actions = {
                group.key: zero_inactive_rows(
                    sampled[group.key][0],
                    active,
                    env_axis=1,
                )
                for group in self.execution_groups
            }
            log_probabilities = {
                group.key: zero_inactive_rows(
                    sampled[group.key][1],
                    active,
                    env_axis=1,
                )
                for group in self.execution_groups
            }
            env_actions = flatten_group_actions(actions, self.action_component_indices)

            step_keys = jax.random.split(step_rng, int(self.config.num_parallel_envs))
            next_episode_steps = slice_episode_step(
                episode_batch,
                next_time_index,
            )
            candidate_state, time_step, _ = self._step_environments(
                step_keys,
                current_rollout_state.env_state,
                env_actions,
                next_episode_steps,
            )

            # ``env.step`` remains vectorised for a static scan. Rows that ended
            # earlier retain their terminal state and emit zero-valued filler.
            next_env_state = select_environment_rows(
                active,
                candidate_state,
                current_rollout_state.env_state,
            )
            candidate_obs = group_observations(
                time_step.observations, self.observation_component_indices,
            )
            candidate_critic_obs = build_critic_inputs(
                candidate_obs,
                time_step.global_observation,
                time_step.observations,
                self.execution_groups,
                self.critic_input_mode,
            )
            ended = time_step.terminated | time_step.truncated
            continuing = active & ~ended
            next_observations = {
                group.key: jnp.where(
                    continuing[None, :, None],
                    candidate_obs[group.key],
                    current_rollout_state.observations[group.key],
                )
                for group in self.execution_groups
            }
            next_critic_observations = {
                group.key: jnp.where(
                    continuing[None, :, None],
                    candidate_critic_obs[group.key],
                    current_rollout_state.critic_observations[group.key],
                )
                for group in self.execution_groups
            }

            base_reward = jnp.swapaxes(time_step.rewards, 0, 1)
            constraint_penalty, all_vio = self._constraint_penalty_and_violations(
                time_step,
                agent_constraint_penalties,
                global_constraint_penalties,
            )

            reward_stack = jax.lax.stop_gradient(
                base_reward - jnp.swapaxes(constraint_penalty, 0, 1) / 1000.0
            )
            valid_stack = jnp.broadcast_to(active[None, :], reward_stack.shape)
            reward_stack = jnp.where(valid_stack, reward_stack, 0.0)
            discount_stack = jnp.broadcast_to(
                time_step.discount[None, :], reward_stack.shape
            )
            discount_stack = jnp.where(valid_stack, discount_stack, 0.0)
            step_cost = jnp.sum(
                jnp.asarray(time_step.costs.raw_agent, dtype=jnp.float32),
                axis=-1,
            ) + jnp.asarray(time_step.costs.raw_global_extra, dtype=jnp.float32)
            step_cost = jnp.where(active, step_cost, 0.0)
            all_vio = jnp.where(active[:, None], all_vio, 0.0)

            grouped_rewards = {
                group.key: reward_stack[
                    jnp.asarray(group.agent_indices, dtype=jnp.int32)
                ]
                for group in self.execution_groups
            }
            grouped_valid = {
                group.key: valid_stack[
                    jnp.asarray(group.agent_indices, dtype=jnp.int32)
                ]
                for group in self.execution_groups
            }
            grouped_discounts = {
                group.key: discount_stack[
                    jnp.asarray(group.agent_indices, dtype=jnp.int32)
                ]
                for group in self.execution_groups
            }
            transition = MAPPOTransition(
                discount=grouped_discounts,
                valid=grouped_valid,
                action=actions,
                value=values,
                reward=grouped_rewards,
                log_prob=log_probabilities,
                obs=policy_obs,
                critic_obs=policy_critic_obs,
                info={
                    "cost": step_cost,
                    "all_vio": all_vio,
                },
            )
            next_rollout_state = current_rollout_state.replace(
                env_state=next_env_state,
                observations=next_observations,
                critic_observations=next_critic_observations,
                active=continuing,
                rng=next_rng,
            )
            return next_rollout_state, transition

        next_time_indices = episode_next_time_indices(
            num_steps=int(self.config.steps_per_environment_per_update),
            episode_length=int(self.env.episode_length),
            start_step=start_step,
        )
        final_rollout_state, trajectory_batch = jax.lax.scan(
            step_function,
            rollout_state,
            next_time_indices,
        )

        final_policy_obs = {
            group.key: zero_inactive_rows(
                final_rollout_state.observations[group.key],
                final_rollout_state.active,
                env_axis=1,
            )
            for group in self.execution_groups
        }
        final_critic_obs = {
            group.key: zero_inactive_rows(
                final_rollout_state.critic_observations[group.key],
                final_rollout_state.active,
                env_axis=1,
            )
            for group in self.execution_groups
        }
        final_values = {
            group.key: zero_inactive_rows(
                _apply_policy(
                    network,
                    params[group.key],
                    final_policy_obs[group.key],
                    final_critic_obs[group.key],
                    group.parameter_set_indices,
                )[1],
                final_rollout_state.active,
                env_axis=1,
            )
            for group, network in zip(
                self.execution_groups,
                self.networks,
                strict=True,
            )
        }
        return final_rollout_state, trajectory_batch, final_values

    def _compute_advantages(
        self,
        trajectory_batch: MAPPOTransition,
        final_values: Mapping[str, jax.Array],
    ):
        gamma = jnp.asarray(self.config.gamma, dtype=jnp.float32)
        gae_lambda = jnp.asarray(self.config.gae_lambda, dtype=jnp.float32)
        advantages: dict[str, jax.Array] = {}
        targets: dict[str, jax.Array] = {}
        for group in self.execution_groups:
            key = group.key
            advantages[key], targets[key] = gae(
                trajectory_batch.reward[key],
                trajectory_batch.value[key],
                trajectory_batch.discount[key],
                trajectory_batch.valid[key],
                final_values[key],
                gamma,
                gae_lambda,
            )
        return advantages, targets

    def _loss(
        self,
        network: MAPPOPolicy | MAPPODiscretePolicy,
        params,
        trajectory_batch: MAPPOBatch,
        advantages,
        targets,
    ):
        policy_output = network.apply(
            params,
            trajectory_batch.obs,
            trajectory_batch.critic_obs,
        )
        values = policy_output[1]
        valid = trajectory_batch.valid

        if self.is_discrete:
            logits = policy_output[0]  # (minibatch, action_dim, discrete_action_bins)
            log_action_probabilities = jax.nn.log_softmax(logits, axis=-1)
            # (minibatch, action_dim)
            action_indices = trajectory_batch.action.astype(jnp.int32)
            log_probability_per_dimension = jnp.take_along_axis(
                log_action_probabilities, action_indices[..., None], axis=-1
            ).squeeze(-1)
            log_probabilities = log_probability_per_dimension.sum(axis=-1)
            entropy_per_sample = (
                -(jax.nn.softmax(logits, axis=-1) * log_action_probabilities)
                .sum(axis=-1)
                .sum(axis=-1)
            )
        else:
            action_means, _, log_stds = policy_output
            log_probabilities = gaussian_log_prob(
                trajectory_batch.action, action_means, log_stds
            )
            entropy_per_sample = jnp.broadcast_to(
                gaussian_entropy(log_stds), valid.shape
            )

        entropy = masked_mean(entropy_per_sample, valid)

        clipped_value_prediction = trajectory_batch.value + (
            values - trajectory_batch.value
        ).clip(
            -self.config.clip_epsilon,
            self.config.clip_epsilon,
        )
        value_loss = 0.5 * masked_mean(
            jnp.maximum(
                jnp.square(values - targets),
                jnp.square(clipped_value_prediction - targets),
            ),
            valid,
        )

        advantage_mean = masked_mean(advantages, valid)
        advantage_variance = masked_mean(jnp.square(advantages - advantage_mean), valid)
        advantages = jnp.where(
            valid,
            (advantages - advantage_mean) / jnp.sqrt(advantage_variance + 1e-8),
            0.0,
        )
        log_prob_delta = jnp.where(
            valid, log_probabilities - trajectory_batch.log_prob, 0.0
        )
        ratio = jnp.exp(log_prob_delta)
        approx_kl = masked_mean((ratio - 1.0) - log_prob_delta, valid)
        clip_fraction = masked_mean(
            (jnp.abs(ratio - 1.0) > self.config.clip_epsilon).astype(jnp.float32),
            valid,
        )
        policy_std_mean = (
            jnp.mean(jnp.exp(policy_output[2]))
            if not self.is_discrete
            else jnp.asarray(0.0, dtype=jnp.float32)
        )
        loss_actor_1 = ratio * advantages
        loss_actor_2 = (
            jnp.clip(
                ratio,
                1.0 - self.config.clip_epsilon,
                1.0 + self.config.clip_epsilon,
            )
            * advantages
        )
        actor_loss = -masked_mean(jnp.minimum(loss_actor_1, loss_actor_2), valid)

        total_loss = (
            actor_loss
            + self.config.value_loss_coefficient * value_loss
            - self.config.entropy_coefficient * entropy
        )
        return total_loss, {
            "actor_loss": actor_loss,
            "critic_loss": value_loss,
            "entropy": entropy,
            "ratio": masked_mean(ratio, valid),
            "approx_kl": approx_kl,
            "clip_fraction": clip_fraction,
            "policy_std_mean": policy_std_mean,
        }

    def _prepare_agent_batches(
        self,
        trajectory_batch: MAPPOTransition,
        advantages,
        targets,
    ):
        prepared: dict[str, MAPPOBatch] = {}
        prepared_advantages: dict[str, jax.Array] = {}
        prepared_targets: dict[str, jax.Array] = {}
        for group in self.execution_groups:
            key = group.key
            prepared[key] = MAPPOBatch(
                valid=_flatten_time_and_environment_axes(trajectory_batch.valid[key]),
                action=_flatten_time_and_environment_axes(trajectory_batch.action[key]),
                value=_flatten_time_and_environment_axes(trajectory_batch.value[key]),
                log_prob=_flatten_time_and_environment_axes(
                    trajectory_batch.log_prob[key]
                ),
                obs=_flatten_time_and_environment_axes(trajectory_batch.obs[key]),
                critic_obs=_flatten_time_and_environment_axes(
                    trajectory_batch.critic_obs[key]
                ),
            )
            prepared_advantages[key] = _flatten_time_and_environment_axes(
                advantages[key]
            )
            prepared_targets[key] = _flatten_time_and_environment_axes(targets[key])
        return prepared, prepared_advantages, prepared_targets

    def _grouped_loss(self, params, trajectories, advantages, targets):
        """Return one mean gradient per parameter set and agent-weighted metrics."""
        objective = jnp.asarray(0.0, dtype=jnp.float32)
        metrics_sum = None
        for group, network in zip(
            self.execution_groups,
            self.networks,
            strict=True,
        ):
            indices = jnp.asarray(group.parameter_set_indices, dtype=jnp.int32)
            parameters_by_agent = jax.tree.map(
                lambda value: value[indices],
                params[group.key],
            )
            (agent_losses, agent_metrics) = jax.vmap(
                lambda agent_params, trajectory, agent_advantages, agent_targets: (
                    self._loss(
                        network,
                        agent_params,
                        trajectory,
                        agent_advantages,
                        agent_targets,
                    )
                )
            )(
                parameters_by_agent,
                trajectories[group.key],
                advantages[group.key],
                targets[group.key],
            )
            parameter_counts = tuple(
                group.parameter_set_indices.count(parameter_set_index)
                for parameter_set_index in range(group.num_parameter_sets)
            )
            gradient_weights = jnp.asarray(
                tuple(
                    1.0 / parameter_counts[parameter_set_index]
                    for parameter_set_index in group.parameter_set_indices
                ),
                dtype=jnp.float32,
            )
            objective = objective + jnp.sum(agent_losses * gradient_weights)

            group_weight = jnp.asarray(
                len(group.agent_names) / self.num_agents,
                dtype=jnp.float32,
            )
            group_metrics = {
                "total_loss": jnp.mean(agent_losses),
                **{name: jnp.mean(values) for name, values in agent_metrics.items()},
            }
            weighted_metrics = jax.tree.map(
                lambda value: group_weight * value,
                group_metrics,
            )
            metrics_sum = (
                weighted_metrics
                if metrics_sum is None
                else jax.tree.map(
                    jnp.add,
                    metrics_sum,
                    weighted_metrics,
                )
            )
        return objective, metrics_sum

    def _update_minibatch(
        self,
        params,
        opt_state,
        trajectory,
        advantages,
        targets,
    ):
        """Update every parameter set, or preserve state for empty filler."""

        def apply_update(carry):
            current_parameters, current_optimizer_state = carry
            gradient_function = jax.value_and_grad(self._grouped_loss, has_aux=True)
            (_, metrics), gradients = gradient_function(
                current_parameters,
                trajectory,
                advantages,
                targets,
            )
            updates, updated_optimizer_state = self.optimizer.update(
                gradients, current_optimizer_state, current_parameters
            )
            updated_parameters = optax.apply_updates(current_parameters, updates)
            return (updated_parameters, updated_optimizer_state), {
                **metrics,
                "valid_minibatch": jnp.asarray(1.0, dtype=jnp.float32),
            }

        def skip_update(carry):
            zero = jnp.asarray(0.0, dtype=jnp.float32)
            metrics = {
                "total_loss": zero,
                "actor_loss": zero,
                "critic_loss": zero,
                "entropy": zero,
                "ratio": zero,
                "approx_kl": zero,
                "clip_fraction": zero,
                "policy_std_mean": zero,
                "valid_minibatch": zero,
            }
            return carry, metrics

        first_group = self.execution_groups[0].key
        return jax.lax.cond(
            jnp.any(trajectory[first_group].valid),
            apply_update,
            skip_update,
            (params, opt_state),
        )

    def _update_epoch(
        self,
        params,
        opt_state,
        rng: jax.Array,
        agent_batch,
        agent_advantages,
        agent_targets,
    ):
        first_group = self.execution_groups[0].key
        per_agent_batch_size = agent_batch[first_group].valid.shape[1]
        if per_agent_batch_size % self.config.num_minibatches != 0:
            raise ValueError(
                "steps_per_environment_per_update * num_parallel_envs must be "
                "divisible by num_minibatches."
            )
        per_agent_minibatch_size = per_agent_batch_size // self.config.num_minibatches
        # All agents share one environment-validity mask, so a shared
        # permutation makes every minibatch either valid or empty for all A.
        permutation = jax.random.permutation(rng, per_agent_batch_size)
        shuffled_trajectories = jax.tree.map(
            lambda values: jnp.take(values, permutation, axis=1), agent_batch
        )
        shuffled_advantages = jax.tree.map(
            lambda values: jnp.take(values, permutation, axis=1),
            agent_advantages,
        )
        shuffled_targets = jax.tree.map(
            lambda values: jnp.take(values, permutation, axis=1),
            agent_targets,
        )

        def _reshape_minibatches(x):
            return x.reshape(
                (x.shape[0], self.config.num_minibatches, per_agent_minibatch_size)
                + x.shape[2:]
            )

        minibatch_trajectories = jax.tree.map(
            _reshape_minibatches, shuffled_trajectories
        )
        minibatch_advantages = jax.tree.map(
            _reshape_minibatches,
            shuffled_advantages,
        )
        minibatch_targets = jax.tree.map(
            _reshape_minibatches,
            shuffled_targets,
        )

        minibatch_trajectories = jax.tree.map(
            lambda x: jnp.swapaxes(x, 0, 1), minibatch_trajectories
        )
        minibatch_advantages = jax.tree.map(
            lambda x: jnp.swapaxes(x, 0, 1), minibatch_advantages
        )
        minibatch_targets = jax.tree.map(
            lambda x: jnp.swapaxes(x, 0, 1), minibatch_targets
        )

        def scan_minibatch(carry, minibatch_data):
            current_parameters, current_optimizer_state = carry
            trajectory_minibatch, advantage_minibatch, target_minibatch = minibatch_data
            return self._update_minibatch(
                current_parameters,
                current_optimizer_state,
                trajectory_minibatch,
                advantage_minibatch,
                target_minibatch,
            )

        (updated_parameters, updated_optimizer_state), minibatch_metrics = jax.lax.scan(
            scan_minibatch,
            (params, opt_state),
            (minibatch_trajectories, minibatch_advantages, minibatch_targets),
        )
        valid_minibatches = minibatch_metrics["valid_minibatch"]
        metrics = {
            name: masked_mean(values, valid_minibatches)
            for name, values in minibatch_metrics.items()
            if name != "valid_minibatch"
        }
        return updated_parameters, updated_optimizer_state, metrics

    def _update_epochs(
        self,
        params,
        opt_state,
        rng: jax.Array,
        agent_batch,
        agent_advantages,
        agent_targets,
    ):
        epoch_rngs = jax.random.split(rng, self.config.ppo_epochs)

        def _scan_epoch(carry, epoch_rng):
            current_parameters, current_optimizer_state = carry
            current_parameters, current_optimizer_state, metrics = self._update_epoch(
                current_parameters,
                current_optimizer_state,
                epoch_rng,
                agent_batch,
                agent_advantages,
                agent_targets,
            )
            return (current_parameters, current_optimizer_state), metrics

        (updated_parameters, updated_optimizer_state), epoch_metrics = jax.lax.scan(
            _scan_epoch,
            (params, opt_state),
            epoch_rngs,
        )
        return (
            updated_parameters,
            updated_optimizer_state,
            jax.tree.map(jnp.mean, epoch_metrics),
        )

    def update(
        self,
        learner_state: MAPPOLearnerState,
        episode_batch: EpisodeBatch,
    ) -> tuple[MAPPOLearnerState, TrainingMetrics]:
        """Run one rollout and PPO update."""
        return self._compiled_update(learner_state, episode_batch)

    def _update(
        self,
        learner_state: MAPPOLearnerState,
        episode_batch: EpisodeBatch,
    ) -> tuple[MAPPOLearnerState, TrainingMetrics]:
        after_rollout_rng, rollout_rng = jax.random.split(learner_state.rng)
        next_rng, update_rng = jax.random.split(after_rollout_rng)
        start_step = (
            learner_state.update_count % self.rollouts_per_episode
        ) * self.config.steps_per_environment_per_update
        if learner_state.rollout_state is None:
            rollout_state = self._initialize_rollout_state(rollout_rng, episode_batch)
        else:
            rollout_state = jax.lax.cond(
                start_step == 0,
                lambda: self._initialize_rollout_state(rollout_rng, episode_batch),
                lambda: learner_state.rollout_state,
            )
        final_rollout, trajectory, final_values = self._collect_trajectories(
            learner_state.params,
            rollout_state,
            episode_batch,
            reward_penalties(
                self.constraint_schedule,
                learner_state.constraint_multipliers,
            ),
            start_step=start_step,
        )

        mean_cost = jnp.mean(jnp.sum(trajectory.info["cost"], axis=0))
        reward_stack = jnp.concatenate(
            tuple(trajectory.reward[group.key] for group in self.execution_groups),
            axis=1,
        )
        mean_episode_return = jnp.mean(jnp.sum(reward_stack, axis=0))
        mean_violations = jnp.mean(
            jnp.sum(trajectory.info["all_vio"], axis=0),
            axis=0,
        )
        mean_violations = mean_violations / self.constraint_denoms
        advantages, targets = self._compute_advantages(
            trajectory,
            final_values,
        )
        agent_batch, agent_advantages, agent_targets = self._prepare_agent_batches(
            trajectory, advantages, targets
        )
        params, opt_state, update_metrics = self._update_epochs(
            learner_state.params,
            learner_state.opt_state,
            update_rng,
            agent_batch,
            agent_advantages,
            agent_targets,
        )
        update_count = learner_state.update_count + jnp.asarray(1, dtype=jnp.int32)
        next_multipliers = update_multipliers(
            self.constraint_schedule,
            learner_state.constraint_multipliers,
            mean_violations,
            update_count,
        )
        next_state = learner_state.replace(
            params=params,
            opt_state=opt_state,
            constraint_multipliers=next_multipliers,
            rng=next_rng,
            update_count=update_count,
            rollout_state=final_rollout if self.rollouts_per_episode > 1 else None,
        )
        learning_metrics = (
            update_metrics["actor_loss"],
            update_metrics["critic_loss"],
            update_metrics["entropy"],
            update_metrics["ratio"],
            update_metrics["approx_kl"],
            update_metrics["clip_fraction"],
            *((update_metrics["policy_std_mean"],) if not self.is_discrete else ()),
        )
        base_metrics = jnp.stack(
            (
                mean_episode_return,
                mean_cost,
                jnp.sum(mean_violations),
                *learning_metrics,
            )
        ).astype(jnp.float32)
        metric_parts = [base_metrics, mean_violations]
        if self.constraint_schedule.mode == "hard":
            metric_parts.append(learner_state.constraint_multipliers)
        return next_state, TrainingMetrics(metric_values=jnp.concatenate(metric_parts))

    def build_policy(
        self,
        learner_state: MAPPOLearnerState,
    ) -> "MAPPOInferencePolicy":
        return MAPPOInferencePolicy(
            parameters=learner_state.params,
            networks=self.networks,
            execution_groups=self.execution_groups,
            metadata=self.metadata,
            critic_input_mode=self.critic_input_mode,
        )

    def export_policy(
        self,
        learner_state: MAPPOLearnerState,
        metadata: EnvironmentMetadata,
    ) -> PolicyArtifact:
        if metadata != self.metadata:
            raise ValueError(
                "Policy export metadata must match the learner environment."
            )
        return PolicyArtifact(
            algorithm=self.algorithm_name,
            parameter_bytes=serialization.to_bytes(learner_state.params),
            policy_config=_policy_config(
                self.config,
                self.parameter_group_labels,
            ),
        )


@struct.dataclass
class MAPPOInferencePolicy:
    """Feed-forward MAPPO controller containing inference parameters only."""

    parameters: Any
    networks: tuple[MAPPOPolicy | MAPPODiscretePolicy, ...] = struct.field(
        pytree_node=False
    )
    execution_groups: tuple[ExecutionGroup, ...] = struct.field(pytree_node=False)
    metadata: EnvironmentMetadata = struct.field(pytree_node=False)
    critic_input_mode: str = struct.field(pytree_node=False)
    diagnostic_names: ClassVar[tuple[str, ...]] = ("value", "log_prob")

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
        critic_observations = build_critic_inputs(
            observations,
            time_step.global_observation,
            time_step.observations,
            self.execution_groups,
            self.critic_input_mode,
        )
        policy_output = {
            group.key: _apply_policy(
                network,
                self.parameters[group.key],
                observations[group.key],
                critic_observations[group.key],
                group.parameter_set_indices,
            )
            for group, network in zip(
                self.execution_groups,
                self.networks,
                strict=True,
            )
        }
        if self.metadata.action_type == "continuous":
            group_keys = group_rngs(key, len(self.execution_groups))
            actions = {}
            values = {}
            log_probabilities = {}
            for group, group_key in zip(
                self.execution_groups,
                group_keys,
                strict=True,
            ):
                action_means, group_values, log_stds = policy_output[group.key]
                values[group.key] = group_values
                if deterministic:
                    group_actions = action_means
                    group_log_probs = jax.vmap(gaussian_log_prob)(
                        group_actions,
                        action_means,
                        log_stds,
                    )
                else:
                    agent_keys = jax.random.split(
                        group_key,
                        len(group.agent_names),
                    )
                    group_actions, group_log_probs = jax.vmap(sample_gaussian)(
                        action_means,
                        log_stds,
                        agent_keys,
                    )
                actions[group.key] = group_actions
                log_probabilities[group.key] = group_log_probs
        else:
            group_keys = group_rngs(key, len(self.execution_groups))
            actions = {}
            values = {}
            log_probabilities = {}
            for group, group_key in zip(
                self.execution_groups,
                group_keys,
                strict=True,
            ):
                logits, group_values = policy_output[group.key]
                values[group.key] = group_values
                group_actions = (
                    jnp.argmax(logits, axis=-1).astype(jnp.int32)
                    if deterministic
                    else _sample_discrete_policy(logits, group_key)
                )
                selected_log_probs = jnp.take_along_axis(
                    jax.nn.log_softmax(logits, axis=-1),
                    group_actions[..., None],
                    axis=-1,
                ).squeeze(-1)
                actions[group.key] = group_actions
                log_probabilities[group.key] = jnp.sum(selected_log_probs, axis=-1)

        value_stack = stack_group_scalars_in_agent_order(
            values,
            self.execution_groups,
        )
        log_prob_stack = stack_group_scalars_in_agent_order(
            log_probabilities,
            self.execution_groups,
        )
        diagnostics = PolicyDiagnostics(
            agent_diagnostics=jnp.stack((value_stack, log_prob_stack), axis=-1).astype(
                jnp.float32
            )
        )
        return (
            flatten_group_actions(
                actions,
                group_component_indices(
                    self.metadata.action_specs, self.execution_groups
                ),
            ),
            policy_state,
            diagnostics,
        )


def _sample_discrete_policy(logits: jax.Array, key: jax.Array) -> jax.Array:
    """Sample factored logits ``(..., D, N)`` as int32 ``(..., D)``."""
    return jax.random.categorical(key, logits, axis=-1).astype(jnp.int32)


def _build_learner(config: _MAPPOConfig, env: Any) -> Learner:
    implementation = MAPPOLearner(config, env)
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
    fields: dict[str, Any],
) -> MAPPOPolicyConfig:
    """Decode only this algorithm's exact versioned policy config type."""
    expected = f"{MAPPOPolicyConfig.__module__}:{MAPPOPolicyConfig.__qualname__}"
    if type_name != expected:
        raise ValueError(
            f"MAPPO policy config type must be {expected!r}, found {type_name!r}."
        )
    decoded_fields = dict(fields)
    labels = decoded_fields.get("parameter_group_labels")
    if not isinstance(labels, (list, tuple)):
        raise TypeError(
            "MAPPO policy config parameter_group_labels must be a sequence."
        )
    decoded_fields["parameter_group_labels"] = tuple(labels)
    for name in ("hidden_dims", "actor_hidden_dims", "critic_hidden_dims"):
        if decoded_fields.get(name) is not None:
            decoded_fields[name] = tuple(decoded_fields[name])
    config = MAPPOPolicyConfig(**decoded_fields)
    activation, initial_log_std = _policy_hyperparameters(config)
    for label in config.parameter_group_labels:
        if label is not None and (not isinstance(label, str) or not label):
            raise ValueError(
                "MAPPO policy parameter-group labels must be non-empty strings or null."
            )
    return MAPPOPolicyConfig(
        config.hidden_dims,
        activation,
        initial_log_std,
        config.parameter_group_labels,
        _validate_critic_input_mode(config.critic_input_mode),
        config.actor_hidden_dims,
        config.critic_hidden_dims,
    )


def _load_policy_for_algorithm(
    artifact: PolicyArtifact,
    metadata: EnvironmentMetadata,
    expected_algorithm: str,
) -> MAPPOInferencePolicy:
    if artifact.algorithm != expected_algorithm:
        raise ValueError(
            f"{expected_algorithm} cannot load algorithm={artifact.algorithm!r}."
        )
    if not isinstance(artifact.policy_config, MAPPOPolicyConfig):
        raise TypeError("MAPPO artifact policy_config must be MAPPOPolicyConfig.")
    critic_input_mode = _validate_critic_input_mode(
        artifact.policy_config.critic_input_mode
    )
    execution_groups = build_execution_groups(
        metadata,
        artifact.policy_config.parameter_group_labels,
    )
    networks = tuple(
        _build_network(artifact.policy_config, group, metadata.action_type)
        for group in execution_groups
    )
    parameter_keys = jax.random.split(
        jax.random.PRNGKey(0),
        len(execution_groups),
    )
    template = {
        group.key: _initial_parameters(
            network,
            group,
            _critic_input_dim(
                metadata,
                group,
                critic_input_mode,
            ),
            parameter_key,
        )
        for group, network, parameter_key in zip(
            execution_groups,
            networks,
            parameter_keys,
            strict=True,
        )
    }
    parameters = serialization.from_bytes(template, artifact.parameter_bytes)
    return MAPPOInferencePolicy(
        parameters=parameters,
        networks=networks,
        execution_groups=execution_groups,
        metadata=metadata,
        critic_input_mode=critic_input_mode,
    )


def _load_policy(
    artifact: PolicyArtifact,
    metadata: EnvironmentMetadata,
) -> MAPPOInferencePolicy:
    return _load_policy_for_algorithm(artifact, metadata, ALGORITHM_NAME)


def _load_primal_dual_policy(
    artifact: PolicyArtifact,
    metadata: EnvironmentMetadata,
) -> MAPPOInferencePolicy:
    return _load_policy_for_algorithm(
        artifact,
        metadata,
        PRIMAL_DUAL_ALGORITHM_NAME,
    )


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


MAPPO = AlgorithmDefinition(
    name=ALGORITHM_NAME,
    config_class=TrainingConfig,
    learn=learn,
    build_learner=_build_learner,
    load_policy=_load_policy,
    decode_policy_config=_decode_policy_config,
    constraint_mode="soft",
    requires_complete_episodes=False,
    metrics_to_track=MAPPO_METRICS_TO_TRACK,
)

PRDL_MAPPO = AlgorithmDefinition(
    name=PRIMAL_DUAL_ALGORITHM_NAME,
    config_class=PrimalDualTrainingConfig,
    learn=learn,
    build_learner=_build_learner,
    load_policy=_load_primal_dual_policy,
    decode_policy_config=_decode_policy_config,
    constraint_mode="hard",
    requires_complete_episodes=False,
    metrics_to_track=MAPPO_METRICS_TO_TRACK,
)
