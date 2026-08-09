"""MAPPO with exact-shape agent batching and explicit parameter sharing."""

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

from sageflex.algorithms.api import (
    AlgorithmCapabilities,
    AlgorithmEntry,
    ControllerContext,
    EnvMetadata,
    EpisodeBatch,
    Learner,
    PolicyArtifact,
    PolicyInfo,
    TrackingMetrics,
    TrainMetrics,
    build_env_metadata,
    validate_capabilities,
)
from sageflex.algorithms.config import BaseTrainingConfig
from sageflex.algorithms.primal_dual import (
    resolve_constraint_schedule,
    reward_penalties,
    update_multipliers,
)
from sageflex.types import Transition

from .tools.execution_groups import (
    ExecutionGroup as MAPPOExecutionGroup,
    build_execution_groups as _build_execution_groups,
    group_rngs as _group_rngs,
    group_values_to_agent_dict as _group_values_to_agent_dict,
    parameter_group_labels as _parameter_group_labels,
    stack_execution_groups as _stack_execution_groups,
    stack_group_scalars_in_agent_order as _stack_group_scalars_in_agent_order,
)
from .tools.rollout import (
    PPO_DIAGNOSTIC_METRICS,
    episode_next_time_indices,
    gae,
    gaussian_entropy,
    gaussian_log_prob,
    masked_mean,
    sample_gaussian,
    select_env_rows,
    slice_episode_step,
    stack_agent_obs,
    zero_inactive_rows,
)

ALGORITHM_NAME = "mappo"
PRIMAL_DUAL_ALGORITHM_NAME = "prdl-mappo"
CRITIC_INPUT_MODES = ("joint_obs_plus_local", "global_state_plus_local")

MAPPO_CAPABILITIES = AlgorithmCapabilities(
    action_types=("continuous", "discrete"),
    observation_rank=1,
    action_rank=1,
    homogeneous_observations=False,
    homogeneous_actions=False,
    uses_global_observation=True,
    constraint_regimes=("soft",),
    # Each update fresh-resets its scenario, so a published episode return is
    # only meaningful when the rollout spans the whole episode.
    requires_full_episode_updates=True,
)

PRDL_MAPPO_CAPABILITIES = AlgorithmCapabilities(
    action_types=("continuous", "discrete"),
    observation_rank=1,
    action_rank=1,
    homogeneous_observations=False,
    homogeneous_actions=False,
    uses_global_observation=True,
    constraint_regimes=("hard",),
    requires_full_episode_updates=True,
)

MAPPO_TRACKING_METRICS = TrackingMetrics(
    required=(
        "episode_return_mean",
        "cost",
        "normalized_constraint_violation_mean",
        *PPO_DIAGNOSTIC_METRICS,
    ),
    optional=("policy_std_mean",),
)


def _activation_function(name: str):
    """Return one exact built-in activation without an implicit fallback."""
    if name == "tanh":
        return nn.tanh
    if name == "relu":
        return nn.relu
    raise ValueError("activation must be exactly 'tanh' or 'relu'.")


def _policy_hyperparameters(config: Any) -> tuple[int, str, float]:
    """Validate values required to rebuild a MAPPO inference network."""
    if type(config.hidden_dim) is not int or config.hidden_dim <= 0:
        raise ValueError("hidden_dim must be a positive Python int.")
    if not isinstance(config.activation, str):
        raise TypeError("activation must be a string.")
    _activation_function(config.activation)

    log_std = np.asarray(config.init_log_std)
    if (
        log_std.shape
        or not np.issubdtype(log_std.dtype, np.number)
        or np.issubdtype(log_std.dtype, np.complexfloating)
    ):
        raise TypeError("init_log_std must be a real numeric scalar.")
    with np.errstate(over="ignore", invalid="ignore"):
        runtime_log_std = np.float32(log_std)
    if not np.isfinite(runtime_log_std):
        raise ValueError("init_log_std must remain finite in float32.")
    return config.hidden_dim, config.activation, float(runtime_log_std)


@struct.dataclass
class MAPPORolloutState:
    """Batched environment state carried through one fixed-length rollout."""

    env_state: object
    observations: dict[str, jax.Array]  # each float32 (A_group, B, O_group)
    critic_observations: dict[str, jax.Array]
    active: jax.Array  # bool (B,): rows that may emit one more transition
    rng: jax.Array  # uint32 (2,)


@struct.dataclass
class MAPPOLearnerState:
    """Complete optimizer state for one compiled learner chunk."""

    params: Any  # execution-group PyTree; leaves start with parameter-set count
    opt_state: Any
    constraint_multipliers: jax.Array  # float32 (C,)
    rng: jax.Array  # uint32 (2,)
    update_count: jax.Array  # int32 scalar


@dataclass(frozen=True)
class _MAPPOConfig(BaseTrainingConfig):
    """Neural, rollout, and critic choices shared by MAPPO methods.

    Inherits all fields from :class:`~sageflex.algorithms.config.BaseTrainingConfig`.
    """

    network_name: str = "hems"
    """Environment network to load (e.g. ``"hems"``)."""

    num_envstep_per_update: int = 96
    """Steps collected per environment before each policy update."""

    activation: str = "tanh"
    """Activation function for hidden layers — ``"tanh"`` or ``"relu"``."""

    hidden_dim: int = 16
    """Width of each hidden layer in the actor-critic network."""

    anneal_lr: bool = False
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

    algorithm: str = ALGORITHM_NAME
    constraint_regime: str | None = "soft"
    num_primal_steps: int = 10
    """Number of PPO updates."""


@dataclass(frozen=True)
class PrimalDualTrainingConfig(_MAPPOConfig):
    """MAPPO policy optimisation with projected dual-ascent constraints."""

    algorithm: str = PRIMAL_DUAL_ALGORITHM_NAME
    constraint_regime: str | None = "hard"
    num_dual_iterations: int = 40
    """Number of projected dual-ascent steps."""

    primal_steps_per_dual: int = 30
    """PPO updates between projected dual-ascent steps."""

    constraint_lrs: dict[str, float] = field(default_factory=dict)
    """Named dual learning rates."""


@dataclass(frozen=True, slots=True)
class MAPPOPolicyConfig:
    """Minimal architecture needed to decode an inference artifact."""

    hidden_dim: int
    activation: str
    init_log_std: float
    parameter_group_labels: tuple[str | None, ...]
    critic_input_mode: str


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
    hidden_dim, activation, init_log_std = _policy_hyperparameters(config)
    return MAPPOPolicyConfig(
        hidden_dim=hidden_dim,
        activation=activation,
        init_log_std=init_log_std,
        parameter_group_labels=parameter_group_labels,
        critic_input_mode=_validate_critic_input_mode(config.critic_input_mode),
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
    config = MAPPOPolicyConfig(**decoded_fields)
    hidden_dim, activation, init_log_std = _policy_hyperparameters(config)
    for label in config.parameter_group_labels:
        if label is not None and (not isinstance(label, str) or not label):
            raise ValueError(
                "MAPPO policy parameter-group labels must be non-empty strings "
                "or null."
            )
    return MAPPOPolicyConfig(
        hidden_dim,
        activation,
        init_log_std,
        config.parameter_group_labels,
        _validate_critic_input_mode(config.critic_input_mode),
    )


@struct.dataclass
class MAPPOTransition:
    """Time-major rollout whose policy tensors remain grouped by exact shape."""

    discount: dict[str, jax.Array]
    valid: dict[str, jax.Array]
    action: dict[str, jax.Array]
    value: dict[str, jax.Array]
    reward: dict[str, jax.Array]
    log_prob: dict[str, jax.Array]
    obs: dict[str, jax.Array]
    critic_obs: dict[str, jax.Array]
    info: dict[str, jax.Array]


class MAPPOPolicy(nn.Module):
    """Continuous actor-critic network for one execution signature."""

    action_dim: int
    hidden_dim: int = 16
    activation: str = "tanh"
    init_log_std: float = 0.0

    @nn.compact
    def __call__(self, actor_obs, critic_obs):
        activation_fn = _activation_function(self.activation)

        actor = nn.Dense(
            self.hidden_dim,
            kernel_init=orthogonal(jnp.sqrt(2.0)),
            bias_init=constant(0.0),
        )(actor_obs)
        actor = activation_fn(actor)
        actor = nn.Dense(
            self.hidden_dim,
            kernel_init=orthogonal(jnp.sqrt(2.0)),
            bias_init=constant(0.0),
        )(actor)
        actor = activation_fn(actor)
        action_mean = nn.Dense(
            self.action_dim,
            kernel_init=orthogonal(0.01),
            bias_init=constant(0.0),
        )(actor)
        log_std = self.param(
            "log_std",
            nn.initializers.constant(self.init_log_std, dtype=jnp.float32),
            (self.action_dim,),
        )

        critic = nn.Dense(
            self.hidden_dim,
            kernel_init=orthogonal(jnp.sqrt(2.0)),
            bias_init=constant(0.0),
        )(critic_obs)
        critic = activation_fn(critic)
        critic = nn.Dense(
            self.hidden_dim,
            kernel_init=orthogonal(jnp.sqrt(2.0)),
            bias_init=constant(0.0),
        )(critic)
        critic = activation_fn(critic)
        value = nn.Dense(
            1,
            kernel_init=orthogonal(1.0),
            bias_init=constant(0.0),
        )(critic)
        return action_mean, jnp.squeeze(value, axis=-1), log_std


class MAPPODiscretePolicy(nn.Module):
    """Factored-categorical actor-critic: each action dimension is sampled independently."""

    action_dim: int
    action_nbins: int
    hidden_dim: int = 16
    activation: str = "tanh"

    @nn.compact
    def __call__(self, actor_obs, critic_obs):
        activation_fn = _activation_function(self.activation)

        actor = nn.Dense(
            self.hidden_dim,
            kernel_init=orthogonal(jnp.sqrt(2.0)),
            bias_init=constant(0.0),
        )(actor_obs)
        actor = activation_fn(actor)
        actor = nn.Dense(
            self.hidden_dim,
            kernel_init=orthogonal(jnp.sqrt(2.0)),
            bias_init=constant(0.0),
        )(actor)
        actor = activation_fn(actor)
        logits_flat = nn.Dense(
            self.action_dim * self.action_nbins,
            kernel_init=orthogonal(0.01),
            bias_init=constant(0.0),
        )(actor)
        # Works for both single obs (obs_dim,) and batched (batch, obs_dim).
        logits = logits_flat.reshape(
            logits_flat.shape[:-1] + (self.action_dim, self.action_nbins)
        )

        critic = nn.Dense(
            self.hidden_dim,
            kernel_init=orthogonal(jnp.sqrt(2.0)),
            bias_init=constant(0.0),
        )(critic_obs)
        critic = activation_fn(critic)
        critic = nn.Dense(
            self.hidden_dim,
            kernel_init=orthogonal(jnp.sqrt(2.0)),
            bias_init=constant(0.0),
        )(critic)
        critic = activation_fn(critic)
        value = nn.Dense(
            1,
            kernel_init=orthogonal(1.0),
            bias_init=constant(0.0),
        )(critic)
        return logits, jnp.squeeze(value, axis=-1)


def _flatten_time_env(x: jax.Array) -> jax.Array:
    x = jnp.swapaxes(x, 0, 1)
    return x.reshape((x.shape[0], x.shape[1] * x.shape[2]) + x.shape[3:])


def _build_network(
    config: _MAPPOConfig | MAPPOPolicyConfig,
    group: MAPPOExecutionGroup,
    action_type: str,
) -> MAPPOPolicy | MAPPODiscretePolicy:
    """Build one network for an exact execution signature."""
    hidden_dim, activation, init_log_std = _policy_hyperparameters(config)
    if action_type == "discrete":
        if len(set(group.action_cardinalities)) != 1:
            raise ValueError(
                "MAPPO requires one category count within each agent's "
                f"factored discrete action; group has {group.action_cardinalities}."
            )
        return MAPPODiscretePolicy(
            action_dim=group.action_dim,
            action_nbins=group.action_cardinalities[0],
            hidden_dim=hidden_dim,
            activation=activation,
        )
    return MAPPOPolicy(
        action_dim=group.action_dim,
        hidden_dim=hidden_dim,
        activation=activation,
        init_log_std=init_log_std,
    )


def _critic_input_dim(
    metadata: EnvMetadata,
    group: MAPPOExecutionGroup,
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
    agent_names: tuple[str, ...],
    groups: tuple[MAPPOExecutionGroup, ...],
    mode: str,
) -> dict[str, jax.Array]:
    """Build ``c_i`` explicitly at the centralized critic boundary.

    Local observations may be unbatched ``(O_i,)`` or batched
    ``(*batch, O_i)``. The returned leaves are agent-major and exact-size.
    """
    mode = _validate_critic_input_mode(mode)
    local_by_group = _stack_execution_groups(observations, groups)
    central = (
        jnp.concatenate(tuple(observations[name] for name in agent_names), axis=-1)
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
                local_by_group[group.key],
            ),
            axis=-1,
        )
        for group in groups
    }


def _initial_parameters(
    network: MAPPOPolicy | MAPPODiscretePolicy,
    group: MAPPOExecutionGroup,
    critic_input_dim: int,
    key: jax.Array,
) -> Any:
    """Initialise one parameter set per resolved ownership group."""
    dummy_observation = jnp.zeros(
        (group.observation_dim,), dtype=jnp.float32
    )
    dummy_critic_observation = jnp.zeros(
        (critic_input_dim,), dtype=jnp.float32
    )
    parameter_keys = jax.random.split(key, group.num_parameters)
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
    parameter_indices: tuple[int, ...],
) -> tuple[jax.Array, ...]:
    """Apply shared or independent parameters to one exact-shape agent batch."""
    if len(parameter_indices) > 1 and len(set(parameter_indices)) == 1:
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

    indices = jnp.asarray(parameter_indices, dtype=jnp.int32)
    parameters_by_agent = jax.tree.map(
        lambda value: value[indices],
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
        self.metadata = build_env_metadata(env)
        if config.algorithm == ALGORITHM_NAME:
            capabilities = MAPPO_CAPABILITIES
            expected_regime = "soft"
        elif config.algorithm == PRIMAL_DUAL_ALGORITHM_NAME:
            capabilities = PRDL_MAPPO_CAPABILITIES
            expected_regime = "hard"
        else:
            raise ValueError(
                "MAPPOLearner expects algorithm='mappo' or 'prdl-mappo', "
                f"got {config.algorithm!r}."
            )
        if config.constraint_regime != expected_regime:
            raise ValueError(
                f"algorithm={config.algorithm!r} requires "
                f"constraint_regime={expected_regime!r}."
            )
        validate_capabilities(config.algorithm, capabilities, self.metadata)
        if config.action_type != self.metadata.action_type:
            raise ValueError(
                "config.action_type must match the built environment: "
                f"{config.action_type!r} != {self.metadata.action_type!r}."
            )
        if type(config.episodes_per_batch) is not int or config.episodes_per_batch <= 0:
            raise ValueError("episodes_per_batch must be a positive integer.")
        if (
            type(config.num_envstep_per_update) is not int
            or not 0 < config.num_envstep_per_update <= env.episode_length
        ):
            raise ValueError(
                "num_envstep_per_update must be a positive integer no larger "
                "than the environment episode length."
            )
        if type(config.ppo_epochs) is not int or config.ppo_epochs <= 0:
            raise ValueError("ppo_epochs must be a positive integer.")
        rollout_size = config.num_envstep_per_update * config.episodes_per_batch
        if (
            type(config.num_minibatches) is not int
            or config.num_minibatches <= 0
            or rollout_size % config.num_minibatches != 0
        ):
            raise ValueError(
                "num_minibatches must be a positive divisor of "
                "num_envstep_per_update * episodes_per_batch."
            )

        self.num_agents = len(self.metadata.agent_names)
        self.agent_names = self.metadata.agent_names
        self.parameter_group_labels = _parameter_group_labels(
            self.agent_names,
            config.agent_parameter_groups,
        )
        self.execution_groups = _build_execution_groups(
            self.metadata,
            self.parameter_group_labels,
        )
        self.critic_input_mode = _validate_critic_input_mode(
            config.critic_input_mode
        )
        self.critic_input_dims = tuple(
            _critic_input_dim(self.metadata, group, self.critic_input_mode)
            for group in self.execution_groups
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
        if config.anneal_lr:
            schedule = optax.linear_schedule(
                init_value=learning_rate,
                end_value=0.0,
                transition_steps=max(
                    1,
                    self.constraint_schedule.num_updates
                    * int(config.ppo_epochs)
                    * int(config.num_minibatches),
                ),
            )
            optimizer = optax.adam(schedule, eps=1e-5)
        else:
            optimizer = optax.adam(learning_rate, eps=1e-5)

        self.tx = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm),
            optimizer,
        )
        return_metric = (
            "episode_return_mean"
            if config.num_envstep_per_update == env.episode_length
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
                if self.constraint_schedule.regime == "hard"
                else ()
            ),
        )
        self._compiled_learn_chunk = jax.jit(self._learn_chunk)

    def init(self, key: jax.Array) -> MAPPOLearnerState:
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
        return MAPPOLearnerState(
            params=params,
            opt_state=self.tx.init(params),
            constraint_multipliers=jnp.zeros(
                (len(self.all_constraint_names),), dtype=jnp.float32
            ),
            rng=next_key,
            update_count=jnp.asarray(0, dtype=jnp.int32),
        )

    def _sample_actions(self, policy_out, rng: jax.Array):
        if self.is_discrete:
            logits, _ = policy_out  # (num_agents, num_envs, action_dim, action_nbins)
            na, ne, ad, nb = logits.shape
            flat_keys = jax.random.split(rng, na * ne * ad).reshape(na, ne, ad, 2)
            flat_logits = logits.reshape(na * ne * ad, nb)
            flat_keys_2d = flat_keys.reshape(na * ne * ad, 2)
            flat_actions = jax.vmap(
                lambda l, k: jax.random.categorical(k, l)
            )(flat_logits, flat_keys_2d).astype(jnp.int32)
            flat_lp = jax.nn.log_softmax(flat_logits, axis=-1)
            flat_log_probs = flat_lp[jnp.arange(na * ne * ad), flat_actions]
            actions = flat_actions.reshape(na, ne, ad)
            log_probs = flat_log_probs.reshape(na, ne, ad).sum(axis=-1)
            return actions, log_probs
        else:
            action_means, _, log_stds = policy_out
            agent_rngs = jax.random.split(rng, action_means.shape[0])
            return jax.vmap(sample_gaussian)(action_means, log_stds, agent_rngs)

    def _init_rollout_state(
        self,
        rng: jax.Array,
        episode_batch: dict[str, dict[str, jax.Array]],
    ) -> MAPPORolloutState:
        rng, reset_rng = jax.random.split(rng)
        batch_size = int(self.config.episodes_per_batch)
        reset_keys = jax.random.split(reset_rng, batch_size)
        initial_steps = slice_episode_step(episode_batch, 0)
        env_state, time_step = jax.vmap(self.env.reset)(
            reset_keys,
            initial_steps,
        )
        observations = _stack_execution_groups(
            time_step.observations,
            self.execution_groups,
        )
        critic_observations = build_critic_inputs(
            time_step.observations,
            time_step.global_observation,
            self.agent_names,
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

    def _collect_trajectories(
        self,
        params,
        rollout_state: MAPPORolloutState,
        episode_batch: dict[str, dict[str, jax.Array]],
        constraint_penalties: jax.Array,
    ):

        agent_constraint_penalties = constraint_penalties[
            : self.agent_constraint_count
        ]
        global_constraint_penalties = constraint_penalties[
            self.agent_constraint_count :
        ]

        def step_fn(carry, next_time_index):
            curr_rollout_state = carry
            next_rng, sample_rng, step_rng = jax.random.split(curr_rollout_state.rng, 3)
            active = curr_rollout_state.active  # bool (B,)
            policy_obs = {
                group.key: zero_inactive_rows(
                    curr_rollout_state.observations[group.key],
                    active,
                    env_axis=1,
                )
                for group in self.execution_groups
            }
            policy_critic_obs = {
                group.key: zero_inactive_rows(
                    curr_rollout_state.critic_observations[group.key],
                    active,
                    env_axis=1,
                )
                for group in self.execution_groups
            }
            policy_out = {
                group.key: _apply_policy(
                    network,
                    params[group.key],
                    policy_obs[group.key],
                    policy_critic_obs[group.key],
                    group.parameter_indices,
                )
                for group, network in zip(
                    self.execution_groups,
                    self.networks,
                    strict=True,
                )
            }
            values = {
                group.key: zero_inactive_rows(
                    policy_out[group.key][1],
                    active,
                    env_axis=1,
                )
                for group in self.execution_groups
            }
            sample_keys = _group_rngs(sample_rng, len(self.execution_groups))
            sampled = {
                group.key: self._sample_actions(
                    policy_out[group.key],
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
            log_probs = {
                group.key: zero_inactive_rows(
                    sampled[group.key][1],
                    active,
                    env_axis=1,
                )
                for group in self.execution_groups
            }
            env_actions = _group_values_to_agent_dict(
                actions,
                self.execution_groups,
            )

            step_keys = jax.random.split(step_rng, int(self.config.episodes_per_batch))
            next_episode_steps = slice_episode_step(
                episode_batch,
                next_time_index,
            )
            candidate_state, time_step = jax.vmap(self.env.step)(
                step_keys,
                curr_rollout_state.env_state,
                env_actions,
                next_episode_steps,
            )

            # ``env.step`` remains vectorised for a static scan. Rows that ended
            # earlier retain their terminal state and emit zero-valued filler.
            next_env_state = select_env_rows(
                active,
                candidate_state,
                curr_rollout_state.env_state,
            )
            candidate_obs = _stack_execution_groups(
                time_step.observations,
                self.execution_groups,
            )
            candidate_critic_obs = build_critic_inputs(
                time_step.observations,
                time_step.global_observation,
                self.agent_names,
                self.execution_groups,
                self.critic_input_mode,
            )
            ended = time_step.terminated | time_step.truncated
            continuing = active & ~ended
            next_observations = {
                group.key: jnp.where(
                    continuing[None, :, None],
                    candidate_obs[group.key],
                    curr_rollout_state.observations[group.key],
                )
                for group in self.execution_groups
            }
            next_critic_observations = {
                group.key: jnp.where(
                    continuing[None, :, None],
                    candidate_critic_obs[group.key],
                    curr_rollout_state.critic_observations[group.key],
                )
                for group in self.execution_groups
            }

            base_reward = stack_agent_obs(time_step.rewards, self.agent_names)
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
                                time_step.constraints.normalised_agent_violations[
                                    name
                                ],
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
                                time_step.constraints.normalised_global_violations[
                                    name
                                ],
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
                jnp.asarray(time_step.costs.original_agent, dtype=jnp.float32),
                axis=-1,
            ) + jnp.asarray(
                time_step.costs.original_global_extra, dtype=jnp.float32
            )
            all_vio_parts = []
            if self.agent_constraint_names:
                all_vio_parts.append(jnp.sum(agent_constraints, axis=1))
            if self.global_constraint_names:
                all_vio_parts.append(global_constraints)
            all_vio = (
                jnp.concatenate(all_vio_parts, axis=-1)
                if all_vio_parts
                else jnp.zeros(
                    (int(self.config.episodes_per_batch), 0),
                    dtype=jnp.float32,
                )
            )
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
                log_prob=log_probs,
                obs=policy_obs,
                critic_obs=policy_critic_obs,
                info={
                    "cost": step_cost,
                    "all_vio": all_vio,
                },
            )
            next_rollout_state = curr_rollout_state.replace(
                env_state=next_env_state,
                observations=next_observations,
                critic_observations=next_critic_observations,
                active=continuing,
                rng=next_rng,
            )
            return next_rollout_state, transition

        next_time_indices = episode_next_time_indices(
            num_steps=int(self.config.num_envstep_per_update),
            episode_length=int(self.env.episode_length),
        )
        final_rollout_state, traj_batch = jax.lax.scan(
            step_fn,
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
                    group.parameter_indices,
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
        return final_rollout_state, traj_batch, final_values

    def _compute_advantages(
        self,
        traj_batch: MAPPOTransition,
        final_values: Mapping[str, jax.Array],
    ):
        gamma = jnp.asarray(self.config.gamma, dtype=jnp.float32)
        lam = jnp.asarray(self.config.gae_lambda, dtype=jnp.float32)
        advantages: dict[str, jax.Array] = {}
        targets: dict[str, jax.Array] = {}
        for group in self.execution_groups:
            key = group.key
            group_transition = Transition(
                discount=traj_batch.discount[key],
                valid=traj_batch.valid[key],
                action=traj_batch.action[key],
                value=traj_batch.value[key],
                reward=traj_batch.reward[key],
                log_prob=traj_batch.log_prob[key],
                obs=traj_batch.obs[key],
                info=jnp.zeros_like(traj_batch.reward[key]),
            )
            advantages[key], targets[key] = gae(
                group_transition,
                final_values[key],
                gamma,
                lam,
            )
        return advantages, targets

    def _loss_fn(
        self,
        network: MAPPOPolicy | MAPPODiscretePolicy,
        params,
        traj_batch: Transition,
        advantages,
        targets,
    ):
        policy_out = network.apply(
            params,
            traj_batch.obs,
            traj_batch.info["critic_obs"],
        )
        values = policy_out[1]
        valid = traj_batch.valid

        if self.is_discrete:
            logits = policy_out[0]  # (mb, action_dim, action_nbins)
            log_sm = jax.nn.log_softmax(logits, axis=-1)
            actions_idx = traj_batch.action.astype(jnp.int32)  # (mb, action_dim)
            log_prob_per_dim = jnp.take_along_axis(
                log_sm, actions_idx[..., None], axis=-1
            ).squeeze(-1)
            log_probs = log_prob_per_dim.sum(axis=-1)  # (mb,)
            entropy_per_sample = -(
                jax.nn.softmax(logits, axis=-1) * log_sm
            ).sum(axis=-1).sum(axis=-1)
        else:
            action_means, _, log_stds = policy_out
            log_probs = gaussian_log_prob(traj_batch.action, action_means, log_stds)
            entropy_per_sample = jnp.broadcast_to(
                gaussian_entropy(log_stds), valid.shape
            )

        entropy = masked_mean(entropy_per_sample, valid)

        value_pred_clipped = traj_batch.value + (values - traj_batch.value).clip(
            -self.config.clip_eps,
            self.config.clip_eps,
        )
        value_loss = 0.5 * masked_mean(
            jnp.maximum(
                jnp.square(values - targets),
                jnp.square(value_pred_clipped - targets),
            ),
            valid,
        )

        advantage_mean = masked_mean(advantages, valid)
        advantage_variance = masked_mean(
            jnp.square(advantages - advantage_mean), valid
        )
        advantages = jnp.where(
            valid,
            (advantages - advantage_mean) / jnp.sqrt(advantage_variance + 1e-8),
            0.0,
        )
        log_prob_delta = jnp.where(
            valid, log_probs - traj_batch.log_prob, 0.0
        )
        ratio = jnp.exp(log_prob_delta)
        approx_kl = masked_mean((ratio - 1.0) - log_prob_delta, valid)
        clip_fraction = masked_mean(
            (jnp.abs(ratio - 1.0) > self.config.clip_eps).astype(jnp.float32),
            valid,
        )
        policy_std_mean = (
            jnp.mean(jnp.exp(policy_out[2]))
            if not self.is_discrete
            else jnp.asarray(0.0, dtype=jnp.float32)
        )
        loss_actor_1 = ratio * advantages
        loss_actor_2 = jnp.clip(
            ratio,
            1.0 - self.config.clip_eps,
            1.0 + self.config.clip_eps,
        ) * advantages
        actor_loss = -masked_mean(jnp.minimum(loss_actor_1, loss_actor_2), valid)

        total_loss = (
            actor_loss
            + self.config.vf_coef * value_loss
            - self.config.ent_coef * entropy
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
        traj_batch: MAPPOTransition,
        advantages,
        targets,
    ):
        prepared: dict[str, Transition] = {}
        prepared_advantages: dict[str, jax.Array] = {}
        prepared_targets: dict[str, jax.Array] = {}
        for group in self.execution_groups:
            key = group.key
            prepared[key] = Transition(
                discount=_flatten_time_env(traj_batch.discount[key]),
                valid=_flatten_time_env(traj_batch.valid[key]),
                action=_flatten_time_env(traj_batch.action[key]),
                value=_flatten_time_env(traj_batch.value[key]),
                reward=_flatten_time_env(traj_batch.reward[key]),
                log_prob=_flatten_time_env(traj_batch.log_prob[key]),
                obs=_flatten_time_env(traj_batch.obs[key]),
                info={
                    "critic_obs": _flatten_time_env(
                        traj_batch.critic_obs[key]
                    )
                },
            )
            prepared_advantages[key] = _flatten_time_env(advantages[key])
            prepared_targets[key] = _flatten_time_env(targets[key])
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
            indices = jnp.asarray(group.parameter_indices, dtype=jnp.int32)
            parameters_by_agent = jax.tree.map(
                lambda value: value[indices],
                params[group.key],
            )
            (agent_losses, agent_metrics) = jax.vmap(
                lambda agent_params, trajectory, agent_advantages, agent_targets: (
                    self._loss_fn(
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
                group.parameter_indices.count(parameter_index)
                for parameter_index in range(group.num_parameters)
            )
            gradient_weights = jnp.asarray(
                tuple(
                    1.0 / parameter_counts[parameter_index]
                    for parameter_index in group.parameter_indices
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
                **{
                    name: jnp.mean(values)
                    for name, values in agent_metrics.items()
                },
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
            current_params, current_opt_state = carry
            grad_fn = jax.value_and_grad(self._grouped_loss, has_aux=True)
            (_, metrics), grads = grad_fn(
                current_params,
                trajectory,
                advantages,
                targets,
            )
            updates, next_opt_state = self.tx.update(
                grads, current_opt_state, current_params
            )
            next_params = optax.apply_updates(current_params, updates)
            return (next_params, next_opt_state), {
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
        agent_adv,
        agent_tgt,
    ):
        first_group = self.execution_groups[0].key
        per_agent_batch_size = agent_batch[first_group].valid.shape[1]
        if per_agent_batch_size % self.config.num_minibatches != 0:
            raise ValueError(
                "num_envstep_per_update * num_envs must be divisible by num_minibatches."
            )
        per_agent_mb_size = per_agent_batch_size // self.config.num_minibatches
        # All agents share one environment-validity mask, so a shared
        # permutation makes every minibatch either valid or empty for all A.
        permutation = jax.random.permutation(rng, per_agent_batch_size)
        shuffled_traj = jax.tree.map(
            lambda values: jnp.take(values, permutation, axis=1), agent_batch
        )
        shuffled_adv = jax.tree.map(
            lambda values: jnp.take(values, permutation, axis=1),
            agent_adv,
        )
        shuffled_tgt = jax.tree.map(
            lambda values: jnp.take(values, permutation, axis=1),
            agent_tgt,
        )

        def _make_minibatches(x):
            return x.reshape(
                (x.shape[0], self.config.num_minibatches, per_agent_mb_size)
                + x.shape[2:]
            )

        mb_traj = jax.tree.map(_make_minibatches, shuffled_traj)
        mb_adv = jax.tree.map(
            _make_minibatches,
            shuffled_adv,
        )
        mb_tgt = jax.tree.map(
            _make_minibatches,
            shuffled_tgt,
        )

        mb_traj = jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), mb_traj)
        mb_adv = jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), mb_adv)
        mb_tgt = jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), mb_tgt)

        def scan_minibatch(carry, mb_data):
            params_inner, opt_state_inner = carry
            traj_mb, adv_mb, tgt_mb = mb_data
            return self._update_minibatch(
                params_inner,
                opt_state_inner,
                traj_mb,
                adv_mb,
                tgt_mb,
            )

        (params_out, opt_state_out), mb_metrics = jax.lax.scan(
            scan_minibatch,
            (params, opt_state),
            (mb_traj, mb_adv, mb_tgt),
        )
        valid_minibatches = mb_metrics["valid_minibatch"]
        metrics = {
            name: masked_mean(values, valid_minibatches)
            for name, values in mb_metrics.items()
            if name != "valid_minibatch"
        }
        return params_out, opt_state_out, metrics

    def _update_epochs(self, params, opt_state, rng: jax.Array, agent_batch, agent_adv, agent_tgt):
        epoch_rngs = jax.random.split(rng, self.config.ppo_epochs)

        def _scan_epoch(carry, epoch_rng):
            params_inner, opt_state_inner = carry
            params_inner, opt_state_inner, metrics = self._update_epoch(
                params_inner,
                opt_state_inner,
                epoch_rng,
                agent_batch,
                agent_adv,
                agent_tgt,
            )
            return (params_inner, opt_state_inner), metrics

        (params_out, opt_state_out), epoch_metrics = jax.lax.scan(
            _scan_epoch,
            (params, opt_state),
            epoch_rngs,
        )
        return params_out, opt_state_out, jax.tree.map(jnp.mean, epoch_metrics)

    def learn_chunk(
        self,
        learner_state: MAPPOLearnerState,
        episode_batch: EpisodeBatch,
    ) -> tuple[MAPPOLearnerState, TrainMetrics]:
        """Run one rollout and PPO update through the sole compilation boundary."""
        return self._compiled_learn_chunk(learner_state, episode_batch)

    def _learn_chunk(
        self,
        learner_state: MAPPOLearnerState,
        episode_batch: EpisodeBatch,
    ) -> tuple[MAPPOLearnerState, TrainMetrics]:
        after_rollout_rng, rollout_rng = jax.random.split(learner_state.rng)
        next_rng, update_rng = jax.random.split(after_rollout_rng)
        rollout_state = self._init_rollout_state(
            rollout_rng,
            episode_batch,
        )
        _, trajectory, final_values = self._collect_trajectories(
            learner_state.params,
            rollout_state,
            episode_batch,
            reward_penalties(
                self.constraint_schedule,
                learner_state.constraint_multipliers,
            ),
        )

        mean_cost = jnp.mean(jnp.sum(trajectory.info["cost"], axis=0))
        reward_stack = jnp.concatenate(
            tuple(
                trajectory.reward[group.key]
                for group in self.execution_groups
            ),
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
        agent_batch, agent_advantages, agent_targets = (
            self._prepare_agent_batches(trajectory, advantages, targets)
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
        if self.constraint_schedule.regime == "hard":
            metric_parts.append(learner_state.constraint_multipliers)
        return next_state, TrainMetrics(values=jnp.concatenate(metric_parts))

    def make_policy(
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
        metadata: EnvMetadata,
    ) -> PolicyArtifact:
        if metadata != self.metadata:
            raise ValueError("Policy export metadata must match the learner environment.")
        return PolicyArtifact(
            algorithm=self.config.algorithm,
            payload=serialization.to_bytes(learner_state.params),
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
    execution_groups: tuple[MAPPOExecutionGroup, ...] = struct.field(
        pytree_node=False
    )
    metadata: EnvMetadata = struct.field(pytree_node=False)
    critic_input_mode: str = struct.field(pytree_node=False)
    info_names: ClassVar[tuple[str, ...]] = ("value", "log_prob")

    def initial_state(self, batch_shape: tuple[int, ...]) -> tuple[()]:
        del batch_shape
        return ()

    def prepare_episode(
        self,
        policy_state: tuple[()],
        context: ControllerContext,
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
    ) -> tuple[dict[str, jax.Array], tuple[()], PolicyInfo]:
        observations = _stack_execution_groups(
            time_step.observations,
            self.execution_groups,
        )
        critic_observations = build_critic_inputs(
            time_step.observations,
            time_step.global_observation,
            self.metadata.agent_names,
            self.execution_groups,
            self.critic_input_mode,
        )
        policy_output = {
            group.key: _apply_policy(
                network,
                self.parameters[group.key],
                observations[group.key],
                critic_observations[group.key],
                group.parameter_indices,
            )
            for group, network in zip(
                self.execution_groups,
                self.networks,
                strict=True,
            )
        }
        if self.metadata.action_type == "continuous":
            group_keys = _group_rngs(key, len(self.execution_groups))
            actions = {}
            values = {}
            log_probs = {}
            for group, group_key in zip(
                self.execution_groups,
                group_keys,
                strict=True,
            ):
                action_means, group_values, log_stds = policy_output[group.key]
                values[group.key] = group_values
                if deterministic:
                    group_actions = jnp.clip(action_means, -1.0, 1.0)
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
                log_probs[group.key] = group_log_probs
        else:
            group_keys = _group_rngs(key, len(self.execution_groups))
            actions = {}
            values = {}
            log_probs = {}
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
                log_probs[group.key] = jnp.sum(selected_log_probs, axis=-1)

        value_stack = _stack_group_scalars_in_agent_order(
            values,
            self.execution_groups,
            len(self.metadata.agent_names),
        )
        log_prob_stack = _stack_group_scalars_in_agent_order(
            log_probs,
            self.execution_groups,
            len(self.metadata.agent_names),
        )
        info = PolicyInfo(
            values=jnp.stack((value_stack, log_prob_stack), axis=-1).astype(
                jnp.float32
            )
        )
        return (
            _group_values_to_agent_dict(actions, self.execution_groups),
            policy_state,
            info,
        )


def _sample_discrete_policy(logits: jax.Array, key: jax.Array) -> jax.Array:
    """Sample factored logits ``(..., D, N)`` as int32 ``(..., D)``."""
    return jax.random.categorical(key, logits, axis=-1).astype(jnp.int32)


def _build_learner(config: _MAPPOConfig, env: Any) -> Learner:
    implementation = MAPPOLearner(config, env)
    return Learner(
        num_updates=implementation.constraint_schedule.num_updates,
        episode_steps_per_update=config.num_envstep_per_update,
        metric_names=implementation.metric_names,
        init=implementation.init,
        learn_chunk=implementation.learn_chunk,
        make_policy=implementation.make_policy,
        export_policy=implementation.export_policy,
        serialize_state=serialization.to_bytes,
        restore_state=serialization.from_bytes,
    )


def _load_policy_for_algorithm(
    artifact: PolicyArtifact,
    metadata: EnvMetadata,
    expected_algorithm: str,
) -> MAPPOInferencePolicy:
    capabilities = (
        MAPPO_CAPABILITIES
        if expected_algorithm == ALGORITHM_NAME
        else PRDL_MAPPO_CAPABILITIES
    )
    validate_capabilities(expected_algorithm, capabilities, metadata)
    if artifact.algorithm != expected_algorithm:
        raise ValueError(
            f"{expected_algorithm} cannot load algorithm={artifact.algorithm!r}."
        )
    if not isinstance(artifact.policy_config, MAPPOPolicyConfig):
        raise TypeError("MAPPO artifact policy_config must be MAPPOPolicyConfig.")
    critic_input_mode = _validate_critic_input_mode(
        artifact.policy_config.critic_input_mode
    )
    execution_groups = _build_execution_groups(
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
    parameters = serialization.from_bytes(template, artifact.payload)
    return MAPPOInferencePolicy(
        parameters=parameters,
        networks=networks,
        execution_groups=execution_groups,
        metadata=metadata,
        critic_input_mode=critic_input_mode,
    )


def _load_policy(
    artifact: PolicyArtifact,
    metadata: EnvMetadata,
) -> MAPPOInferencePolicy:
    return _load_policy_for_algorithm(artifact, metadata, ALGORITHM_NAME)


def _load_primal_dual_policy(
    artifact: PolicyArtifact,
    metadata: EnvMetadata,
) -> MAPPOInferencePolicy:
    return _load_policy_for_algorithm(
        artifact,
        metadata,
        PRIMAL_DUAL_ALGORITHM_NAME,
    )


MAPPO_ENTRY = AlgorithmEntry(
    name=ALGORITHM_NAME,
    config_type=TrainingConfig,
    capabilities=MAPPO_CAPABILITIES,
    build=_build_learner,
    load_policy=_load_policy,
    decode_policy_config=_decode_policy_config,
    tracking_metrics=MAPPO_TRACKING_METRICS,
)

PRDL_MAPPO_ENTRY = AlgorithmEntry(
    name=PRIMAL_DUAL_ALGORITHM_NAME,
    config_type=PrimalDualTrainingConfig,
    capabilities=PRDL_MAPPO_CAPABILITIES,
    build=_build_learner,
    load_policy=_load_primal_dual_policy,
    decode_policy_config=_decode_policy_config,
    tracking_metrics=MAPPO_TRACKING_METRICS,
)
