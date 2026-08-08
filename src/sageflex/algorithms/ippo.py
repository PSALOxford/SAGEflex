"""IPPO with exact-shape agent batching and explicit parameter sharing."""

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
    align_constraint_weights,
    build_env_metadata,
    validate_capabilities,
)
from sageflex.algorithms.config import BaseTrainingConfig
from sageflex.types import Transition

from .util import (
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

ALGORITHM_NAME = "ippo"

IPPO_CAPABILITIES = AlgorithmCapabilities(
    action_types=("continuous", "discrete"),
    observation_rank=1,
    action_rank=1,
    homogeneous_observations=False,
    homogeneous_actions=False,
    constraint_regimes=("soft",),
    # Each update fresh-resets its scenario, so a published episode return is
    # only meaningful when the rollout spans the whole episode.
    requires_full_episode_updates=True,
)

IPPO_TRACKING_METRICS = TrackingMetrics(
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
    """Validate values required to rebuild an IPPO inference network."""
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
class IPPORolloutState:
    """Batched environment state carried through one fixed-length rollout."""

    env_state: object
    observations: dict[str, jax.Array]  # each float32 (A_group, B, O_group)
    active: jax.Array  # bool (B,): rows that may emit one more transition
    rng: jax.Array  # uint32 (2,)


@struct.dataclass
class IPPOLearnerState:
    """Complete optimizer state for one compiled learner chunk."""

    params: Any  # execution-group PyTree; leaves start with parameter-set count
    opt_state: Any
    rng: jax.Array  # uint32 (2,)
    update_count: jax.Array  # int32 scalar


@dataclass(frozen=True)
class TrainingConfig(BaseTrainingConfig):
    """Hyperparameters for the grouped-agent IPPO trainer.

    Inherits all fields from :class:`~sageflex.algorithms.config.BaseTrainingConfig`.
    """

    algorithm: str = ALGORITHM_NAME
    """Trainer identifier. Always ``"ippo"``."""

    constraint_regime: str | None = "soft"
    """IPPO uses fixed reward penalties for soft constraints."""

    network_name: str = "hems"
    """Environment network to load (e.g. ``"hems"``)."""

    num_envstep_per_update: int = 96
    """Steps collected per environment before each policy update."""

    num_primal_steps: int = 10
    """Total number of policy update iterations."""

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


@dataclass(frozen=True, slots=True)
class IPPOPolicyConfig:
    """Minimal architecture needed to decode an inference artifact."""

    hidden_dim: int
    activation: str
    init_log_std: float
    parameter_group_labels: tuple[str | None, ...]


def _policy_config(
    config: TrainingConfig,
    parameter_group_labels: tuple[str | None, ...],
) -> IPPOPolicyConfig:
    hidden_dim, activation, init_log_std = _policy_hyperparameters(config)
    return IPPOPolicyConfig(
        hidden_dim=hidden_dim,
        activation=activation,
        init_log_std=init_log_std,
        parameter_group_labels=parameter_group_labels,
    )


def _decode_policy_config(
    type_name: str,
    fields: dict[str, Any],
) -> IPPOPolicyConfig:
    """Decode only this algorithm's exact versioned policy config type."""
    expected = f"{IPPOPolicyConfig.__module__}:{IPPOPolicyConfig.__qualname__}"
    if type_name != expected:
        raise ValueError(
            f"IPPO policy config type must be {expected!r}, found {type_name!r}."
        )
    decoded_fields = dict(fields)
    labels = decoded_fields.get("parameter_group_labels")
    if not isinstance(labels, (list, tuple)):
        raise TypeError(
            "IPPO policy config parameter_group_labels must be a sequence."
        )
    decoded_fields["parameter_group_labels"] = tuple(labels)
    config = IPPOPolicyConfig(**decoded_fields)
    hidden_dim, activation, init_log_std = _policy_hyperparameters(config)
    for label in config.parameter_group_labels:
        if label is not None and (not isinstance(label, str) or not label):
            raise ValueError(
                "IPPO policy parameter-group labels must be non-empty strings "
                "or null."
            )
    return IPPOPolicyConfig(
        hidden_dim,
        activation,
        init_log_std,
        config.parameter_group_labels,
    )


@dataclass(frozen=True, slots=True)
class IPPOExecutionGroup:
    """Static exact-shape batch for one neural execution signature."""

    key: str
    agent_names: tuple[str, ...]
    agent_indices: tuple[int, ...]
    parameter_indices: tuple[int, ...]
    num_parameters: int
    observation_dim: int
    action_dim: int
    action_cardinalities: tuple[int, ...]


@struct.dataclass
class IPPOTransition:
    """Time-major rollout whose policy tensors remain grouped by exact shape."""

    discount: dict[str, jax.Array]
    valid: dict[str, jax.Array]
    action: dict[str, jax.Array]
    value: dict[str, jax.Array]
    reward: dict[str, jax.Array]
    log_prob: dict[str, jax.Array]
    obs: dict[str, jax.Array]
    info: dict[str, jax.Array]


class IPPOPolicy(nn.Module):
    """Continuous actor-critic network for one execution signature."""

    action_dim: int
    hidden_dim: int = 16
    activation: str = "tanh"
    init_log_std: float = 0.0

    @nn.compact
    def __call__(self, x):
        activation_fn = _activation_function(self.activation)

        actor = nn.Dense(
            self.hidden_dim,
            kernel_init=orthogonal(jnp.sqrt(2.0)),
            bias_init=constant(0.0),
        )(x)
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
        )(x)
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


class IPPODiscretePolicy(nn.Module):
    """Factored-categorical actor-critic: each action dimension is sampled independently."""

    action_dim: int
    action_nbins: int
    hidden_dim: int = 16
    activation: str = "tanh"

    @nn.compact
    def __call__(self, x):
        activation_fn = _activation_function(self.activation)

        actor = nn.Dense(
            self.hidden_dim,
            kernel_init=orthogonal(jnp.sqrt(2.0)),
            bias_init=constant(0.0),
        )(x)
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
        )(x)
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


def _parameter_group_labels(
    agent_names: tuple[str, ...],
    configured_groups: Mapping[str, str],
) -> tuple[str | None, ...]:
    """Validate explicit sharing intent and align it to environment order."""
    if not isinstance(configured_groups, Mapping):
        raise TypeError("agent_parameter_groups must be a mapping.")
    invalid_keys = tuple(
        key for key in configured_groups if not isinstance(key, str)
    )
    if invalid_keys:
        raise TypeError(
            "agent_parameter_groups keys must be agent-name strings; "
            f"received {invalid_keys}."
        )
    unknown_agents = sorted(set(configured_groups) - set(agent_names))
    if unknown_agents:
        raise ValueError(
            "agent_parameter_groups contains unknown agents: "
            f"{unknown_agents}."
        )
    labels: list[str | None] = []
    for agent_name in agent_names:
        if agent_name not in configured_groups:
            labels.append(None)
            continue
        label = configured_groups[agent_name]
        if not isinstance(label, str) or not label:
            raise ValueError(
                "agent_parameter_groups values must be non-empty strings; "
                f"received {agent_name!r}: {label!r}."
            )
        labels.append(label)
    return tuple(labels)


def _execution_signature(metadata: EnvMetadata, agent_index: int) -> tuple[Any, ...]:
    observation_spec = metadata.observation_specs[agent_index]
    action_spec = metadata.action_specs[agent_index]
    return (
        observation_spec.shape,
        np.dtype(observation_spec.dtype).name,
        action_spec.shape,
        np.dtype(action_spec.dtype).name,
        metadata.action_cardinalities[agent_index],
    )


def _build_execution_groups(
    metadata: EnvMetadata,
    parameter_group_labels: tuple[str | None, ...],
) -> tuple[IPPOExecutionGroup, ...]:
    """Resolve static tensor batches without consulting physical device types."""
    if len(parameter_group_labels) != len(metadata.agent_names):
        raise ValueError(
            "IPPO parameter-group labels must contain one entry per agent."
        )

    signatures: list[tuple[Any, ...]] = []
    grouped_indices: list[list[int]] = []
    label_signatures: dict[str, tuple[Any, ...]] = {}
    for agent_index, (agent_name, label) in enumerate(
        zip(metadata.agent_names, parameter_group_labels, strict=True)
    ):
        signature = _execution_signature(metadata, agent_index)
        if label is not None:
            previous = label_signatures.setdefault(label, signature)
            if previous != signature:
                raise ValueError(
                    f"Parameter group {label!r} spans incompatible agents; "
                    f"{agent_name!r} has a different observation or action "
                    "execution signature."
                )
        try:
            group_index = signatures.index(signature)
        except ValueError:
            signatures.append(signature)
            grouped_indices.append([])
            group_index = len(signatures) - 1
        grouped_indices[group_index].append(agent_index)

    groups: list[IPPOExecutionGroup] = []
    for group_number, indices in enumerate(grouped_indices):
        parameter_keys: list[tuple[str, str]] = []
        parameter_indices: list[int] = []
        for agent_index in indices:
            agent_name = metadata.agent_names[agent_index]
            label = parameter_group_labels[agent_index]
            parameter_key = (
                ("agent", agent_name)
                if label is None
                else ("shared", label)
            )
            if parameter_key not in parameter_keys:
                parameter_keys.append(parameter_key)
            parameter_indices.append(parameter_keys.index(parameter_key))

        first_index = indices[0]
        observation_dim = metadata.observation_specs[first_index].shape[0]
        action_dim = metadata.action_specs[first_index].shape[0]
        cardinalities = metadata.action_cardinalities[first_index]
        if metadata.action_type == "discrete" and len(set(cardinalities)) > 1:
            raise ValueError(
                "IPPO requires one category count within each agent's "
                f"factored discrete action; {metadata.agent_names[first_index]!r} "
                f"has {cardinalities}."
            )
        groups.append(
            IPPOExecutionGroup(
                key=f"group_{group_number}",
                agent_names=tuple(metadata.agent_names[index] for index in indices),
                agent_indices=tuple(indices),
                parameter_indices=tuple(parameter_indices),
                num_parameters=len(parameter_keys),
                observation_dim=observation_dim,
                action_dim=action_dim,
                action_cardinalities=cardinalities,
            )
        )
    return tuple(groups)


def _build_network(
    config: TrainingConfig | IPPOPolicyConfig,
    group: IPPOExecutionGroup,
    action_type: str,
) -> IPPOPolicy | IPPODiscretePolicy:
    """Build one network for an exact execution signature."""
    hidden_dim, activation, init_log_std = _policy_hyperparameters(config)
    if action_type == "discrete":
        return IPPODiscretePolicy(
            action_dim=group.action_dim,
            action_nbins=group.action_cardinalities[0],
            hidden_dim=hidden_dim,
            activation=activation,
        )
    return IPPOPolicy(
        action_dim=group.action_dim,
        hidden_dim=hidden_dim,
        activation=activation,
        init_log_std=init_log_std,
    )


def _initial_parameters(
    network: IPPOPolicy | IPPODiscretePolicy,
    group: IPPOExecutionGroup,
    key: jax.Array,
) -> Any:
    """Initialise one parameter set per resolved ownership group."""
    dummy_observation = jnp.zeros(
        (group.observation_dim,), dtype=jnp.float32
    )
    parameter_keys = jax.random.split(key, group.num_parameters)
    return jax.vmap(network.init, in_axes=(0, None))(
        parameter_keys,
        dummy_observation,
    )


def _apply_policy(
    network: IPPOPolicy | IPPODiscretePolicy,
    parameters: Any,
    observations: jax.Array,
    parameter_indices: tuple[int, ...],
) -> tuple[jax.Array, ...]:
    """Apply shared or independent parameters to one exact-shape agent batch."""
    if len(parameter_indices) > 1 and len(set(parameter_indices)) == 1:
        shared_parameters = jax.tree.map(lambda value: value[0], parameters)
        outputs = network.apply(shared_parameters, observations)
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
    return jax.vmap(network.apply)(parameters_by_agent, observations)


def _stack_execution_groups(
    values_by_agent: Mapping[str, jax.Array],
    groups: tuple[IPPOExecutionGroup, ...],
) -> dict[str, jax.Array]:
    return {
        group.key: jnp.stack(
            tuple(values_by_agent[name] for name in group.agent_names),
            axis=0,
        )
        for group in groups
    }


def _group_values_to_agent_dict(
    values_by_group: Mapping[str, jax.Array],
    groups: tuple[IPPOExecutionGroup, ...],
) -> dict[str, jax.Array]:
    ordered: list[tuple[str, jax.Array] | None] = [None] * sum(
        len(group.agent_names) for group in groups
    )
    for group in groups:
        for local_index, (agent_index, agent_name) in enumerate(
            zip(group.agent_indices, group.agent_names, strict=True)
        ):
            ordered[agent_index] = (
                agent_name,
                values_by_group[group.key][local_index],
            )
    return {name: value for name, value in ordered}


def _group_rngs(key: jax.Array, num_groups: int) -> tuple[jax.Array, ...]:
    """Preserve the established one-group random stream."""
    if num_groups == 1:
        return (key,)
    return tuple(jax.random.split(key, num_groups))


def _stack_group_scalars_in_agent_order(
    values_by_group: Mapping[str, jax.Array],
    groups: tuple[IPPOExecutionGroup, ...],
    num_agents: int,
) -> jax.Array:
    ordered: list[jax.Array | None] = [None] * num_agents
    for group in groups:
        for local_index, agent_index in enumerate(group.agent_indices):
            ordered[agent_index] = values_by_group[group.key][local_index]
    return jnp.stack(tuple(ordered), axis=0)


class IPPOLearner:
    """One explicit IPPO state transition over a caller-owned episode batch."""

    def __init__(self, config: TrainingConfig, env: Any):
        self.config = config
        self.env = env
        self.metadata = build_env_metadata(env)
        validate_capabilities(ALGORITHM_NAME, IPPO_CAPABILITIES, self.metadata)

        if config.algorithm != ALGORITHM_NAME:
            raise ValueError(
                f"IPPOLearner expects algorithm={ALGORITHM_NAME!r}, "
                f"got {config.algorithm!r}."
            )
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
        constraint_coeffs = align_constraint_weights(
            config.constraint_coeffs,
            self.all_constraint_names,
            field_name="constraint_coeffs",
        )
        agent_constraint_count = len(self.agent_constraint_names)
        self.agent_constraint_coeffs = jnp.asarray(
            constraint_coeffs[:agent_constraint_count], dtype=jnp.float32
        )
        self.global_constraint_coeffs = jnp.asarray(
            constraint_coeffs[agent_constraint_count:], dtype=jnp.float32
        )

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
                    int(config.num_primal_steps)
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
        )
        self._compiled_learn_chunk = jax.jit(self._learn_chunk)

    def init(self, key: jax.Array) -> IPPOLearnerState:
        """Create parameters, optimizer state, and RNG without reading data."""
        split_keys = jax.random.split(key, len(self.execution_groups) + 1)
        next_key = split_keys[0]
        params = {
            group.key: _initial_parameters(network, group, parameter_key)
            for group, network, parameter_key in zip(
                self.execution_groups,
                self.networks,
                split_keys[1:],
                strict=True,
            )
        }
        return IPPOLearnerState(
            params=params,
            opt_state=self.tx.init(params),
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

    def _loss_fn(
        self,
        network: IPPOPolicy | IPPODiscretePolicy,
        params,
        traj_batch: Transition,
        advantages,
        targets,
    ):
        policy_out = network.apply(params, traj_batch.obs)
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

    def _init_rollout_state(
        self,
        rng: jax.Array,
        episode_batch: dict[str, dict[str, jax.Array]],
    ) -> IPPORolloutState:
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
        return IPPORolloutState(
            env_state=env_state,
            observations=observations,
            active=jnp.ones((batch_size,), dtype=jnp.bool_),
            rng=rng,
        )

    def _collect_trajectories(
        self,
        params,
        rollout_state: IPPORolloutState,
        episode_batch: dict[str, dict[str, jax.Array]],
    ):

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
            policy_out = {
                group.key: _apply_policy(
                    network,
                    params[group.key],
                    policy_obs[group.key],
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
                    self.agent_constraint_coeffs,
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
                global_penalty = global_constraints @ self.global_constraint_coeffs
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
            transition = IPPOTransition(
                discount=grouped_discounts,
                valid=grouped_valid,
                action=actions,
                value=values,
                reward=grouped_rewards,
                log_prob=log_probs,
                obs=policy_obs,
                info={
                    "cost": step_cost,
                    "all_vio": all_vio,
                },
            )
            next_rollout_state = curr_rollout_state.replace(
                env_state=next_env_state,
                observations=next_observations,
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
        final_values = {
            group.key: zero_inactive_rows(
                _apply_policy(
                    network,
                    params[group.key],
                    final_policy_obs[group.key],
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
        traj_batch: IPPOTransition,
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

    def _prepare_agent_batches(
        self,
        traj_batch: IPPOTransition,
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
                info=jnp.zeros_like(_flatten_time_env(advantages[key])),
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
        learner_state: IPPOLearnerState,
        episode_batch: EpisodeBatch,
    ) -> tuple[IPPOLearnerState, TrainMetrics]:
        """Run one rollout and PPO update through the sole compilation boundary."""
        return self._compiled_learn_chunk(learner_state, episode_batch)

    def _learn_chunk(
        self,
        learner_state: IPPOLearnerState,
        episode_batch: EpisodeBatch,
    ) -> tuple[IPPOLearnerState, TrainMetrics]:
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
        next_state = learner_state.replace(
            params=params,
            opt_state=opt_state,
            rng=next_rng,
            update_count=learner_state.update_count
            + jnp.asarray(1, dtype=jnp.int32),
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
        return next_state, TrainMetrics(
            values=jnp.concatenate((base_metrics, mean_violations))
        )

    def make_policy(
        self,
        learner_state: IPPOLearnerState,
    ) -> "IPPOInferencePolicy":
        return IPPOInferencePolicy(
            parameters=learner_state.params,
            networks=self.networks,
            execution_groups=self.execution_groups,
            metadata=self.metadata,
        )

    def export_policy(
        self,
        learner_state: IPPOLearnerState,
        metadata: EnvMetadata,
    ) -> PolicyArtifact:
        if metadata != self.metadata:
            raise ValueError("Policy export metadata must match the learner environment.")
        return PolicyArtifact(
            algorithm=ALGORITHM_NAME,
            payload=serialization.to_bytes(learner_state.params),
            policy_config=_policy_config(
                self.config,
                self.parameter_group_labels,
            ),
        )


@struct.dataclass
class IPPOInferencePolicy:
    """Feed-forward IPPO controller containing inference parameters only."""

    parameters: Any
    networks: tuple[IPPOPolicy | IPPODiscretePolicy, ...] = struct.field(
        pytree_node=False
    )
    execution_groups: tuple[IPPOExecutionGroup, ...] = struct.field(
        pytree_node=False
    )
    metadata: EnvMetadata = struct.field(pytree_node=False)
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
        policy_output = {
            group.key: _apply_policy(
                network,
                self.parameters[group.key],
                observations[group.key],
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


def _build_learner(config: TrainingConfig, env: Any) -> Learner:
    implementation = IPPOLearner(config, env)
    return Learner(
        num_updates=config.num_primal_steps,
        episode_steps_per_update=config.num_envstep_per_update,
        metric_names=implementation.metric_names,
        init=implementation.init,
        learn_chunk=implementation.learn_chunk,
        make_policy=implementation.make_policy,
        export_policy=implementation.export_policy,
        serialize_state=serialization.to_bytes,
        restore_state=serialization.from_bytes,
    )


def _load_policy(
    artifact: PolicyArtifact,
    metadata: EnvMetadata,
) -> IPPOInferencePolicy:
    validate_capabilities(ALGORITHM_NAME, IPPO_CAPABILITIES, metadata)
    if artifact.algorithm != ALGORITHM_NAME:
        raise ValueError(
            f"IPPO cannot load algorithm={artifact.algorithm!r}."
        )
    if not isinstance(artifact.policy_config, IPPOPolicyConfig):
        raise TypeError("IPPO artifact policy_config must be IPPOPolicyConfig.")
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
        group.key: _initial_parameters(network, group, parameter_key)
        for group, network, parameter_key in zip(
            execution_groups,
            networks,
            parameter_keys,
            strict=True,
        )
    }
    parameters = serialization.from_bytes(template, artifact.payload)
    return IPPOInferencePolicy(
        parameters=parameters,
        networks=networks,
        execution_groups=execution_groups,
        metadata=metadata,
    )


IPPO_ENTRY = AlgorithmEntry(
    name=ALGORITHM_NAME,
    config_type=TrainingConfig,
    capabilities=IPPO_CAPABILITIES,
    build=_build_learner,
    load_policy=_load_policy,
    decode_policy_config=_decode_policy_config,
    tracking_metrics=IPPO_TRACKING_METRICS,
)
