"""Independent PPO learner and inference policy."""

from dataclasses import dataclass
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
    actions_to_env_dict,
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
    homogeneous_observations=True,
    homogeneous_actions=True,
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
    obs_stack: jax.Array  # float32 (A, B, O)
    active: jax.Array  # bool (B,): rows that may emit one more transition
    rng: jax.Array  # uint32 (2,)


@struct.dataclass
class IPPOLearnerState:
    """Complete optimizer state for one compiled learner chunk."""

    params: Any  # agent-major PyTree; every array leaf starts with A
    opt_state: Any  # Optax PyTree; moments are agent-major, counters are scalar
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


@dataclass(frozen=True, slots=True)
class IPPOPolicyConfig:
    """Minimal architecture needed to decode an inference artifact."""

    hidden_dim: int
    activation: str
    init_log_std: float


def _policy_config(config: TrainingConfig) -> IPPOPolicyConfig:
    hidden_dim, activation, init_log_std = _policy_hyperparameters(config)
    return IPPOPolicyConfig(
        hidden_dim=hidden_dim,
        activation=activation,
        init_log_std=init_log_std,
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
    config = IPPOPolicyConfig(**fields)
    hidden_dim, activation, init_log_std = _policy_hyperparameters(config)
    return IPPOPolicyConfig(hidden_dim, activation, init_log_std)


class IPPOPolicy(nn.Module):
    """Continuous actor-critic network with one policy/value pair per agent."""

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


def _build_network(
    config: TrainingConfig | IPPOPolicyConfig,
    metadata: EnvMetadata,
) -> IPPOPolicy | IPPODiscretePolicy:
    """Build a policy solely from config values and public environment specs."""
    hidden_dim, activation, init_log_std = _policy_hyperparameters(config)
    action_dim = metadata.action_specs[0].shape[0]
    if metadata.action_type == "discrete":
        category_counts = {
            count
            for agent_counts in metadata.action_cardinalities
            for count in agent_counts
        }
        if len(category_counts) != 1:
            raise ValueError(
                "IPPO requires one category count across all discrete action "
                f"components, got {metadata.action_cardinalities}."
            )
        return IPPODiscretePolicy(
            action_dim=action_dim,
            action_nbins=category_counts.pop(),
            hidden_dim=hidden_dim,
            activation=activation,
        )
    return IPPOPolicy(
        action_dim=action_dim,
        hidden_dim=hidden_dim,
        activation=activation,
        init_log_std=init_log_std,
    )


def _initial_parameters(
    network: IPPOPolicy | IPPODiscretePolicy,
    metadata: EnvMetadata,
    key: jax.Array,
) -> Any:
    """Initialise agent-major parameters without reset data or provider I/O."""
    observation_dim = metadata.observation_specs[0].shape[0]
    dummy_observation = jnp.zeros((observation_dim,), dtype=jnp.float32)
    agent_keys = jax.random.split(key, len(metadata.agent_names))
    return jax.vmap(network.init, in_axes=(0, None))(
        agent_keys,
        dummy_observation,
    )


def _apply_policy(
    network: IPPOPolicy | IPPODiscretePolicy,
    parameters: Any,
    observations: jax.Array,
) -> tuple[jax.Array, ...]:
    """Apply agent-major parameters to float32 observations ``(A, ..., O)``."""
    return jax.vmap(network.apply)(parameters, observations)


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
        self.network = _build_network(config, self.metadata)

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
        next_key, parameter_key = jax.random.split(key)
        params = _initial_parameters(self.network, self.metadata, parameter_key)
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
            agent_rngs = jax.random.split(rng, self.num_agents)
            action_means, _, log_stds = policy_out
            return jax.vmap(sample_gaussian)(action_means, log_stds, agent_rngs)

    def _loss_fn(self, params, traj_batch: Transition, advantages, targets):
        policy_out = self.network.apply(params, traj_batch.obs)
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
        obs_stack = stack_agent_obs(time_step.observations, self.agent_names)
        return IPPORolloutState(
            env_state=env_state,
            obs_stack=obs_stack,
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
            policy_obs = zero_inactive_rows(
                curr_rollout_state.obs_stack,
                active,
                env_axis=1,
            )

            policy_out = _apply_policy(
                self.network,
                params,
                policy_obs,
            )
            values = zero_inactive_rows(policy_out[1], active, env_axis=1)
            actions, log_probs = self._sample_actions(policy_out, sample_rng)
            actions = zero_inactive_rows(actions, active, env_axis=1)
            log_probs = zero_inactive_rows(log_probs, active, env_axis=1)
            env_actions = actions_to_env_dict(self.agent_names, actions)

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
            candidate_obs = stack_agent_obs(
                time_step.observations, self.agent_names
            )
            ended = time_step.terminated | time_step.truncated
            continuing = active & ~ended
            next_obs_stack = jnp.where(
                continuing[None, :, None],
                candidate_obs,
                curr_rollout_state.obs_stack,
            )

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

            transition = Transition(
                discount=discount_stack,
                valid=valid_stack,
                action=actions,
                value=values,
                reward=reward_stack,
                log_prob=log_probs,
                obs=policy_obs,
                info={
                    "cost": step_cost,
                    "all_vio": all_vio,
                },
            )
            next_rollout_state = curr_rollout_state.replace(
                env_state=next_env_state,
                obs_stack=next_obs_stack,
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

        final_policy_obs = zero_inactive_rows(
            final_rollout_state.obs_stack,
            final_rollout_state.active,
            env_axis=1,
        )
        final_values = _apply_policy(
            self.network, params, final_policy_obs
        )[1]
        final_values = zero_inactive_rows(
            final_values,
            final_rollout_state.active,
            env_axis=1,
        )
        return final_rollout_state, traj_batch, final_values

    def _compute_advantages(self, traj_batch: Transition, final_values: jax.Array):
        gamma = jnp.asarray(self.config.gamma, dtype=jnp.float32)
        lam = jnp.asarray(self.config.gae_lambda, dtype=jnp.float32)
        return gae(traj_batch, final_values, gamma, lam)

    def _prepare_agent_batches(self, traj_batch: Transition, advantages, targets):
        return (
            Transition(
                discount=_flatten_time_env(traj_batch.discount),
                valid=_flatten_time_env(traj_batch.valid),
                action=_flatten_time_env(traj_batch.action),
                value=_flatten_time_env(traj_batch.value),
                reward=_flatten_time_env(traj_batch.reward),
                log_prob=_flatten_time_env(traj_batch.log_prob),
                obs=_flatten_time_env(traj_batch.obs),
                info=jnp.zeros_like(_flatten_time_env(advantages)),
            ),
            _flatten_time_env(advantages),
            _flatten_time_env(targets),
        )

    def _update_minibatch(
        self,
        params,
        opt_state,
        trajectory: Transition,
        advantages: jax.Array,
        targets: jax.Array,
    ):
        """Update every agent, or preserve params and Adam state for empty filler."""

        def apply_update(carry):
            current_params, current_opt_state = carry
            grad_fn = jax.vmap(jax.value_and_grad(self._loss_fn, has_aux=True))
            (total_loss, aux_metrics), grads = grad_fn(
                current_params,
                trajectory,
                advantages,
                targets,
            )
            updates, next_opt_state = self.tx.update(
                grads, current_opt_state, current_params
            )
            next_params = optax.apply_updates(current_params, updates)
            metrics = {
                "total_loss": total_loss.mean(),
                "actor_loss": aux_metrics["actor_loss"].mean(),
                "critic_loss": aux_metrics["critic_loss"].mean(),
                "entropy": aux_metrics["entropy"].mean(),
                "ratio": aux_metrics["ratio"].mean(),
                "approx_kl": aux_metrics["approx_kl"].mean(),
                "clip_fraction": aux_metrics["clip_fraction"].mean(),
                "policy_std_mean": aux_metrics["policy_std_mean"].mean(),
                "valid_minibatch": jnp.asarray(1.0, dtype=jnp.float32),
            }
            return (next_params, next_opt_state), metrics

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

        return jax.lax.cond(
            jnp.any(trajectory.valid),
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
        per_agent_batch_size = agent_batch.valid.shape[1]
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
        shuffled_adv = jnp.take(agent_adv, permutation, axis=1)
        shuffled_tgt = jnp.take(agent_tgt, permutation, axis=1)

        def _make_minibatches(x):
            return x.reshape(
                (self.num_agents, self.config.num_minibatches, per_agent_mb_size)
                + x.shape[2:]
            )

        mb_traj = jax.tree.map(_make_minibatches, shuffled_traj)
        mb_adv = shuffled_adv.reshape(
            (self.num_agents, self.config.num_minibatches, per_agent_mb_size)
        )
        mb_tgt = shuffled_tgt.reshape(
            (self.num_agents, self.config.num_minibatches, per_agent_mb_size)
        )

        mb_traj = jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), mb_traj)
        mb_adv = jnp.swapaxes(mb_adv, 0, 1)
        mb_tgt = jnp.swapaxes(mb_tgt, 0, 1)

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
        mean_episode_return = jnp.mean(jnp.sum(trajectory.reward, axis=0))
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
            network=self.network,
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
            policy_config=_policy_config(self.config),
        )


@struct.dataclass
class IPPOInferencePolicy:
    """Feed-forward IPPO controller containing inference parameters only."""

    parameters: Any
    network: IPPOPolicy | IPPODiscretePolicy = struct.field(pytree_node=False)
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
        observations = stack_agent_obs(
            time_step.observations,
            self.metadata.agent_names,
        )
        policy_output = _apply_policy(
            self.network,
            self.parameters,
            observations,
        )
        if self.metadata.action_type == "continuous":
            action_means, values, log_stds = policy_output
            if deterministic:
                actions = jnp.clip(action_means, -1.0, 1.0)
                log_probs = jax.vmap(gaussian_log_prob)(
                    actions,
                    action_means,
                    log_stds,
                )
            else:
                agent_keys = jax.random.split(key, len(self.metadata.agent_names))
                actions, log_probs = jax.vmap(sample_gaussian)(
                    action_means,
                    log_stds,
                    agent_keys,
                )
        else:
            logits, values = policy_output
            if deterministic:
                actions = jnp.argmax(logits, axis=-1).astype(jnp.int32)
            else:
                actions = _sample_discrete_policy(logits, key)
            selected_log_probs = jnp.take_along_axis(
                jax.nn.log_softmax(logits, axis=-1),
                actions[..., None],
                axis=-1,
            ).squeeze(-1)
            log_probs = jnp.sum(selected_log_probs, axis=-1)

        info = PolicyInfo(
            values=jnp.stack((values, log_probs), axis=-1).astype(jnp.float32)
        )
        return (
            actions_to_env_dict(self.metadata.agent_names, actions),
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
    network = _build_network(artifact.policy_config, metadata)
    template = _initial_parameters(
        network,
        metadata,
        jax.random.PRNGKey(0),
    )
    parameters = serialization.from_bytes(template, artifact.payload)
    return IPPOInferencePolicy(
        parameters=parameters,
        network=network,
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
