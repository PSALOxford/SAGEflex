"""Self-contained MADDPG used by the SAGEflex custom-algorithm tutorial.

The tutorial uses n-step targets and current joint actions in the actor loss.
It does not implement policy ensembles.

References
----------
Lowe et al. (2017), MADDPG: https://arxiv.org/abs/1706.02275.
"""

from dataclasses import dataclass, field
from typing import Any, ClassVar

from flax import linen as nn
from flax import serialization, struct
import jax
import jax.numpy as jnp
import numpy as np
import optax

from collections.abc import Sequence
from contextlib import ExitStack
from functools import partial
import time
from typing import TYPE_CHECKING, cast
from sageflex.algorithms.api import TrainingResult
from sageflex.env_tools.parallel import environment_batch_functions

if TYPE_CHECKING:
    from sageflex.algorithm_tools.training import TrainingRun

from sageflex.algorithms import (
    AlgorithmDefinition,
    BaseTrainingConfig,
    PolicyEpisodeContext,
    EnvironmentMetadata,
    Learner,
    PolicyArtifact,
    PolicyDiagnostics,
    MetricsToTrack,
    TrainingMetrics,
    align_constraint_weights,
    build_environment_metadata,
)
from sageflex.algorithm_tools.rollout import episode_next_time_indices, select_environment_rows, slice_episode_step
from sageflex.algorithm_tools.checkpoints import restore_learner_state, serialize_learner_state


ALGORITHM_NAME = "tutorial_maddpg"

METRICS_TO_TRACK = MetricsToTrack(
    required=(
        "episode_return_mean",
        "cost",
        "normalized_constraint_violation_mean",
        "actor_loss",
        "critic_loss",
        "replay_size",
    )
)


@dataclass(frozen=True)
class TrainingConfig(BaseTrainingConfig):
    """MADDPG choices kept next to the equations that use them."""

    network_name: str = "hems"
    total_updates: int = 500
    steps_per_environment_per_update: int = 96
    num_parallel_envs: int = 64
    gradient_steps_per_update: int = 80
    hidden_dims: tuple[int, ...] = field(kw_only=True)
    actor_hidden_dims: tuple[int, ...] | None = None
    critic_hidden_dims: tuple[int, ...] | None = None
    actor_learning_rate: float = 3e-4
    critic_learning_rate: float = 1e-3
    replay_capacity: int = 262_144
    replay_batch_size: int = 1024
    n_step: int = 8
    uniform_warmup_updates: int = 1
    exploration_initial_std: float = 0.10
    exploration_final_std: float = 0.02
    exploration_decay_updates: int = 200
    target_tau: float = 0.005
    gamma: float = 0.9999


def _validate_environment(metadata: EnvironmentMetadata) -> None:
    """Reject environments that do not match this MADDPG implementation."""
    if metadata.action_type != "continuous":
        raise ValueError("tutorial_maddpg requires continuous actions.")
    observation_shapes = tuple(
        specification.shape for specification in metadata.observation_specs
    )
    action_shapes = tuple(
        specification.shape for specification in metadata.action_specs
    )
    if any(len(shape) != 1 for shape in observation_shapes):
        raise ValueError("tutorial_maddpg requires flat observations.")
    if any(len(shape) != 1 for shape in action_shapes):
        raise ValueError("tutorial_maddpg requires flat action vectors.")
    if len(set(observation_shapes)) != 1:
        raise ValueError(
            "tutorial_maddpg requires equal observation shapes across agents."
        )
    if len(set(action_shapes)) != 1:
        raise ValueError("tutorial_maddpg requires equal action shapes across agents.")


@dataclass(frozen=True, slots=True)
class PolicyConfig:
    hidden_dims: tuple[int, ...]
    exploration_std: float


class Actor(nn.Module):
    action_dim: int
    hidden_dims: tuple[int, ...]

    @nn.compact
    def __call__(self, observation):
        x = observation
        for width in self.hidden_dims:
            x = nn.tanh(nn.Dense(width)(x))
        return nn.tanh(nn.Dense(self.action_dim)(x)).astype(jnp.float32)


class CentralCritic(nn.Module):
    hidden_dims: tuple[int, ...]

    @nn.compact
    def __call__(self, joint_observation_action):
        x = joint_observation_action
        for width in self.hidden_dims:
            x = nn.relu(nn.Dense(width)(x))
        return nn.Dense(1)(x)[..., 0].astype(jnp.float32)


@struct.dataclass
class ReplayState:
    observations: jax.Array  # float32 (R, A, O)
    actions: jax.Array  # float32 (R, A, D)
    rewards: jax.Array  # float32 (R, A)
    bootstrap_discounts: jax.Array  # float32 (R,)
    next_observations: jax.Array  # float32 (R, A, O)
    valid: jax.Array  # bool (R,)
    position: jax.Array  # int32 scalar
    size: jax.Array  # int32 scalar


@struct.dataclass
class LearnerState:
    actor_params: Any
    critic_params: Any
    target_actor_params: Any
    target_critic_params: Any
    actor_opt_state: Any
    critic_opt_state: Any
    replay: ReplayState
    rng: jax.Array
    update_count: jax.Array


@struct.dataclass
class RolloutState:
    env_state: Any
    observations: jax.Array  # float32 (B, A, O)
    active: jax.Array  # bool (B,)
    rng: jax.Array


@struct.dataclass
class Transition:
    observations: jax.Array  # float32 (B, A, O)
    actions: jax.Array  # float32 (B, A, D)
    rewards: jax.Array  # float32 (B, A)
    discounts: jax.Array  # float32 (B,)
    next_observations: jax.Array  # float32 (B, A, O)
    valid: jax.Array  # bool (B,)
    cost: jax.Array  # float32 (B,)
    violations: jax.Array  # float32 (B, C)


def _stack_parameters(parameters):
    return jax.tree.map(lambda *leaves: jnp.stack(leaves), *parameters)


def _soft_update(target, online, tau):
    return jax.tree.map(
        lambda target_leaf, online_leaf: (
            (jnp.float32(1.0) - tau) * target_leaf + tau * online_leaf
        ),
        target,
        online,
    )


@struct.dataclass
class MADDPGPolicy:
    actor_params: Any
    metadata: EnvironmentMetadata = struct.field(pytree_node=False)
    hidden_dims: tuple[int, ...] = struct.field(pytree_node=False)
    exploration_std: float = struct.field(pytree_node=False)
    diagnostic_names: ClassVar[tuple[str, ...]] = ("mean_abs_action",)

    def initial_state(self, batch_shape: tuple[int, ...]) -> tuple[()]:
        del batch_shape
        return ()

    def prepare_episode(
        self, policy_state: tuple[()], context: PolicyEpisodeContext
    ) -> tuple[()]:
        del context
        return policy_state

    def reset(self, policy_state: tuple[()], episode_start: jax.Array) -> tuple[()]:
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
        from sageflex.agents.batching import array_policy_time_step, agent_action_dict

        actions, policy_state, diagnostics = self.act_arrays(
            policy_state, array_policy_time_step(time_step, self.metadata.agent_names),
            key, deterministic=deterministic,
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
        observations = time_step.observations.reshape(
            *time_step.observations.shape[:-1], len(self.metadata.agent_names), -1,
        )
        actor = Actor(
            self.metadata.action_specs[0].shape[0], self.hidden_dims,
        )
        agent_major_observations = jnp.moveaxis(observations, -2, 0)
        agent_major_actions = jax.vmap(actor.apply)(
            self.actor_params, agent_major_observations
        )
        actions = jnp.moveaxis(agent_major_actions, 0, -2)
        if not deterministic:
            noise = jax.random.normal(key, actions.shape, dtype=jnp.float32)
            actions = jnp.clip(
                actions + jnp.float32(self.exploration_std) * noise,
                -1.0,
                1.0,
            )
        mean_abs = jnp.mean(jnp.abs(actions), axis=-1, keepdims=True)
        diagnostics = PolicyDiagnostics(agent_diagnostics=jnp.moveaxis(mean_abs, -2, 0))
        return actions.reshape(*actions.shape[:-2], -1), policy_state, diagnostics


class MADDPGLearner:
    """Networks -> rollout -> replay -> Bellman/actor losses -> update."""

    def __init__(self, config: TrainingConfig, env: Any):
        self.config = config
        self.env = env
        self.metadata = build_environment_metadata(env)
        _validate_environment(self.metadata)
        self.agent_names = self.metadata.agent_names
        self.num_agents = len(self.agent_names)
        self.observation_dim = self.metadata.observation_specs[0].shape[0]
        self.action_dim = self.metadata.action_specs[0].shape[0]
        self.agent_constraint_names = self.metadata.agent_constraint_names
        self.global_constraint_names = self.metadata.global_constraint_names
        self.all_constraint_names = (
            *self.agent_constraint_names,
            *self.global_constraint_names,
        )
        self.agent_constraint_count = len(self.agent_constraint_names)
        self.constraint_penalties = jnp.asarray(
            align_constraint_weights(
                config.constraint_penalties,
                self.all_constraint_names,
            ),
            dtype=jnp.float32,
        )
        self.constraint_denoms = jnp.asarray(
            [env.agent_constraint_denoms[name] for name in self.agent_constraint_names]
            + [1.0] * len(self.global_constraint_names),
            dtype=jnp.float32,
        )
        self.metric_names = (
            "episode_return_mean",
            "cost",
            "normalized_constraint_violation_mean",
            "actor_loss",
            "critic_loss",
            "replay_size",
            "exploration_std",
            "uniform_warmup",
            *(f"vio_{name}" for name in self.all_constraint_names),
        )
        self.actor = Actor(
            self.action_dim,
            config.hidden_dims if config.actor_hidden_dims is None else config.actor_hidden_dims,
        )
        self.critic = CentralCritic(
            config.hidden_dims if config.critic_hidden_dims is None else config.critic_hidden_dims,
        )
        self.actor_optimizer = optax.chain(
            optax.clip_by_global_norm(config.max_gradient_norm),
            optax.adam(config.actor_learning_rate),
        )
        self.critic_optimizer = optax.chain(
            optax.clip_by_global_norm(config.max_gradient_norm),
            optax.adam(config.critic_learning_rate),
        )
        self.gamma = jnp.float32(config.gamma)
        self.tau = jnp.float32(config.target_tau)
        self._validate_config()
        self._reset_environments, self._step_environments, jit_shardings = (
            environment_batch_functions(env, config.training_device_ids)
        )
        self._compiled_update = jax.jit(self._update, **jit_shardings)

    def _validate_config(self):
        positive_ints = (
            "total_updates",
            "steps_per_environment_per_update",
            "gradient_steps_per_update",
            "replay_capacity",
            "replay_batch_size",
            "n_step",
            "exploration_decay_updates",
        )
        for name in positive_ints:
            value = getattr(self.config, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        transitions_per_rollout = (
            self.config.steps_per_environment_per_update * self.config.num_parallel_envs
        )
        if self.config.replay_capacity < transitions_per_rollout:
            raise ValueError("replay_capacity must hold at least one complete rollout.")
        if self.config.n_step > self.config.steps_per_environment_per_update:
            raise ValueError("n_step cannot exceed steps_per_environment_per_update.")
        if (
            type(self.config.uniform_warmup_updates) is not int
            or self.config.uniform_warmup_updates < 0
        ):
            raise ValueError("uniform_warmup_updates must be a non-negative integer.")
        for name in (
            "actor_learning_rate",
            "critic_learning_rate",
            "target_tau",
            "max_gradient_norm",
        ):
            value = float(getattr(self.config, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        if float(self.config.target_tau) > 1.0:
            raise ValueError("target_tau must be no larger than one.")
        for name in ("exploration_initial_std", "exploration_final_std"):
            value = float(getattr(self.config, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative.")
        if self.config.exploration_initial_std < self.config.exploration_final_std:
            raise ValueError(
                "exploration_initial_std must be at least exploration_final_std."
            )

    def _training_exploration_std(self, update_count):
        decay_step = jnp.maximum(
            update_count - self.config.uniform_warmup_updates,
            jnp.asarray(0, dtype=jnp.int32),
        )
        decay_fraction = jnp.minimum(
            decay_step.astype(jnp.float32)
            / jnp.float32(self.config.exploration_decay_updates),
            jnp.float32(1.0),
        )
        return jnp.float32(self.config.exploration_initial_std) + decay_fraction * (
            jnp.float32(self.config.exploration_final_std)
            - jnp.float32(self.config.exploration_initial_std)
        )

    def _actor_actions(self, params, observations):
        agent_major_observations = jnp.swapaxes(observations, 0, 1)
        agent_major_actions = jax.vmap(self.actor.apply)(
            params, agent_major_observations
        )
        return jnp.swapaxes(agent_major_actions, 0, 1)

    def _critic_values(self, params, observations, actions):
        batch_size = observations.shape[0]
        critic_input = jnp.concatenate(
            (
                observations.reshape(batch_size, -1),
                actions.reshape(batch_size, -1),
            ),
            axis=-1,
        )
        return jnp.swapaxes(
            jax.vmap(lambda p: self.critic.apply(p, critic_input))(params),
            0,
            1,
        )

    def initialize(self, key: jax.Array) -> LearnerState:
        keys = jax.random.split(key, 2 * self.num_agents + 1)
        actor_params = _stack_parameters(
            tuple(
                self.actor.init(
                    keys[index],
                    jnp.zeros((self.observation_dim,), dtype=jnp.float32),
                )
                for index in range(self.num_agents)
            )
        )
        critic_input_dim = self.num_agents * (self.observation_dim + self.action_dim)
        critic_params = _stack_parameters(
            tuple(
                self.critic.init(
                    keys[self.num_agents + index],
                    jnp.zeros((critic_input_dim,), dtype=jnp.float32),
                )
                for index in range(self.num_agents)
            )
        )
        capacity = self.config.replay_capacity
        replay = ReplayState(
            observations=jnp.zeros(
                (capacity, self.num_agents, self.observation_dim),
                dtype=jnp.float32,
            ),
            actions=jnp.zeros(
                (capacity, self.num_agents, self.action_dim), dtype=jnp.float32
            ),
            rewards=jnp.zeros((capacity, self.num_agents), dtype=jnp.float32),
            bootstrap_discounts=jnp.zeros((capacity,), dtype=jnp.float32),
            next_observations=jnp.zeros(
                (capacity, self.num_agents, self.observation_dim),
                dtype=jnp.float32,
            ),
            valid=jnp.zeros((capacity,), dtype=jnp.bool_),
            position=jnp.asarray(0, dtype=jnp.int32),
            size=jnp.asarray(0, dtype=jnp.int32),
        )
        return LearnerState(
            actor_params=actor_params,
            critic_params=critic_params,
            target_actor_params=actor_params,
            target_critic_params=critic_params,
            actor_opt_state=self.actor_optimizer.init(actor_params),
            critic_opt_state=self.critic_optimizer.init(critic_params),
            replay=replay,
            rng=keys[-1],
            update_count=jnp.asarray(0, dtype=jnp.int32),
        )

    def _initial_rollout(self, key, episode_batch):
        next_key, reset_key = jax.random.split(key)
        reset_keys = jax.random.split(reset_key, self.config.num_parallel_envs)
        initial_profiles = slice_episode_step(episode_batch, 0)
        env_state, time_step = self._reset_environments(reset_keys, initial_profiles)
        observations = time_step.observations.reshape(
            self.config.num_parallel_envs, self.num_agents, self.observation_dim,
        )
        return RolloutState(
            env_state=env_state,
            observations=observations,
            active=jnp.ones((self.config.num_parallel_envs,), dtype=jnp.bool_),
            rng=next_key,
        )

    def _collect(self, actor_params, rollout, episode_batch, update_count):
        exploration_std = self._training_exploration_std(update_count)
        is_uniform_warmup = update_count < self.config.uniform_warmup_updates

        def step(carry, next_time_index):
            next_key, exploration_key, env_key = jax.random.split(carry.rng, 3)
            action_shape = (
                self.config.num_parallel_envs,
                self.num_agents,
                self.action_dim,
            )
            policy_observations = jnp.where(
                carry.active[:, None, None],
                carry.observations,
                0.0,
            )

            def uniform_actions(_):
                return jax.random.uniform(
                    exploration_key,
                    action_shape,
                    dtype=jnp.float32,
                    minval=-1.0,
                    maxval=1.0,
                )

            def noisy_policy_actions(_):
                policy_actions = self._actor_actions(actor_params, policy_observations)
                noise = jax.random.normal(
                    exploration_key, action_shape, dtype=jnp.float32
                )
                return jnp.clip(
                    policy_actions + exploration_std * noise,
                    -1.0,
                    1.0,
                )

            actions = jax.lax.cond(
                is_uniform_warmup,
                uniform_actions,
                noisy_policy_actions,
                operand=None,
            )
            actions = jnp.where(carry.active[:, None, None], actions, 0.0)
            env_actions = actions.reshape(self.config.num_parallel_envs, -1)
            step_keys = jax.random.split(env_key, self.config.num_parallel_envs)
            next_profiles = slice_episode_step(episode_batch, next_time_index)
            candidate_state, time_step, _ = self._step_environments(
                step_keys,
                carry.env_state,
                env_actions,
                next_profiles,
            )
            candidate_observations = time_step.observations.reshape(
                self.config.num_parallel_envs, self.num_agents, self.observation_dim,
            )
            ended = time_step.terminated | time_step.truncated
            continuing = carry.active & ~ended
            next_observations = jnp.where(
                continuing[:, None, None],
                candidate_observations,
                carry.observations,
            )
            # A terminal observation is not a Bellman input. Mask it before
            # network evaluation; multiplying a NaN Q value by zero is too late.
            bootstrap_observations = jnp.where(
                (carry.active & (time_step.discount != 0.0))[:, None, None],
                candidate_observations,
                0.0,
            )
            base_rewards = time_step.rewards
            agent_penalties = self.constraint_penalties[: self.agent_constraint_count]
            global_penalties = self.constraint_penalties[self.agent_constraint_count :]
            constraint_penalty = jnp.zeros_like(
                time_step.costs.normalised_agent, dtype=jnp.float32
            )
            violation_parts = []
            if self.agent_constraint_names:
                agent_violations = jnp.stack(
                    tuple(
                        jnp.where(
                            time_step.constraints.agent_applicability[name],
                            time_step.constraints.normalised_agent_violations[name],
                            jnp.float32(0.0),
                        )
                        for name in self.agent_constraint_names
                    ),
                    axis=-1,
                ).astype(jnp.float32)
                constraint_penalty = constraint_penalty + jnp.tensordot(
                    agent_violations, agent_penalties, axes=([-1], [0])
                )
                violation_parts.append(jnp.sum(agent_violations, axis=1))
            if self.global_constraint_names:
                global_violations = jnp.stack(
                    tuple(
                        jnp.where(
                            time_step.constraints.global_applicability[name],
                            time_step.constraints.normalised_global_violations[name],
                            jnp.float32(0.0),
                        )
                        for name in self.global_constraint_names
                    ),
                    axis=-1,
                ).astype(jnp.float32)
                constraint_penalty = (
                    constraint_penalty + (global_violations @ global_penalties)[:, None]
                )
                violation_parts.append(global_violations)
            rewards = jax.lax.stop_gradient(
                base_rewards - constraint_penalty / jnp.float32(1000.0)
            )
            violations = (
                jnp.concatenate(violation_parts, axis=-1)
                if violation_parts
                else jnp.zeros((base_rewards.shape[0], 0), dtype=jnp.float32)
            )
            rewards = jnp.where(carry.active[:, None], rewards, 0.0)
            violations = jnp.where(carry.active[:, None], violations, 0.0)
            discounts = jnp.where(carry.active, time_step.discount, 0.0)
            cost = jnp.sum(
                time_step.costs.raw_agent, axis=-1, dtype=jnp.float32
            ) + jnp.asarray(time_step.costs.raw_global_extra, dtype=jnp.float32)
            cost = jnp.where(carry.active, cost, 0.0)
            transition = Transition(
                observations=policy_observations,
                actions=actions,
                rewards=rewards,
                discounts=discounts,
                next_observations=bootstrap_observations,
                valid=carry.active,
                cost=cost,
                violations=violations,
            )
            next_rollout = carry.replace(
                env_state=select_environment_rows(
                    carry.active, candidate_state, carry.env_state
                ),
                observations=next_observations,
                active=continuing,
                rng=next_key,
            )
            return next_rollout, transition

        indices = episode_next_time_indices(
            num_steps=self.config.steps_per_environment_per_update,
            episode_length=self.env.episode_length,
        )
        return jax.lax.scan(step, rollout, indices)

    def _n_step_targets(self, trajectory):
        num_steps = self.config.steps_per_environment_per_update
        rewards = jnp.zeros_like(trajectory.rewards)
        bootstrap_discounts = jnp.ones_like(trajectory.discounts, dtype=jnp.float32)
        next_observations = trajectory.next_observations

        for offset in range(self.config.n_step):
            available = (jnp.arange(num_steps) < num_steps - offset)[:, None]
            if offset == 0:
                shifted_rewards = trajectory.rewards
                shifted_discounts = trajectory.discounts
                shifted_next_observations = trajectory.next_observations
            else:
                shifted_rewards = jnp.concatenate(
                    (
                        trajectory.rewards[offset:],
                        jnp.zeros_like(trajectory.rewards[:offset]),
                    ),
                    axis=0,
                )
                shifted_discounts = jnp.concatenate(
                    (
                        trajectory.discounts[offset:],
                        jnp.zeros_like(trajectory.discounts[:offset]),
                    ),
                    axis=0,
                )
                shifted_next_observations = jnp.concatenate(
                    (
                        trajectory.next_observations[offset:],
                        jnp.zeros_like(trajectory.next_observations[:offset]),
                    ),
                    axis=0,
                )
            rewards = rewards + bootstrap_discounts[..., None] * jnp.where(
                available[..., None], shifted_rewards, jnp.float32(0.0)
            )
            next_observations = jnp.where(
                available[..., None, None],
                shifted_next_observations,
                next_observations,
            )
            bootstrap_discounts = bootstrap_discounts * jnp.where(
                available,
                self.gamma * shifted_discounts,
                jnp.float32(1.0),
            )
        return rewards, bootstrap_discounts, next_observations

    def _replay_add(self, replay, trajectory):
        count = (
            self.config.steps_per_environment_per_update * self.config.num_parallel_envs
        )
        indices = (
            replay.position + jnp.arange(count, dtype=jnp.int32)
        ) % self.config.replay_capacity

        def flatten(values):
            return values.reshape((count, *values.shape[2:]))

        rewards, bootstrap_discounts, next_observations = self._n_step_targets(
            trajectory
        )

        return replay.replace(
            observations=replay.observations.at[indices].set(
                flatten(trajectory.observations)
            ),
            actions=replay.actions.at[indices].set(flatten(trajectory.actions)),
            rewards=replay.rewards.at[indices].set(flatten(rewards)),
            bootstrap_discounts=replay.bootstrap_discounts.at[indices].set(
                flatten(bootstrap_discounts)
            ),
            next_observations=replay.next_observations.at[indices].set(
                flatten(next_observations)
            ),
            valid=replay.valid.at[indices].set(flatten(trajectory.valid)),
            position=(replay.position + count) % self.config.replay_capacity,
            size=jnp.minimum(self.config.replay_capacity, replay.size + count).astype(
                jnp.int32
            ),
        )

    def _replay_sample(self, replay, key):
        indices = jax.random.randint(
            key,
            (self.config.replay_batch_size,),
            0,
            replay.size,
        )
        return ReplayState(
            observations=replay.observations[indices],
            actions=replay.actions[indices],
            rewards=replay.rewards[indices],
            bootstrap_discounts=replay.bootstrap_discounts[indices],
            next_observations=replay.next_observations[indices],
            valid=replay.valid[indices],
            position=replay.position,
            size=replay.size,
        )

    @staticmethod
    def _masked_mean(values, valid):
        mask = jnp.broadcast_to(valid[:, None], values.shape)
        return jnp.sum(jnp.where(mask, values, 0.0)) / jnp.maximum(jnp.sum(mask), 1)

    def _critic_loss(
        self,
        critic_params,
        target_actor_params,
        target_critic_params,
        batch,
    ):
        next_actions = self._actor_actions(target_actor_params, batch.next_observations)
        next_q = self._critic_values(
            target_critic_params, batch.next_observations, next_actions
        )
        targets = jax.lax.stop_gradient(
            batch.rewards + batch.bootstrap_discounts[:, None] * next_q
        )
        q_values = self._critic_values(critic_params, batch.observations, batch.actions)
        return self._masked_mean(jnp.square(q_values - targets), batch.valid)

    def _actor_loss(self, actor_params, critic_params, batch):
        policy_actions = self._actor_actions(actor_params, batch.observations)
        other_agent_actions = jax.lax.stop_gradient(policy_actions)
        losses = []
        for agent_index in range(self.num_agents):
            # Q_i sees every current actor. Only mu_i receives this gradient.
            joint_actions = other_agent_actions.at[:, agent_index, :].set(
                policy_actions[:, agent_index, :]
            )
            q_values = self._critic_values(
                critic_params, batch.observations, joint_actions
            )[:, agent_index]
            numerator = jnp.sum(jnp.where(batch.valid, q_values, 0.0))
            losses.append(-numerator / jnp.maximum(jnp.sum(batch.valid), 1))
        return jnp.mean(jnp.stack(losses), dtype=jnp.float32)

    def _optimise_replay(self, state, replay, key):
        def apply_update(carry, batch):
            (
                actor_params,
                critic_params,
                target_actor_params,
                target_critic_params,
                actor_opt_state,
                critic_opt_state,
            ) = carry

            critic_loss, critic_grads = jax.value_and_grad(self._critic_loss)(
                critic_params,
                target_actor_params,
                target_critic_params,
                batch,
            )
            critic_updates, critic_opt_state = self.critic_optimizer.update(
                critic_grads, critic_opt_state, critic_params
            )
            critic_params = optax.apply_updates(critic_params, critic_updates)

            actor_loss, actor_grads = jax.value_and_grad(self._actor_loss)(
                actor_params, critic_params, batch
            )
            actor_updates, actor_opt_state = self.actor_optimizer.update(
                actor_grads, actor_opt_state, actor_params
            )
            actor_params = optax.apply_updates(actor_params, actor_updates)

            target_actor_params = _soft_update(
                target_actor_params, actor_params, self.tau
            )
            target_critic_params = _soft_update(
                target_critic_params, critic_params, self.tau
            )
            next_carry = (
                actor_params,
                critic_params,
                target_actor_params,
                target_critic_params,
                actor_opt_state,
                critic_opt_state,
            )
            return next_carry, jnp.stack((actor_loss, critic_loss))

        def gradient_step(carry, _):
            next_rng, sample_key = jax.random.split(carry[-1])
            batch = self._replay_sample(replay, sample_key)
            updated, losses = apply_update(carry[:-1], batch)
            # Freeze parameters, Adam state and targets for an all-padding
            # sample without a GPU control-flow branch on every replay step.
            has_valid_samples = jnp.any(batch.valid)
            updated = jax.tree.map(
                lambda candidate, previous: jnp.where(
                    has_valid_samples, candidate, previous
                ),
                updated,
                carry[:-1],
            )
            return (*updated, next_rng), jnp.where(has_valid_samples, losses, 0.0)

        initial = (
            state.actor_params,
            state.critic_params,
            state.target_actor_params,
            state.target_critic_params,
            state.actor_opt_state,
            state.critic_opt_state,
            key,
        )
        return jax.lax.scan(
            gradient_step,
            initial,
            xs=None,
            length=self.config.gradient_steps_per_update,
        )

    def _update(self, state, episode_batch):
        rollout_key, optimisation_key = jax.random.split(state.rng)
        rollout = self._initial_rollout(rollout_key, episode_batch)
        _, trajectory = self._collect(
            state.actor_params,
            rollout,
            episode_batch,
            state.update_count,
        )
        replay = self._replay_add(state.replay, trajectory)
        optimised, losses = self._optimise_replay(state, replay, optimisation_key)
        (
            actor_params,
            critic_params,
            target_actor_params,
            target_critic_params,
            actor_opt_state,
            critic_opt_state,
            next_key,
        ) = optimised
        actor_loss, critic_loss = jnp.mean(losses, axis=0)

        valid = trajectory.valid.astype(jnp.float32)
        episode_return = jnp.sum(
            trajectory.rewards * valid[..., None], dtype=jnp.float32
        ) / (self.config.num_parallel_envs * self.num_agents)
        cost = (
            jnp.sum(trajectory.cost * valid, dtype=jnp.float32)
            / self.config.num_parallel_envs
        )
        mean_violations = (
            jnp.mean(jnp.sum(trajectory.violations, axis=0), axis=0)
            / self.constraint_denoms
        )
        metrics = jnp.stack(
            (
                episode_return,
                cost,
                jnp.sum(mean_violations),
                actor_loss,
                critic_loss,
                replay.size.astype(jnp.float32),
                self._training_exploration_std(state.update_count),
                (state.update_count < self.config.uniform_warmup_updates).astype(
                    jnp.float32
                ),
                *mean_violations,
            )
        ).astype(jnp.float32)
        return state.replace(
            actor_params=actor_params,
            critic_params=critic_params,
            target_actor_params=target_actor_params,
            target_critic_params=target_critic_params,
            actor_opt_state=actor_opt_state,
            critic_opt_state=critic_opt_state,
            replay=replay,
            rng=next_key,
            update_count=state.update_count + jnp.asarray(1, dtype=jnp.int32),
        ), TrainingMetrics(metric_values=metrics)

    def update(self, state, episode_batch):
        return self._compiled_update(state, episode_batch)

    def build_policy(self, state):
        return MADDPGPolicy(
            state.actor_params,
            self.metadata,
            self.actor.hidden_dims,
            self.config.exploration_final_std,
        )

    def export_policy(self, state, metadata):
        if metadata != self.metadata:
            raise ValueError("Policy metadata must match the learner environment.")
        return PolicyArtifact(
            algorithm=ALGORITHM_NAME,
            parameter_bytes=serialization.to_bytes(state.actor_params),
            policy_config=PolicyConfig(
                exploration_std=self.config.exploration_final_std,
                hidden_dims=self.actor.hidden_dims,
            ),
        )


def build_learner(config: TrainingConfig, env: Any) -> Learner:
    implementation = MADDPGLearner(config, env)
    return Learner(
        total_updates=config.total_updates,
        steps_per_environment_per_update=config.episode_length,
        metric_names=implementation.metric_names,
        initialize=implementation.initialize,
        update=implementation.update,
        build_policy=implementation.build_policy,
        export_policy=implementation.export_policy,
        serialize_state=serialize_learner_state,
        restore_state=restore_learner_state,
    )


def _actor_template(metadata: EnvironmentMetadata, policy_config: PolicyConfig):
    actor = Actor(
        metadata.action_specs[0].shape[0], policy_config.hidden_dims,
    )
    keys = jax.random.split(jax.random.PRNGKey(0), len(metadata.agent_names))
    return _stack_parameters(
        tuple(
            actor.init(
                key,
                jnp.zeros(metadata.observation_specs[index].shape, dtype=jnp.float32),
            )
            for index, key in enumerate(keys)
        )
    )


def load_policy(
    artifact: PolicyArtifact, metadata: EnvironmentMetadata
) -> MADDPGPolicy:
    _validate_environment(metadata)
    if artifact.algorithm != ALGORITHM_NAME:
        raise ValueError(f"Expected algorithm={ALGORITHM_NAME!r}.")
    if not isinstance(artifact.policy_config, PolicyConfig):
        raise TypeError("Expected a MADDPG PolicyConfig artifact.")
    actor_params = serialization.from_bytes(
        _actor_template(metadata, artifact.policy_config), artifact.parameter_bytes
    )
    return MADDPGPolicy(
        actor_params,
        metadata,
        artifact.policy_config.hidden_dims,
        artifact.policy_config.exploration_std,
    )


def decode_policy_config(type_name: str, fields: dict[str, Any]) -> PolicyConfig:
    expected = f"{PolicyConfig.__module__}:{PolicyConfig.__qualname__}"
    if type_name != expected:
        raise ValueError(f"Expected policy config type {expected!r}.")
    decoded = dict(fields)
    if decoded.get("hidden_dims") is not None:
        decoded["hidden_dims"] = tuple(decoded["hidden_dims"])
    return PolicyConfig(**decoded)


def _update_chunk(
    runs: Sequence["TrainingRun"],
    update_count: int,
    compiled_updates: dict[tuple[int, bool], Any],
) -> tuple[tuple[list[jax.Array], tuple[int, ...]], ...]:
    """Read one batch per update and advance independent learner states."""
    from sageflex.algorithm_tools.training import print_metrics, update_seeds

    single_seed = len(runs) == 1
    snapshots = tuple(run.iterator.snapshot() for run in runs)
    shared_profiles = all(
        run.runtime.episode_provider is runs[0].runtime.episode_provider
        and snapshot == snapshots[0]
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
            batch = next(runs[0].iterator)
            profiles = batch.profiles
            batches = (batch,) * len(runs)
        else:
            batches = tuple(next(run.iterator) for run in runs)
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
    """Train this algorithm with one profile batch per learner update."""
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


MADDPG = AlgorithmDefinition(
    name=ALGORITHM_NAME,
    config_class=TrainingConfig,
    learn=learn,
    build_learner=build_learner,
    load_policy=load_policy,
    decode_policy_config=decode_policy_config,
    constraint_mode="soft",
    metrics_to_track=METRICS_TO_TRACK,
)
