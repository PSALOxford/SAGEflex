"""GradMA with exact-shape independent policies and environment gradients.

The file follows the algorithm's mathematical order:

``policy networks -> rollout -> environment gradient -> surrogate -> update``.

References
----------
Zhou, Zeng, and Morstyn (2026), GradMAP, Section III (GradMA):
https://arxiv.org/abs/2604.24549v2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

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

if TYPE_CHECKING:
    from sageflex.algorithm_tools.training import TrainingRun

from sageflex.algorithms.api import (
    AlgorithmDefinition,
    EnvironmentMetadata,
    EpisodeBatch,
    Learner,
    MetricsToTrack,
    PolicyArtifact,
    PolicyDiagnostics,
    PolicyEpisodeContext,
    TrainingMetrics,
    build_environment_metadata,
)
from sageflex.algorithms.config import BaseTrainingConfig
from sageflex.env_tools.parallel import environment_batch_functions
from sageflex.algorithms.primal_dual import (
    reward_penalties,
    resolve_constraint_schedule,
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
    stack_group_scalars_in_agent_order,
)
from sageflex.agents.networks import IndependentGaussianPolicy, get_activation
from sageflex.algorithm_tools.distributions import gaussian_entropy
from sageflex.algorithm_tools.rollout import (
    episode_gradient_keys,
    episode_next_time_indices,
    select_environment_rows,
    slice_episode_step,
)


ALGORITHM_NAME = "gradma"
PRIMAL_DUAL_ALGORITHM_NAME = "prdl-gradma"

GRADMA_METRICS_TO_TRACK = MetricsToTrack(
    required=(
        "episode_return_mean",
        "cost",
        "normalized_constraint_violation_mean",
        "surrogate_loss",
        "environment_gradient_norm",
        "invalid_environment_gradient_fraction",
        "rejected_environment_gradient_fraction",
        "entropy",
        "policy_std_mean",
    )
)


def _policy_hyperparameters(config: Any) -> tuple[str, float]:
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
    runtime_log_std = np.float32(log_std)
    if not np.isfinite(runtime_log_std):
        raise ValueError("initial_log_std must remain finite in float32.")
    return config.activation, float(runtime_log_std)


@dataclass(frozen=True)
class _GradMAConfig(BaseTrainingConfig):
    """Policy and rollout choices shared by both GradMA constraint modes."""

    network_name: str = "ieee13"
    learning_rate: float = 2.0e-3
    """Adam learning rate for the one policy update per fresh gradient."""

    entropy_coefficient: float = 0.01
    """Weight on diagonal-Gaussian entropy in the policy surrogate."""

    initial_log_std: float = -2.0
    """Initial log standard deviation for every continuous action component."""

    steps_per_environment_per_update: int = 96
    """Complete episode length differentiated in every learner update."""

    episode_batch_size: int | None = None
    """Episodes per update; None uses num_parallel_envs.

    Use an integer multiple of num_parallel_envs. Each parallel batch uses
    the same policy; gradients accumulate before one clipping/Adam step.
    """

    checkpoint_environment_step: bool = False
    """Recompute physical-step intermediates during reverse mode to save memory.

    Disabled by default. May add power-flow solves and increase update time.
    Does not remove the policy trajectory or action-gradient caches, and does
    not control checkpoints saved to disk.
    """

    hidden_dims: tuple[int, ...] = field(kw_only=True)
    """Required ordered hidden-layer widths, for example (128, 64, 32)."""

    record_episode_batches: bool = False
    """Save ordered source IDs and update PRNG keys for matched baselines.

    Optional host-side I/O after each actual update; excludes discarded warmup.
    Records use ``episode_gradient_keys`` and contain no expanded profiles.
    """

    actor_hidden_dims: tuple[int, ...] | None = None
    """Policy hidden widths; overrides hidden_dims when specified."""

    activation: str = "tanh"
    """Hidden activation, exactly ``"tanh"`` or ``"relu"``."""


@dataclass(frozen=True)
class TrainingConfig(_GradMAConfig):
    """GradMA with fixed differentiable constraint penalties."""

    training_updates: int = 1200
    """Number of fresh environment-gradient policy updates."""


@dataclass(frozen=True)
class PrimalDualTrainingConfig(_GradMAConfig):
    """GradMA with projected dual-ascent constraints."""

    dual_updates: int = 20
    """Number of projected dual-ascent steps."""

    policy_updates_per_dual_update: int = 60
    """Fresh environment-gradient updates before one dual-ascent step."""

    dual_learning_rates: dict[str, float] = field(default_factory=dict)
    """Projected-ascent learning rates keyed by exact constraint name."""


@dataclass(frozen=True, slots=True)
class GradMAInferenceConfig:
    """Architecture required to reconstruct an independent GradMA policy."""

    hidden_dims: tuple[int, ...]
    activation: str
    initial_log_std: float
    actor_hidden_dims: tuple[int, ...] | None = None


@struct.dataclass
class GradMATrajectory:
    """Cached policy quantities in exact execution groups.

    Every grouped leaf is time-major ``(T, A_group, B, feature)``. ``valid``
    is bool ``(T, B)`` and excludes filler after a terminated environment.
    """

    observations: dict[str, jax.Array]
    action_means: dict[str, jax.Array]
    action_stds: dict[str, jax.Array]
    action_noise: dict[str, jax.Array]
    raw_actions: dict[str, jax.Array]
    valid: jax.Array


@struct.dataclass
class EnvironmentRolloutMetrics:
    """Per-environment physical and learning signals from one replay."""

    episode_returns: jax.Array  # float32 (B, A)
    raw_costs: jax.Array  # float32 (B,)
    normalised_violations: jax.Array  # float32 (B, C)
    all_network_steps_converged: jax.Array  # bool (B,)


@struct.dataclass
class GradMALearnerState:
    """Independent policy parameters, dual variables, and learner progress."""

    params: Any
    opt_state: Any
    constraint_multipliers: jax.Array  # float32 (C,)
    rng: jax.Array
    update_count: jax.Array


def _build_policy_network(
    config: Any,
    group: ExecutionGroup,
) -> IndependentGaussianPolicy:
    activation, initial_log_std = _policy_hyperparameters(config)
    return IndependentGaussianPolicy(
        action_dim=group.action_dim,
        hidden_dims=(
            config.hidden_dims if config.actor_hidden_dims is None
            else config.actor_hidden_dims
        ),
        activation=activation,
        initial_log_std=initial_log_std,
    )


def _initial_parameters(
    network: IndependentGaussianPolicy,
    group: ExecutionGroup,
    key: jax.Array,
) -> Any:
    dummy_observation = jnp.zeros((group.observation_dim,), dtype=jnp.float32)
    parameter_keys = jax.random.split(key, group.num_parameter_sets)
    return jax.vmap(network.init, in_axes=(0, None))(
        parameter_keys,
        dummy_observation,
    )


def _apply_independent_policy(
    network: IndependentGaussianPolicy,
    parameters: Any,
    observations: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Apply one distinct parameter set per exact-shape agent row."""
    action_mean, log_std = jax.vmap(network.apply)(parameters, observations)
    broadcast_shape = (
        action_mean.shape[0],
        *((1,) * (action_mean.ndim - 2)),
        action_mean.shape[-1],
    )
    return action_mean, jnp.broadcast_to(
        log_std.reshape(broadcast_shape),
        action_mean.shape,
    )


def _policy_config(config: _GradMAConfig) -> GradMAInferenceConfig:
    activation, initial_log_std = _policy_hyperparameters(config)
    return GradMAInferenceConfig(
        config.hidden_dims, activation, initial_log_std, config.actor_hidden_dims,
    )


class GradMALearner:
    """One fresh environment gradient followed by one GradMA policy update."""

    def __init__(self, config: _GradMAConfig, env: Any):
        self.config = config
        self.env = env
        self.episode_batch_size = (
            config.num_parallel_envs
            if config.episode_batch_size is None else config.episode_batch_size
        )
        self.accumulation_steps = self.episode_batch_size // config.num_parallel_envs
        self.metadata = build_environment_metadata(env)
        self.algorithm_name = config.algorithm_name
        if self.metadata.action_type != "continuous":
            raise ValueError(
                f"{self.algorithm_name} requires a continuous-action environment."
            )
        if config.action_type != self.metadata.action_type:
            raise ValueError(
                "config.action_type must match the built environment: "
                f"{config.action_type!r} != {self.metadata.action_type!r}."
            )
        if type(config.num_parallel_envs) is not int or config.num_parallel_envs <= 0:
            raise ValueError("num_parallel_envs must be a positive integer.")
        if config.steps_per_environment_per_update != env.episode_length:
            raise ValueError(
                f"{self.algorithm_name} requires one complete episode per "
                "environment and update."
            )
        if config.episode_length != env.episode_length:
            raise ValueError("config.episode_length must match the environment.")

        self.agent_names = self.metadata.agent_names
        self.num_agents = len(self.agent_names)
        self.execution_groups = build_execution_groups(
            self.metadata,
            tuple(None for _ in self.agent_names),
        )
        self.networks = tuple(
            _build_policy_network(config, group) for group in self.execution_groups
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
        self.agent_constraint_count = len(self.agent_constraint_names)
        self.constraint_denominators = jnp.asarray(
            [env.agent_constraint_denoms[name] for name in self.agent_constraint_names]
            + [1.0] * len(self.global_constraint_names),
            dtype=jnp.float32,
        )
        self.constraint_schedule = resolve_constraint_schedule(
            config,
            self.all_constraint_names,
        )
        self.entropy_coefficient = jnp.asarray(
            config.entropy_coefficient,
            dtype=jnp.float32,
        )
        self.optimizer = optax.chain(
            optax.clip_by_global_norm(config.max_gradient_norm),
            optax.adam(config.learning_rate),
        )
        self.metric_names = (
            "episode_return_mean",
            "cost",
            "normalized_constraint_violation_mean",
            "surrogate_loss",
            "environment_gradient_norm",
            "invalid_environment_gradient_fraction",
            "rejected_environment_gradient_fraction",
            "entropy",
            "policy_std_mean",
            *(f"vio_{name}" for name in self.all_constraint_names),
            *(
                (f"lam_{name}" for name in self.all_constraint_names)
                if self.constraint_schedule.mode == "hard"
                else ()
            ),
        )
        self._next_time_indices = episode_next_time_indices(
            num_steps=env.episode_length,
            episode_length=env.episode_length,
        )
        self._reset_environments, self._step_environments, jit_shardings = (
            environment_batch_functions(env, config.training_device_ids)
        )
        self._compiled_update = jax.jit(self._update, **jit_shardings)

    def initialize(self, key: jax.Array) -> GradMALearnerState:
        split_keys = jax.random.split(key, len(self.execution_groups) + 1)
        params = {
            group.key: _initial_parameters(network, group, parameter_key)
            for group, network, parameter_key in zip(
                self.execution_groups,
                self.networks,
                split_keys[1:],
                strict=True,
            )
        }
        return GradMALearnerState(
            params=params,
            opt_state=self.optimizer.init(params),
            constraint_multipliers=jnp.zeros(
                (len(self.all_constraint_names),),
                dtype=jnp.float32,
            ),
            rng=split_keys[0],
            update_count=jnp.asarray(0, dtype=jnp.int32),
        )

    def _noise_by_group(self, key: jax.Array) -> dict[str, jax.Array]:
        group_keys = group_rngs(key, len(self.execution_groups))
        return {
            group.key: jax.random.normal(
                group_key,
                (
                    self.env.episode_length,
                    len(group.agent_names),
                    self.episode_batch_size,
                    group.action_dim,
                ),
                dtype=jnp.float32,
            )
            for group, group_key in zip(
                self.execution_groups,
                group_keys,
                strict=True,
            )
        }

    def _collect_policy_trajectory(
        self,
        params: Any,
        episode_batch: EpisodeBatch,
        reset_keys: jax.Array,
        step_keys: jax.Array,
        action_noise: dict[str, jax.Array],
    ) -> GradMATrajectory:
        initial_episode_steps = slice_episode_step(episode_batch, 0)
        env_state, time_step = self._reset_environments(
            reset_keys,
            initial_episode_steps,
        )
        observations = group_observations(
            time_step.observations, self.observation_component_indices,
        )
        active = jnp.ones((self.config.num_parallel_envs,), dtype=jnp.bool_)

        def collect_step(carry, scan_inputs):
            current_state, current_observations, current_active = carry
            next_time_index, environment_keys, noise_by_group = scan_inputs
            policy_outputs = {
                group.key: _apply_independent_policy(
                    network,
                    params[group.key],
                    current_observations[group.key],
                )
                for group, network in zip(
                    self.execution_groups,
                    self.networks,
                    strict=True,
                )
            }
            action_means = {
                group.key: policy_outputs[group.key][0]
                for group in self.execution_groups
            }
            action_stds = {
                group.key: jnp.exp(policy_outputs[group.key][1])
                for group in self.execution_groups
            }
            raw_actions = {
                group.key: action_means[group.key]
                + action_stds[group.key] * noise_by_group[group.key]
                for group in self.execution_groups
            }
            clipped_actions = {
                group.key: jnp.clip(raw_actions[group.key], -1.0, 1.0)
                for group in self.execution_groups
            }
            env_actions = flatten_group_actions(
                clipped_actions, self.action_component_indices,
            )
            next_episode_steps = slice_episode_step(
                episode_batch,
                next_time_index,
            )
            candidate_state, next_time_step, _ = self._step_environments(
                environment_keys,
                current_state,
                env_actions,
                next_episode_steps,
            )
            next_state = select_environment_rows(
                current_active,
                candidate_state,
                current_state,
            )
            candidate_observations = group_observations(
                next_time_step.observations, self.observation_component_indices,
            )
            continuing = current_active & ~(
                next_time_step.terminated | next_time_step.truncated
            )
            next_observations = {
                group.key: jnp.where(
                    continuing[None, :, None],
                    candidate_observations[group.key],
                    current_observations[group.key],
                )
                for group in self.execution_groups
            }
            outputs = (
                current_observations,
                action_means,
                action_stds,
                noise_by_group,
                raw_actions,
                current_active,
            )
            return (next_state, next_observations, continuing), outputs

        _, collected = jax.lax.scan(
            collect_step,
            (env_state, observations, active),
            (self._next_time_indices, step_keys, action_noise),
        )
        (
            trajectory_observations,
            action_means,
            action_stds,
            trajectory_noise,
            raw_actions,
            valid,
        ) = collected
        return GradMATrajectory(
            observations=jax.lax.stop_gradient(trajectory_observations),
            action_means=jax.lax.stop_gradient(action_means),
            action_stds=jax.lax.stop_gradient(action_stds),
            action_noise=jax.lax.stop_gradient(trajectory_noise),
            raw_actions=jax.lax.stop_gradient(raw_actions),
            valid=valid,
        )

    def _constraint_totals(self, time_step: Any) -> jax.Array:
        """Return per-environment constraint totals before dual averaging.

        Agent constraints sum their applicable agent contributions. Global
        constraints occur once because they describe one network state.
        """
        parts: list[jax.Array] = []
        if self.agent_constraint_names:
            agent_constraints = jnp.stack(
                [
                    jnp.where(
                        time_step.constraints.agent_applicability[name],
                        time_step.constraints.normalised_agent_violations[name],
                        jnp.float32(0.0),
                    )
                    for name in self.agent_constraint_names
                ],
                axis=-1,
            )  # float32 (B, A, C_agent)
            parts.append(jnp.sum(agent_constraints, axis=1))
        if self.global_constraint_names:
            global_constraints = jnp.stack(
                [
                    jnp.where(
                        time_step.constraints.global_applicability[name],
                        time_step.constraints.normalised_global_violations[name],
                        jnp.float32(0.0),
                    )
                    for name in self.global_constraint_names
                ],
                axis=-1,
            )  # float32 (B, C_global)
            parts.append(global_constraints)
        if not parts:
            return jnp.zeros(
                (self.config.num_parallel_envs, 0),
                dtype=jnp.float32,
            )
        return jnp.concatenate(parts, axis=-1)

    def _constraint_penalty(
        self,
        constraint_totals: jax.Array,
        constraint_weights: jax.Array,
    ) -> jax.Array:
        """Apply fixed penalties or dual multipliers in constraint order."""
        agent_penalty = (
            constraint_totals[:, : self.agent_constraint_count]
            @ constraint_weights[: self.agent_constraint_count]
        )
        global_penalty = (
            constraint_totals[:, self.agent_constraint_count :]
            @ constraint_weights[self.agent_constraint_count :]
        )
        return agent_penalty + self.num_agents * global_penalty

    def _environment_objective(
        self,
        raw_actions: dict[str, jax.Array],
        episode_batch: EpisodeBatch,
        reset_keys: jax.Array,
        step_keys: jax.Array,
        constraint_weights: jax.Array,
        adjoint_diagnostic: jax.Array | None = None,
    ) -> tuple[jax.Array, EnvironmentRolloutMetrics]:
        """Replay fixed actions and return the constrained environment loss."""
        initial_episode_steps = slice_episode_step(episode_batch, 0)
        env_state, _ = self._reset_environments(reset_keys, initial_episode_steps)
        active = jnp.ones((self.config.num_parallel_envs,), dtype=jnp.bool_)
        all_network_steps_converged = jnp.ones_like(active)

        def environment_step(carry, scan_inputs):
            current_state, current_active, previous_steps_converged = carry
            next_time_index, environment_keys, grouped_actions = scan_inputs
            clipped_actions = jax.tree.map(
                lambda actions: jnp.clip(actions, -1.0, 1.0),
                grouped_actions,
            )
            env_actions = flatten_group_actions(
                clipped_actions, self.action_component_indices,
            )
            next_episode_steps = slice_episode_step(
                episode_batch,
                next_time_index,
            )
            step_arguments = (
                environment_keys,
                current_state,
                env_actions,
                next_episode_steps,
            )
            if adjoint_diagnostic is not None:
                step_arguments += (adjoint_diagnostic * current_active.astype(jnp.float32),)
            candidate_state, time_step, network_step_converged = self._step_environments(*step_arguments)
            next_state = select_environment_rows(
                current_active,
                candidate_state,
                current_state,
            )
            rewards = time_step.rewards  # float32 (B, A)
            raw_cost = jnp.sum(time_step.costs.raw_agent, axis=-1) + (
                time_step.costs.raw_global_extra
            )
            constraint_totals = self._constraint_totals(time_step)
            normalised_violations = constraint_totals / self.constraint_denominators
            # GridEnv divides its normalised operating cost by 1000 when it
            # exposes reward. Undo that presentation scale here so the
            # physical-gradient and entropy terms retain the GradMA paper's
            # relative magnitude.
            step_objective = -jnp.float32(1000.0) * jnp.sum(
                rewards, axis=-1
            ) + self._constraint_penalty(
                constraint_totals,
                constraint_weights,
            )
            valid_float = current_active.astype(jnp.float32)
            step_objective = step_objective * valid_float
            rewards = rewards * valid_float[:, None]
            raw_cost = raw_cost * valid_float
            normalised_violations = normalised_violations * valid_float[:, None]
            continuing = current_active & ~(time_step.terminated | time_step.truncated)
            all_steps_converged = previous_steps_converged & (
                ~current_active | network_step_converged
            )
            return (next_state, continuing, all_steps_converged), (
                step_objective,
                rewards,
                raw_cost,
                normalised_violations,
            )

        if self.config.checkpoint_environment_step:
            environment_step = jax.checkpoint(environment_step, prevent_cse=False)

        final_replay_state, replay = jax.lax.scan(
            environment_step,
            (env_state, active, all_network_steps_converged),
            (self._next_time_indices, step_keys, raw_actions),
        )
        _, _, all_network_steps_converged = final_replay_state
        step_objective, rewards, raw_costs, normalised_violations = replay
        return jnp.sum(step_objective), EnvironmentRolloutMetrics(
            episode_returns=jnp.sum(rewards, axis=0),
            raw_costs=jnp.sum(raw_costs, axis=0),
            normalised_violations=jnp.sum(normalised_violations, axis=0),
            all_network_steps_converged=all_network_steps_converged,
        )

    def _clean_environment_gradients(
        self,
        action_gradients: dict[str, jax.Array],
        all_network_steps_converged: jax.Array,
    ) -> tuple[dict[str, jax.Array], jax.Array, jax.Array]:
        valid_environment = all_network_steps_converged
        for group in self.execution_groups:
            gradients = action_gradients[group.key]
            valid_environment = valid_environment & jnp.all(
                jnp.isfinite(gradients),
                axis=(0, 1, 3),
            )
        cleaned = {
            group.key: jnp.where(
                valid_environment[None, None, :, None],
                action_gradients[group.key],
                jnp.zeros_like(action_gradients[group.key]),
            )
            for group in self.execution_groups
        }
        invalid_fraction = jnp.mean(~valid_environment)
        return cleaned, valid_environment, invalid_fraction

    def _surrogate_loss(
        self,
        params: Any,
        trajectory: GradMATrajectory,
        action_gradients: dict[str, jax.Array],
        valid_environment: jax.Array,
        valid_agent_steps: jax.Array | None = None,
    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
        """Linearize the environment Lagrangian in Gaussian output space."""
        valid = trajectory.valid & valid_environment[None, :]
        if valid_agent_steps is None:
            valid_agent_steps = jnp.maximum(
                jnp.sum(valid) * self.num_agents, 1,
            ).astype(jnp.float32)
        physics_sum = jnp.asarray(0.0, dtype=jnp.float32)
        entropy_sum = jnp.asarray(0.0, dtype=jnp.float32)
        policy_entropy_sum = jnp.asarray(0.0, dtype=jnp.float32)
        std_sum = jnp.asarray(0.0, dtype=jnp.float32)
        std_count = jnp.asarray(0.0, dtype=jnp.float32)
        for group, network in zip(
            self.execution_groups,
            self.networks,
            strict=True,
        ):
            observations = jnp.swapaxes(
                trajectory.observations[group.key],
                0,
                1,
            )  # float32 (A_group, T, B, O)
            new_means, new_log_stds = _apply_independent_policy(
                network,
                params[group.key],
                observations,
            )
            new_means = jnp.swapaxes(new_means, 0, 1)
            new_log_stds = jnp.swapaxes(new_log_stds, 0, 1)
            new_stds = jnp.exp(new_log_stds)
            mean_gradients = action_gradients[group.key]
            std_gradients = (
                action_gradients[group.key] * trajectory.action_noise[group.key]
            )
            physics = jnp.sum(
                mean_gradients * (new_means - trajectory.action_means[group.key])
                + std_gradients * (new_stds - trajectory.action_stds[group.key]),
                axis=-1,
            )
            entropy = gaussian_entropy(new_log_stds)
            group_valid = valid[:, None, :]
            physics_sum = physics_sum + jnp.sum(jnp.where(group_valid, physics, 0.0))
            entropy_sum = entropy_sum + jnp.sum(jnp.where(group_valid, entropy, 0.0))
            # Diagnostics describe the policy on active observations, even when
            # a failed environment gradient excludes the row from learning.
            observed = trajectory.valid[:, None, :]
            policy_entropy_sum += jnp.sum(jnp.where(observed, entropy, 0.0))
            std_sum = std_sum + jnp.sum(jnp.where(observed[..., None], new_stds, 0.0))
            std_count = std_count + (
                jnp.sum(observed) * len(group.agent_names) * group.action_dim
            )

        mean_physics = physics_sum / valid_agent_steps
        mean_entropy = entropy_sum / valid_agent_steps
        mean_std = std_sum / jnp.maximum(std_count, 1.0)
        loss = mean_physics - self.entropy_coefficient * mean_entropy
        policy_entropy = policy_entropy_sum / jnp.maximum(
            jnp.sum(trajectory.valid) * self.num_agents, 1
        )
        return loss, (policy_entropy, mean_std)

    def _update(
        self,
        learner_state: GradMALearnerState,
        episode_batch: EpisodeBatch,
    ) -> tuple[GradMALearnerState, TrainingMetrics]:
        next_rng, reset_keys, step_keys, noise_rng = episode_gradient_keys(
            learner_state.rng, self.episode_batch_size, self.env.episode_length,
        )
        action_noise = self._noise_by_group(noise_rng)
        constraint_weights = reward_penalties(
            self.constraint_schedule,
            learner_state.constraint_multipliers,
        )

        def policy_gradient_batch(profiles, resets, steps, noise, valid_agent_steps=None):
            trajectory = self._collect_policy_trajectory(
                learner_state.params, profiles, resets, steps, noise,
            )
            (_, rollout_metrics), (action_gradients, anomalies) = jax.value_and_grad(
                self._environment_objective, argnums=(0, 5), has_aux=True,
            )(
                trajectory.raw_actions, profiles, resets, steps, constraint_weights,
                jnp.zeros((self.config.num_parallel_envs,), dtype=jnp.float32),
            )
            action_gradients, valid_environment, rejected = self._clean_environment_gradients(
                action_gradients, rollout_metrics.all_network_steps_converged,
            )
            (loss, (entropy, policy_std)), gradients = jax.value_and_grad(
                self._surrogate_loss, has_aux=True,
            )(
                learner_state.params, trajectory, action_gradients,
                valid_environment, valid_agent_steps,
            )
            valid_steps = (
                jnp.sum(trajectory.valid & valid_environment[None, :]) * self.num_agents
            )
            observed_steps = jnp.sum(trajectory.valid)
            return gradients, (
                rollout_metrics, loss, entropy, policy_std,
                optax.tree.norm(action_gradients), jnp.mean(anomalies > 0),
                rejected, valid_steps, observed_steps,
            )

        if self.accumulation_steps == 1:
            policy_gradients, (
                rollout_metrics, surrogate_loss, entropy, policy_std,
                environment_gradient_norm, anomaly_fraction,
                rejected_gradient_fraction, _, _,
            ) = policy_gradient_batch(episode_batch, reset_keys, step_keys, action_noise)
        else:
            num_batches = self.accumulation_steps
            parallel_envs = self.config.num_parallel_envs
            batch_inputs = (
                jax.tree.map(
                    lambda x: x.reshape(num_batches, parallel_envs, *x.shape[1:]),
                    episode_batch,
                ),
                reset_keys.reshape(num_batches, parallel_envs, *reset_keys.shape[1:]),
                jnp.moveaxis(step_keys.reshape(
                    self.env.episode_length, num_batches, parallel_envs, *step_keys.shape[2:],
                ), 1, 0),
                jax.tree.map(
                    lambda x: jnp.moveaxis(x.reshape(
                        *x.shape[:2], num_batches, parallel_envs, x.shape[-1],
                    ), 2, 0),
                    action_noise,
                ),
            )

            def accumulate(total, inputs):
                # Sum unnormalised gradients at the unchanged policy. Clip and
                # apply Adam only after the complete valid-step denominator.
                gradients, observations = policy_gradient_batch(
                    *inputs, valid_agent_steps=jnp.float32(1.0),
                )
                return jax.tree.map(jnp.add, total, gradients), observations

            gradient_sum, (
                rollout_metrics, losses, entropies, policy_stds, gradient_norms,
                anomaly_fractions, rejected_fractions, valid_steps, observed_steps,
            ) = jax.lax.scan(
                accumulate, jax.tree.map(jnp.zeros_like, learner_state.params), batch_inputs,
            )
            denominator = jnp.maximum(jnp.sum(valid_steps), 1).astype(jnp.float32)
            policy_gradients = jax.tree.map(lambda x: x / denominator, gradient_sum)
            surrogate_loss = jnp.sum(losses) / denominator
            observed_total = jnp.maximum(jnp.sum(observed_steps), 1)
            entropy = jnp.sum(entropies * observed_steps) / observed_total
            policy_std = jnp.sum(policy_stds * observed_steps) / observed_total
            environment_gradient_norm = jnp.sqrt(jnp.sum(jnp.square(gradient_norms)))
            anomaly_fraction = jnp.mean(anomaly_fractions)
            rejected_gradient_fraction = jnp.mean(rejected_fractions)
            rollout_metrics = jax.tree.map(
                lambda x: x.reshape(self.episode_batch_size, *x.shape[2:]), rollout_metrics,
            )
        parameter_updates, next_opt_state = self.optimizer.update(
            policy_gradients,
            learner_state.opt_state,
            learner_state.params,
        )
        next_params = optax.apply_updates(
            learner_state.params,
            parameter_updates,
        )
        mean_violations = jnp.mean(
            rollout_metrics.normalised_violations,
            axis=0,
        )
        update_count = learner_state.update_count + jnp.asarray(1, dtype=jnp.int32)
        next_multipliers = update_multipliers(
            self.constraint_schedule,
            learner_state.constraint_multipliers,
            mean_violations,
            update_count,
        )
        next_state = learner_state.replace(
            params=next_params,
            opt_state=next_opt_state,
            constraint_multipliers=next_multipliers,
            rng=next_rng,
            update_count=update_count,
        )
        base_metrics = jnp.stack(
            (
                jnp.mean(rollout_metrics.episode_returns),
                jnp.mean(rollout_metrics.raw_costs),
                jnp.sum(mean_violations),
                surrogate_loss,
                environment_gradient_norm,
                anomaly_fraction,
                rejected_gradient_fraction,
                entropy,
                policy_std,
            )
        ).astype(jnp.float32)
        metric_parts = [base_metrics, mean_violations]
        if self.constraint_schedule.mode == "hard":
            metric_parts.append(learner_state.constraint_multipliers)
        return next_state, TrainingMetrics(
            metric_values=jnp.concatenate(tuple(metric_parts))
        )

    def update(
        self,
        learner_state: GradMALearnerState,
        episode_batch: EpisodeBatch,
    ) -> tuple[GradMALearnerState, TrainingMetrics]:
        return self._compiled_update(learner_state, episode_batch)

    def build_policy(
        self,
        learner_state: GradMALearnerState,
    ) -> "GradMAInferencePolicy":
        return GradMAInferencePolicy(
            parameters=learner_state.params,
            networks=self.networks,
            execution_groups=self.execution_groups,
            metadata=self.metadata,
        )

    def export_policy(
        self,
        learner_state: GradMALearnerState,
        metadata: EnvironmentMetadata,
    ) -> PolicyArtifact:
        if metadata != self.metadata:
            raise ValueError(
                "Policy export metadata must match the learner environment."
            )
        return PolicyArtifact(
            algorithm=self.algorithm_name,
            parameter_bytes=serialization.to_bytes(learner_state.params),
            policy_config=_policy_config(self.config),
        )


@struct.dataclass
class GradMAInferencePolicy:
    """Independent GradMA policies used by evaluation and dispatch."""

    parameters: Any
    networks: tuple[IndependentGaussianPolicy, ...] = struct.field(pytree_node=False)
    execution_groups: tuple[ExecutionGroup, ...] = struct.field(pytree_node=False)
    metadata: EnvironmentMetadata = struct.field(pytree_node=False)
    diagnostic_names: ClassVar[tuple[str, ...]] = ("policy_mean", "policy_std")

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
        group_keys = group_rngs(key, len(self.execution_groups))
        actions: dict[str, jax.Array] = {}
        means: dict[str, jax.Array] = {}
        stds: dict[str, jax.Array] = {}
        for group, network, group_key in zip(
            self.execution_groups,
            self.networks,
            group_keys,
            strict=True,
        ):
            action_mean, log_std = _apply_independent_policy(
                network,
                self.parameters[group.key],
                observations[group.key],
            )
            action_std = jnp.exp(log_std)
            sampled_action = (
                action_mean
                if deterministic
                else action_mean
                + action_std
                * jax.random.normal(group_key, action_mean.shape, dtype=jnp.float32)
            )
            actions[group.key] = jnp.clip(sampled_action, -1.0, 1.0)
            means[group.key] = jnp.mean(action_mean, axis=-1)
            stds[group.key] = jnp.mean(action_std, axis=-1)
        mean_stack = stack_group_scalars_in_agent_order(
            means,
            self.execution_groups,
        )
        std_stack = stack_group_scalars_in_agent_order(
            stds,
            self.execution_groups,
        )
        return (
            flatten_group_actions(
                actions,
                group_component_indices(
                    self.metadata.action_specs, self.execution_groups
                ),
            ),
            policy_state,
            PolicyDiagnostics(
                agent_diagnostics=jnp.stack((mean_stack, std_stack), axis=-1).astype(
                    jnp.float32
                )
            ),
        )


def _build_learner(config: _GradMAConfig, env: Any) -> Learner:
    implementation = GradMALearner(config, env)
    return Learner(
        total_updates=implementation.constraint_schedule.total_updates,
        episode_batch_size=implementation.episode_batch_size,
        steps_per_environment_per_update=config.steps_per_environment_per_update,
        metric_names=implementation.metric_names,
        initialize=implementation.initialize,
        update=implementation.update,
        build_policy=implementation.build_policy,
        export_policy=implementation.export_policy,
        serialize_state=serialize_learner_state,
        restore_state=restore_learner_state,
    )


def _load_policy_for_algorithm(
    artifact: PolicyArtifact,
    metadata: EnvironmentMetadata,
    expected_algorithm: str,
) -> GradMAInferencePolicy:
    if metadata.action_type != "continuous":
        raise ValueError(f"{expected_algorithm} requires continuous actions.")
    if artifact.algorithm != expected_algorithm:
        raise ValueError(
            f"{expected_algorithm} cannot load algorithm={artifact.algorithm!r}."
        )
    if not isinstance(artifact.policy_config, GradMAInferenceConfig):
        raise TypeError("GradMA policy_config must be GradMAInferenceConfig.")
    groups = build_execution_groups(
        metadata,
        tuple(None for _ in metadata.agent_names),
    )
    networks = tuple(
        _build_policy_network(artifact.policy_config, group) for group in groups
    )
    parameter_keys = jax.random.split(jax.random.PRNGKey(0), len(groups))
    template = {
        group.key: _initial_parameters(network, group, parameter_key)
        for group, network, parameter_key in zip(
            groups,
            networks,
            parameter_keys,
            strict=True,
        )
    }
    parameters = serialization.from_bytes(template, artifact.parameter_bytes)
    return GradMAInferencePolicy(
        parameters,
        networks,
        groups,
        metadata,
    )


def _load_policy(
    artifact: PolicyArtifact,
    metadata: EnvironmentMetadata,
) -> GradMAInferencePolicy:
    return _load_policy_for_algorithm(artifact, metadata, ALGORITHM_NAME)


def _load_primal_dual_policy(
    artifact: PolicyArtifact,
    metadata: EnvironmentMetadata,
) -> GradMAInferencePolicy:
    return _load_policy_for_algorithm(
        artifact,
        metadata,
        PRIMAL_DUAL_ALGORITHM_NAME,
    )


def _decode_policy_config(
    type_name: str,
    fields: dict[str, Any],
) -> GradMAInferenceConfig:
    expected = (
        f"{GradMAInferenceConfig.__module__}:{GradMAInferenceConfig.__qualname__}"
    )
    if type_name != expected:
        raise ValueError(
            f"GradMA policy config type must be {expected!r}, found {type_name!r}."
        )
    decoded = dict(fields)
    for name in ("hidden_dims", "actor_hidden_dims"):
        if decoded.get(name) is not None:
            decoded[name] = tuple(decoded[name])
    policy_config = GradMAInferenceConfig(**decoded)
    activation, initial_log_std = _policy_hyperparameters(policy_config)
    return GradMAInferenceConfig(
        policy_config.hidden_dims, activation, initial_log_std, policy_config.actor_hidden_dims,
    )


def _update_chunk(
    runs: Sequence["TrainingRun"],
    update_count: int,
    compiled_updates: dict[tuple[int, bool], Any],
) -> tuple[tuple[list[jax.Array], tuple[int, ...]], ...]:
    """Read one batch per update and advance independent learner states."""
    from sageflex.algorithm_tools.training import print_metrics, update_seeds, record_episode_batch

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
        parent_keys = (state.rng,) if single_seed else tuple(previous.rng for previous in state)
        state, metrics = update(state, profiles)
        for run, key, batch in zip(runs, parent_keys, batches, strict=True):
            if run.runtime.config.record_episode_batches:
                jax.block_until_ready(metrics)
                record_episode_batch(run, run.completed_updates + offset + 1, key, batch)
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


GRADMA = AlgorithmDefinition(
    name=ALGORITHM_NAME,
    config_class=TrainingConfig,
    learn=learn,
    build_learner=_build_learner,
    load_policy=_load_policy,
    decode_policy_config=_decode_policy_config,
    constraint_mode="soft",
    metrics_to_track=GRADMA_METRICS_TO_TRACK,
)

PRDL_GRADMA = AlgorithmDefinition(
    name=PRIMAL_DUAL_ALGORITHM_NAME,
    config_class=PrimalDualTrainingConfig,
    learn=learn,
    build_learner=_build_learner,
    load_policy=_load_primal_dual_policy,
    decode_policy_config=_decode_policy_config,
    constraint_mode="hard",
    metrics_to_track=GRADMA_METRICS_TO_TRACK,
)
