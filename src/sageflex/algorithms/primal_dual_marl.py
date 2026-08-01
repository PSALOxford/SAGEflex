"""Primal-Dual MARL trainer with configurable IPPO / MAPPO critic variants."""

import time
from dataclasses import dataclass, field

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal

from sageflex.envs.registry import make_env
from sageflex.algorithms.config import BaseTrainingConfig
from sageflex.algorithms.util import (
    episode_next_time_indices,
    gaussian_entropy,
    gaussian_log_prob,
    masked_mean,
    sample_gaussian,
    select_env_rows,
    slice_episode_step,
    stack_agent_obs,
    zero_inactive_rows,
)

TRAINER_NAME = "primal_dual_marl"
POLICY_VARIANTS = ("ippo", "mappo_homo", "mappo_het")


@dataclass
class TrainingConfig(BaseTrainingConfig):
    """Hyperparameters for the primal-dual MARL trainer.

    Inherits all fields from :class:`~sageflex.algorithms.config.BaseTrainingConfig`.
    """

    algorithm: str = TRAINER_NAME
    """Trainer identifier. Always ``"primal_dual_marl"``."""

    policy_variant: str = "mappo_het"
    """Critic architecture — ``"ippo"`` (independent critics),
    ``"mappo_homo"`` (single shared global critic), or ``"mappo_het"``
    (shared-weight per-agent critic with device-type one-hot input)."""

    constraint_mode: str = "dual"
    """How constraint penalties are applied. ``"dual"`` learns Lagrange
    multipliers via projected subgradient ascent. ``"fixed"`` uses the
    constant coefficients in ``constraint_coeffs`` throughout training."""

    network_name: str = "ieee13"
    """Distribution network to load (e.g. ``"ieee13"``)."""

    # Override base defaults that differ for this trainer.
    num_agents: int = 10
    learning_rate: float = 5e-4
    ppo_epochs: int = 80
    print_every: int = 5
    test_prop: float = 0.2
    ent_coef: float = 0.005

    num_dual_iterations: int = 40
    """Number of outer loop iterations (dual variable updates). Each iteration
    runs ``primal_steps_per_dual`` inner primal steps before updating the
    multipliers."""

    primal_steps_per_dual: int = 30
    """Number of PPO rollout-and-update steps between each dual variable update."""

    constraint_lrs: dict = field(default_factory=dict)
    """Per-constraint dual variable learning rates, keyed by constraint name.
    Constraints absent from this dict (or with rate ``0.0``) have their
    multiplier frozen. Only used when ``constraint_mode="dual"``."""


def get_active_constraint_weights(config: TrainingConfig) -> dict:
    if str(config.constraint_mode).strip().lower() == "fixed":
        return dict(config.constraint_coeffs)
    return dict(config.constraint_lrs)


def normalize_policy_variant(policy_variant: str) -> str:
    normalized = str(policy_variant).strip().lower()
    if normalized not in POLICY_VARIANTS:
        raise ValueError(
            f"Unsupported policy_variant={policy_variant!r}. "
            f"Expected one of {POLICY_VARIANTS}."
        )
    return normalized


# ==============================================================================
# Helper functions
# ==============================================================================


def make_critic_obs(
    local_observations,
    global_observation,
    policy_variant,
    device_type_one_hot=None,
):
    """Build the critic input without repeating global state in the environment.

    ``local_observations`` is float32 ``(A, O)`` and
    ``global_observation`` is float32 ``(S,)``. Only the heterogeneous MAPPO
    critic needs one temporary ``(A, S)`` broadcast at its network boundary.
    """
    if policy_variant == "ippo":
        return local_observations
    if policy_variant == "mappo_homo":
        return global_observation
    if policy_variant == "mappo_het":
        num_agents = local_observations.shape[0]
        global_by_agent = jnp.broadcast_to(
            global_observation[None, :],
            (num_agents, global_observation.shape[0]),
        )
        parts = [global_by_agent, local_observations]
        if device_type_one_hot is not None:
            parts.append(device_type_one_hot)
        return jnp.concatenate(parts, axis=-1)
    raise ValueError(
        f"Unsupported policy_variant={policy_variant!r}. "
        f"Expected one of {POLICY_VARIANTS}."
    )


def build_type_signature_one_hot(type_labels):
    label_to_id = {}
    label_order = []
    type_ids = []
    for label in type_labels:
        if label not in label_to_id:
            label_to_id[label] = len(label_order)
            label_order.append(label)
        type_ids.append(label_to_id[label])
    type_ids = jnp.asarray(type_ids, dtype=jnp.int32)
    return jax.nn.one_hot(type_ids, len(label_order), dtype=jnp.float32), tuple(
        label_order
    )


def sample_categorical(logits, key):
    """Sample one categorical action and return its scalar log-probability."""
    action = jax.random.categorical(key, logits).astype(jnp.int32)
    return action, jax.nn.log_softmax(logits)[action]


# ==============================================================================
# Network architecture
# ==============================================================================


class Actor(nn.Module):
    action_dim: int = 1
    action_type: str = "continuous"
    init_log_std: float = 0.0

    @nn.compact
    def __call__(self, obs):
        a = nn.Dense(
            16,
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
            dtype=jnp.float32,
            param_dtype=jnp.float32,
        )(obs)
        a = nn.tanh(a)
        a = nn.Dense(
            self.action_dim,
            kernel_init=orthogonal(0.01),
            bias_init=constant(0.0),
            dtype=jnp.float32,
            param_dtype=jnp.float32,
        )(a)
        if self.action_type == "continuous":
            log_std = self.param(
                "log_std",
                nn.initializers.constant(self.init_log_std),
                (self.action_dim,),
                jnp.float32,
            )
            return a, log_std
        return a


class Critic(nn.Module):
    @nn.compact
    def __call__(self, obs):
        c = nn.Dense(
            64,
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
            dtype=jnp.float32,
            param_dtype=jnp.float32,
        )(obs)
        c = nn.tanh(c)
        c = nn.Dense(
            1,
            kernel_init=orthogonal(1.0),
            bias_init=constant(0.0),
            dtype=jnp.float32,
            param_dtype=jnp.float32,
        )(c)
        return jnp.squeeze(c, axis=-1)


class MARLPolicy(nn.Module):
    num_agents: int
    action_dim: int = 1
    action_type: str = "continuous"
    init_log_std: float = 0.0
    policy_variant: str = "ippo"

    @nn.compact
    def __call__(self, actor_obs_stack, critic_obs):
        VmappedActor = nn.vmap(
            Actor,
            variable_axes={"params": 0},
            split_rngs={"params": True},
            in_axes=0,
            out_axes=0,
            axis_size=self.num_agents,
        )(
            action_dim=self.action_dim,
            action_type=self.action_type,
            init_log_std=self.init_log_std,
        )
        actor_out = VmappedActor(actor_obs_stack)

        if self.policy_variant == "mappo_homo":
            value_global = Critic()(critic_obs)
            values = jnp.full((self.num_agents,), value_global)
        elif self.policy_variant == "mappo_het":
            SharedCritic = nn.vmap(
                Critic,
                variable_axes={"params": None},
                split_rngs={"params": False},
                in_axes=0,
                out_axes=0,
                axis_size=self.num_agents,
            )()
            values = SharedCritic(critic_obs)
        else:  # ippo
            VmappedCritic = nn.vmap(
                Critic,
                variable_axes={"params": 0},
                split_rngs={"params": True},
                in_axes=0,
                out_axes=0,
                axis_size=self.num_agents,
            )()
            values = VmappedCritic(critic_obs)

        if self.action_type == "continuous":
            action_means, log_stds = actor_out
            return action_means, values, log_stds
        return actor_out, values


# ==============================================================================
# Trainer
# ==============================================================================


class MARLTrainer:
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.algorithm = str(config.algorithm).strip().lower()
        if self.algorithm != TRAINER_NAME:
            raise ValueError(
                f"MARLTrainer expects algorithm={TRAINER_NAME!r}, "
                f"got {config.algorithm!r}."
            )
        self.policy_variant = normalize_policy_variant(config.policy_variant)
        self.constraint_mode = str(config.constraint_mode).strip().lower()
        self.action_type = config.action_type
        self.action_nbins = config.action_nbins
        self.num_agents = int(config.num_agents)
        if self.constraint_mode not in {"dual", "fixed"}:
            raise ValueError(
                f"Unsupported constraint_mode={config.constraint_mode!r}. "
                "Expected 'dual' or 'fixed'."
            )

        if int(config.episodes_per_batch) <= 0:
            raise ValueError(
                "config.episodes_per_batch must be set to a positive integer."
            )
        self._configure_episode_provider_for_training()

        self.env = make_env(config, mode="train")
        self.num_agents = int(self.env.num_agents)
        self.agent_names = tuple(self.env.agents)
        self.episode_length = self.env.episode_length
        self.agent_action_dims = tuple(
            int(self.env.action_spaces[a].shape[0]) for a in self.agent_names
        )

        init_batch = self._next_episode_batch()
        initial_steps = slice_episode_step(init_batch, 0)
        first_episode_step = jax.tree.map(lambda values: values[0], initial_steps)
        _, dummy_time_step = self.env.reset(
            jax.random.PRNGKey(config.seed),
            episode_step=first_episode_step,
        )
        for name in self.agent_names:
            observation = jnp.asarray(dummy_time_step.observations[name])
            if observation.dtype != jnp.float32 or observation.ndim != 1:
                raise ValueError(
                    "PrimalDualMARLTrainer requires rank-one float32 "
                    f"observations; agent {name!r} exposes "
                    f"{observation.dtype} {observation.shape}."
                )
            if len(self.env.action_spaces[name].shape) != 1:
                raise ValueError(
                    "PrimalDualMARLTrainer requires one flat action vector per "
                    f"agent; {name!r} exposes "
                    f"{self.env.action_spaces[name].shape}."
                )
        self.agent_obs_dims = tuple(
            int(jnp.asarray(dummy_time_step.observations[n]).shape[0])
            for n in self.agent_names
        )
        dummy_global_obs = jnp.asarray(dummy_time_step.global_observation)
        if dummy_global_obs.dtype != jnp.float32 or dummy_global_obs.ndim != 1:
            raise ValueError(
                "PrimalDualMARLTrainer requires one rank-one float32 global "
                f"observation; the environment exposes {dummy_global_obs.dtype} "
                f"{dummy_global_obs.shape}."
            )
        self.global_obs_dim = int(dummy_global_obs.shape[0])

        if len(set(self.agent_action_dims)) != 1 or len(set(self.agent_obs_dims)) != 1:
            raise ValueError("All agents must share the same obs and action dims.")
        if (
            str(config.action_type).strip().lower() == "discrete"
            and self.agent_action_dims[0] != 1
        ):
            raise ValueError(
                "PrimalDualMARLTrainer currently supports discrete policies only "
                "when each agent has one action component."
            )

        self.agent_type_signatures = tuple(self.env.agent_types_list)
        self.device_type_one_hot, _ = build_type_signature_one_hot(
            self.agent_type_signatures
        )

        # Unified constraint list: agent-level first, then global.
        # One dual variable per entry — no distinction in the lambda structure.
        self.agent_constraint_names: tuple[str, ...] = tuple(
            self.env.agent_constraint_names
        )
        self.global_constraint_names: tuple[str, ...] = tuple(
            self.env.global_constraint_names
        )
        self.n_agent_constraints = len(self.agent_constraint_names)
        self.n_global_constraints = len(self.global_constraint_names)
        self.all_constraint_names: tuple[str, ...] = (
            *self.agent_constraint_names,
            *self.global_constraint_names,
        )
        self.n_constraints = len(self.all_constraint_names)

        # Normalizer per constraint: device count for agent constraints, 1 for global.
        self.constraint_denoms = jnp.array(
            [self.env.agent_constraint_denoms[n] for n in self.agent_constraint_names]
            + [1.0] * self.n_global_constraints,
            dtype=jnp.float32,
        )

        # Constraint coefficients aligned to all_constraint_names.
        coeffs = config.constraint_coeffs
        self.constraint_coeffs = jnp.array(
            [coeffs.get(n, 0.0) for n in self.all_constraint_names], dtype=jnp.float32
        )

        # Learning rates aligned to all_constraint_names.
        lrs = config.constraint_lrs
        self.lrs = jnp.array(
            [lrs.get(n, 0.0) for n in self.all_constraint_names], dtype=jnp.float32
        )

        if config.action_type == "discrete":
            action_dim = config.action_nbins
        else:
            action_dim = self.agent_action_dims[0]

        self.model = MARLPolicy(
            num_agents=self.num_agents,
            action_dim=action_dim,
            action_type=config.action_type,
            init_log_std=config.init_log_std,
            policy_variant=self.policy_variant,
        )

        self.rng = jax.random.PRNGKey(config.seed)
        dummy_obs_stack = stack_agent_obs(
            dummy_time_step.observations,
            self.agent_names,
        )
        dummy_critic_obs = make_critic_obs(
            dummy_obs_stack,
            dummy_global_obs,
            self.policy_variant,
            self.device_type_one_hot,
        )
        self.rng, init_rng = jax.random.split(self.rng)
        self.params = self.model.init(init_rng, dummy_obs_stack, dummy_critic_obs)

        self.tx = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm),
            optax.adam(config.learning_rate, eps=1e-5),
        )
        self.opt_state = self.tx.init(self.params)

        # One coefficient per constraint type (learned duals or fixed penalties).
        if self.constraint_mode == "fixed":
            init_lambdas = self.constraint_coeffs
        else:
            init_lambdas = jnp.zeros(self.n_constraints, dtype=jnp.float32)
        self.dual_state = {"lambdas": init_lambdas}

        self._collect_batch_jit = jax.jit(self._collect_batch)
        self._batch_gae_jit = jax.jit(self._batch_gae)
        self._ppo_update_epochs_jit = jax.jit(self._ppo_update_epochs)
        self._dual_update_step_jit = jax.jit(self._dual_update_step)

    def _configure_episode_provider_for_training(self) -> None:
        provider = self.config.episode_provider
        if provider is None:
            raise ValueError("config.episode_provider must be set before training.")
        if provider.episodes_per_batch != int(self.config.episodes_per_batch):
            raise ValueError(
                "EpisodeProvider episodes_per_batch does not match the training config."
            )
        provider.set_split("train")
        self._episode_iterator = iter(provider)

    def _next_episode_batch(self):
        return next(self._episode_iterator)

    def _apply_model(self, params, local_observations, global_observation):
        critic_observation = make_critic_obs(
            local_observations,
            global_observation,
            self.policy_variant,
            self.device_type_one_hot,
        )
        return self.model.apply(
            params,
            local_observations,
            critic_observation,
        )

    def _collect_batch(self, params, rng_key, dual_state, episode_batch):
        """Collect one fixed-shape batch and mask rows after task termination.

        Runtime arrays use ``B`` environments, ``A`` agents, ``O`` local
        features, and one non-repeated ``S``-feature global observation.
        The scan remains length ``T`` for stable compilation; only the
        terminating transition is valid, and all later rows are fillers.
        """
        batch_size = int(self.config.episodes_per_batch)
        is_discrete = self.action_type == "discrete"
        batch_keys = jax.random.split(rng_key, batch_size)
        reset_and_scan_keys = jax.vmap(jax.random.split)(batch_keys)
        reset_keys = reset_and_scan_keys[:, 0]
        scan_keys = reset_and_scan_keys[:, 1]
        initial_steps = slice_episode_step(episode_batch, 0)
        states, time_steps = jax.vmap(self.env.reset)(reset_keys, initial_steps)
        # float32 (B, A, O) and float32 (B, S).
        local_observations = jnp.stack(
            [time_steps.observations[name] for name in self.agent_names],
            axis=1,
        )
        global_observations = time_steps.global_observation
        active = jnp.ones((batch_size,), dtype=jnp.bool_)

        # float32 (C_a,), (C_g,), and (C_a + C_g,).
        lambdas = dual_state["lambdas"]
        local_lambdas = lambdas[: self.n_agent_constraints]
        global_lambdas = lambdas[self.n_agent_constraints :]

        batched_model = jax.vmap(self._apply_model, in_axes=(None, 0, 0))

        def step_fn(carry, next_time_index):
            c_states, c_local_obs, c_global_obs, c_active, c_rngs = carry
            policy_local_obs = zero_inactive_rows(c_local_obs, c_active)
            policy_global_obs = zero_inactive_rows(c_global_obs, c_active)
            split_keys = jax.vmap(lambda key: jax.random.split(key, 3))(c_rngs)
            next_rngs = split_keys[:, 0]
            sample_rngs = split_keys[:, 1]
            step_keys = split_keys[:, 2]
            agent_keys = jax.vmap(
                lambda key: jax.random.split(key, self.num_agents)
            )(sample_rngs)

            if is_discrete:
                logits, values = batched_model(
                    params, policy_local_obs, policy_global_obs
                )
                actions, log_probs = jax.vmap(jax.vmap(sample_categorical))(
                    logits,
                    agent_keys,
                )
            else:
                action_means, values, log_stds = batched_model(
                    params,
                    policy_local_obs,
                    policy_global_obs,
                )
                actions, log_probs = jax.vmap(jax.vmap(sample_gaussian))(
                    action_means,
                    log_stds,
                    agent_keys,
                )
            values = zero_inactive_rows(values, c_active)
            actions = zero_inactive_rows(actions, c_active)
            log_probs = zero_inactive_rows(log_probs, c_active)
            env_actions = actions[..., None] if is_discrete else actions

            # Each leaf is (B, action_dim): float32 continuous commands or
            # int32 discrete-bin indices.
            actions_dict = {
                name: env_actions[:, agent_idx]
                for agent_idx, name in enumerate(self.agent_names)
            }
            next_episode_step = slice_episode_step(
                episode_batch,
                next_time_index,
            )
            candidate_states, candidate_steps = jax.vmap(self.env.step)(
                step_keys,
                c_states,
                actions_dict,
                next_episode_step,
            )

            # float32 (B, A), (B, A, C_a), and (B, C_g).
            base_rewards = jnp.stack(
                [candidate_steps.rewards[name] for name in self.agent_names],
                axis=1,
            )
            agent_violations = (
                jnp.stack(
                    [
                        jnp.where(
                            candidate_steps.constraints.agent_applicability[name],
                            candidate_steps.constraints.normalised_agent_violations[
                                name
                            ],
                            jnp.float32(0.0),
                        )
                        for name in self.agent_constraint_names
                    ],
                    axis=-1,
                )
                if self.agent_constraint_names
                else jnp.zeros(
                    (batch_size, self.num_agents, 0),
                    dtype=jnp.float32,
                )
            )
            global_violations = (
                jnp.stack(
                    [
                        jnp.where(
                            candidate_steps.constraints.global_applicability[name],
                            candidate_steps.constraints.normalised_global_violations[
                                name
                            ],
                            jnp.float32(0.0),
                        )
                        for name in self.global_constraint_names
                    ],
                    axis=-1,
                )
                if self.global_constraint_names
                else jnp.zeros((batch_size, 0), dtype=jnp.float32)
            )
            # float32 (B, C_a + C_g): one dual signal per constraint type.
            all_violations = jnp.concatenate(
                (
                    jnp.sum(agent_violations, axis=1),
                    global_violations,
                ),
                axis=-1,
            )

            if self.policy_variant == "mappo_homo":
                shared_rewards = (
                    jnp.mean(base_rewards, axis=1)
                    - (jnp.sum(agent_violations, axis=1) @ local_lambdas)
                    / self.num_agents
                    / 1000.0
                    - (global_violations @ global_lambdas) / 1000.0
                )
                shaped_rewards = jnp.broadcast_to(
                    shared_rewards[:, None],
                    (batch_size, self.num_agents),
                )
            else:
                shaped_rewards = base_rewards - (
                    agent_violations @ local_lambdas
                    + (global_violations @ global_lambdas)[:, None]
                ) / 1000.0

            # The terminal transition is valid. Rows after it contribute zero
            # to rewards, GAE, PPO losses, KPIs, and dual updates.
            valid = c_active
            shaped_rewards = jnp.where(valid[:, None], shaped_rewards, 0.0)
            shaped_rewards = jax.lax.stop_gradient(shaped_rewards)
            discounts = jnp.where(valid, candidate_steps.discount, 0.0)
            total_costs = jnp.where(
                valid,
                jnp.sum(candidate_steps.costs.original_agent, axis=1)
                + candidate_steps.costs.original_global_extra,
                0.0,
            )
            all_violations = jnp.where(
                valid[:, None],
                all_violations,
                0.0,
            )

            candidate_local_obs = jnp.stack(
                [
                    candidate_steps.observations[name]
                    for name in self.agent_names
                ],
                axis=1,
            )
            ended = candidate_steps.terminated | candidate_steps.truncated
            continuing = c_active & ~ended
            next_states = select_env_rows(c_active, candidate_states, c_states)
            next_local_obs = select_env_rows(
                continuing,
                candidate_local_obs,
                c_local_obs,
            )
            next_global_obs = select_env_rows(
                continuing,
                candidate_steps.global_observation,
                c_global_obs,
            )

            transition = (
                policy_local_obs,
                policy_global_obs,
                actions,
                log_probs,
                shaped_rewards,
                values,
                discounts,
                valid,
            )
            step_metrics = {
                "total_cost_GBP": total_costs,
                "all_vio": all_violations,
            }
            next_carry = (
                next_states,
                next_local_obs,
                next_global_obs,
                continuing,
                next_rngs,
            )
            return next_carry, (transition, step_metrics)

        next_time_indices = episode_next_time_indices(
            num_steps=self.episode_length,
            episode_length=self.episode_length,
        )
        carry = (states, local_observations, global_observations, active, scan_keys)
        final_carry, (transitions, step_metrics) = jax.lax.scan(
            step_fn,
            carry,
            next_time_indices,
        )
        _, final_local_obs, final_global_obs, final_active, _ = final_carry

        final_local_policy_obs = zero_inactive_rows(
            final_local_obs, final_active
        )
        final_global_policy_obs = zero_inactive_rows(
            final_global_obs, final_active
        )

        final_model_output = batched_model(
            params,
            final_local_policy_obs,
            final_global_policy_obs,
        )
        final_values = zero_inactive_rows(final_model_output[1], final_active)

        # Convert scan-major arrays from (T, B, ...) to (B, T, ...).
        transitions = jax.tree.map(lambda value: jnp.swapaxes(value, 0, 1), transitions)
        step_metrics = jax.tree.map(
            lambda value: jnp.swapaxes(value, 0, 1),
            step_metrics,
        )
        (
            local_obs_traj,
            global_obs_traj,
            actions_traj,
            log_probs_traj,
            rewards_traj,
            values_traj,
            discounts_traj,
            valid_traj,
        ) = transitions
        return (
            local_obs_traj,
            global_obs_traj,
            actions_traj,
            log_probs_traj,
            rewards_traj,
            values_traj,
            discounts_traj,
            valid_traj,
            final_values,
            step_metrics,
        )

    def _compute_gae(self, rewards, values, discounts, valid, final_values):
        config = self.config

        def _per_agent_gae(agent_rewards, agent_values, agent_final_val):
            def _get_advantages(gae_and_next_value, t_data):
                gae, next_value = gae_and_next_value
                reward, value, discount, is_valid = t_data
                # Select terminal/filler branches before multiplying so a
                # zero discount cannot carry a non-finite value into GAE.
                safe_discount = jnp.where(is_valid, discount, 0.0)
                continuing = jnp.logical_and(
                    is_valid, safe_discount != 0.0
                )
                bootstrap_value = jnp.where(continuing, next_value, 0.0)
                continuation_gae = jnp.where(continuing, gae, 0.0)
                safe_value = jnp.where(is_valid, value, 0.0)
                safe_reward = jnp.where(is_valid, reward, 0.0)
                delta = (
                    safe_reward
                    + config.gamma * safe_discount * bootstrap_value
                    - safe_value
                )
                gae = jnp.where(
                    is_valid,
                    delta
                    + config.gamma
                    * config.gae_lambda
                    * safe_discount
                    * continuation_gae,
                    0.0,
                )
                return (gae, safe_value), gae

            _, advantages = jax.lax.scan(
                _get_advantages,
                (jnp.zeros_like(agent_final_val, dtype=jnp.float32), agent_final_val),
                (agent_rewards, agent_values, discounts, valid),
                reverse=True,
                unroll=8,
            )
            safe_values = jnp.where(valid, agent_values, 0.0)
            targets = jnp.where(valid, advantages + safe_values, 0.0)
            return advantages, targets

        return jax.vmap(_per_agent_gae, in_axes=(1, 1, 0), out_axes=(1, 1))(
            rewards, values, final_values
        )

    def _ppo_update_epochs(
        self,
        params,
        opt_state,
        rng_key,
        local_obs_flat,
        global_obs_flat,
        actions_flat,
        old_log_probs_flat,
        advantages_flat,
        targets_flat,
        old_values_flat,
        valid_flat,
    ):
        config = self.config
        is_discrete = self.action_type == "discrete"
        batch_size_total = local_obs_flat.shape[0]
        num_minibatches = int(config.num_minibatches)
        if num_minibatches <= 0:
            raise ValueError("num_minibatches must be a positive integer.")
        if num_minibatches > batch_size_total:
            raise ValueError(
                "num_minibatches cannot exceed the flattened rollout size."
            )
        if batch_size_total % num_minibatches != 0:
            raise ValueError(
                "episodes_per_batch * num_envstep_per_update must be "
                "divisible by num_minibatches."
            )
        minibatch_size = batch_size_total // num_minibatches

        def _loss_fn(
            p,
            local_obs_mb,
            global_obs_mb,
            act_mb,
            old_lp_mb,
            adv_mb,
            tgt_mb,
            old_val_mb,
            valid_mb,
        ):
            batched_apply = jax.vmap(self._apply_model, in_axes=(None, 0, 0))
            if is_discrete:
                logits, values = batched_apply(p, local_obs_mb, global_obs_mb)

                def _lp_ent(logit, action):
                    log_softmax = jax.nn.log_softmax(logit)
                    log_prob = log_softmax[action]
                    entropy = -jnp.sum(jax.nn.softmax(logit) * log_softmax)
                    return log_prob, entropy

                log_probs, entropies = jax.vmap(jax.vmap(_lp_ent))(logits, act_mb)
            else:
                action_means, values, log_stds = batched_apply(
                    p,
                    local_obs_mb,
                    global_obs_mb,
                )

                def _lp_ent(mean, log_std, action):
                    return (
                        gaussian_log_prob(action, mean, log_std),
                        gaussian_entropy(log_std),
                    )

                log_probs, entropies = jax.vmap(jax.vmap(_lp_ent))(
                    action_means, log_stds, act_mb
                )

            valid_by_agent = valid_mb[:, None]
            log_prob_delta = jnp.where(
                valid_by_agent,
                log_probs - old_lp_mb,
                0.0,
            )
            ratio = jnp.exp(log_prob_delta)
            if self.policy_variant == "mappo_homo":
                adv_mean = masked_mean(adv_mb, valid_mb)
                adv_variance = masked_mean(
                    jnp.square(adv_mb - adv_mean),
                    valid_mb,
                )
            else:
                adv_mean = jax.vmap(
                    lambda agent_adv: masked_mean(agent_adv, valid_mb),
                    in_axes=1,
                )(adv_mb)
                adv_variance = jax.vmap(
                    lambda agent_adv, mean: masked_mean(
                        jnp.square(agent_adv - mean),
                        valid_mb,
                    ),
                    in_axes=(1, 0),
                )(adv_mb, adv_mean)
            normalised_advantages = jnp.where(
                valid_by_agent,
                (adv_mb - adv_mean) / (jnp.sqrt(adv_variance) + 1e-8),
                0.0,
            )

            loss_a1 = ratio * normalised_advantages
            loss_a2 = (
                jnp.clip(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps)
                * normalised_advantages
            )
            loss_actor = -masked_mean(jnp.minimum(loss_a1, loss_a2), valid_mb)

            value_pred_clipped = old_val_mb + (values - old_val_mb).clip(
                -config.clip_eps, config.clip_eps
            )
            value_loss = 0.5 * masked_mean(
                jnp.maximum(
                    jnp.square(values - tgt_mb),
                    jnp.square(value_pred_clipped - tgt_mb),
                ),
                valid_mb,
            )
            entropy = masked_mean(entropies, valid_mb)
            mean_ratio = masked_mean(ratio, valid_mb)
            total_loss = (
                loss_actor + config.vf_coef * value_loss - config.ent_coef * entropy
            )
            return total_loss, (loss_actor, value_loss, entropy, mean_ratio)

        def _update_minibatch(carry, minibatch):
            (
                local_obs_mb,
                global_obs_mb,
                act_mb,
                old_lp_mb,
                adv_mb,
                tgt_mb,
                old_val_mb,
                valid_mb,
            ) = minibatch

            def apply_update(current):
                params_inner, opt_state_inner = current
                (total_loss, aux), grads = jax.value_and_grad(
                    _loss_fn, has_aux=True
                )(
                    params_inner,
                    local_obs_mb,
                    global_obs_mb,
                    act_mb,
                    old_lp_mb,
                    adv_mb,
                    tgt_mb,
                    old_val_mb,
                    valid_mb,
                )
                updates, next_opt_state = self.tx.update(
                    grads, opt_state_inner, params_inner
                )
                next_params = optax.apply_updates(params_inner, updates)
                return (next_params, next_opt_state), (
                    total_loss,
                    *aux,
                    jnp.asarray(1.0, dtype=jnp.float32),
                )

            def skip_update(current):
                zero = jnp.asarray(0.0, dtype=jnp.float32)
                return current, (zero, zero, zero, zero, zero, zero)

            return jax.lax.cond(
                jnp.any(valid_mb),
                apply_update,
                skip_update,
                carry,
            )

        def _update_epoch(carry, epoch_rng):
            params_inner, opt_state_inner = carry
            permutation = jax.random.permutation(epoch_rng, batch_size_total)

            def _shuffle_and_split(x):
                return x[permutation].reshape(
                    (num_minibatches, minibatch_size) + x.shape[1:]
                )

            minibatches = tuple(
                _shuffle_and_split(x)
                for x in (
                    local_obs_flat,
                    global_obs_flat,
                    actions_flat,
                    old_log_probs_flat,
                    advantages_flat,
                    targets_flat,
                    old_values_flat,
                    valid_flat,
                )
            )
            (params_inner, opt_state_inner), mb_metrics = jax.lax.scan(
                _update_minibatch, (params_inner, opt_state_inner), minibatches
            )
            valid_minibatches = mb_metrics[-1]
            metrics = tuple(
                masked_mean(values, valid_minibatches)
                for values in mb_metrics[:-1]
            )
            return (params_inner, opt_state_inner), metrics

        epoch_rngs = jax.random.split(rng_key, config.ppo_epochs)
        (final_params, final_opt_state), epoch_metrics = jax.lax.scan(
            _update_epoch, (params, opt_state), epoch_rngs
        )
        last = jax.tree_util.tree_map(lambda x: x[-1], epoch_metrics)
        total_loss, actor_loss, critic_loss, entropy, ratio = last
        return (
            final_params,
            final_opt_state,
            total_loss,
            actor_loss,
            critic_loss,
            entropy,
            ratio,
        )

    def _dual_update_step(self, dual_state, mean_vios):
        """Projected subgradient ascent: lambda = max(0, lambda + lr * mean_violation)."""
        if self.constraint_mode == "fixed":
            return dual_state
        return {
            "lambdas": jnp.maximum(0.0, dual_state["lambdas"] + self.lrs * mean_vios)
        }

    def _batch_gae(self, rewards, values, discounts, valid, final_values):
        return jax.vmap(self._compute_gae)(
            rewards,
            values,
            discounts,
            valid,
            final_values,
        )

    def train(self):
        config = self.config

        print("Warming up JIT compilation...")
        warmup_start = time.time()
        self.rng, warmup_rng1, warmup_rng2 = jax.random.split(self.rng, 3)
        warmup_batch = self._next_episode_batch()
        warmup_rollout = self._collect_batch_jit(
            self.params, warmup_rng1, self.dual_state, warmup_batch
        )
        (
            local_obs_w,
            global_obs_w,
            act_w,
            lp_w,
            rew_w,
            val_w,
            discount_w,
            valid_w,
            fv_w,
            metrics_w,
        ) = warmup_rollout
        adv_w, tgt_w = self._batch_gae_jit(
            rew_w,
            val_w,
            discount_w,
            valid_w,
            fv_w,
        )
        BT_w = config.episodes_per_batch * self.episode_length
        warmup_update_result = self._ppo_update_epochs_jit(
            self.params,
            self.opt_state,
            warmup_rng2,
            local_obs_w.reshape((BT_w,) + local_obs_w.shape[2:]),
            global_obs_w.reshape((BT_w,) + global_obs_w.shape[2:]),
            act_w.reshape((BT_w,) + act_w.shape[2:]),
            lp_w.reshape((BT_w,) + lp_w.shape[2:]),
            adv_w.reshape((BT_w,) + adv_w.shape[2:]),
            tgt_w.reshape((BT_w,) + tgt_w.shape[2:]),
            val_w.reshape((BT_w,) + val_w.shape[2:]),
            valid_w.reshape((BT_w,)),
        )
        warmup_result = self._dual_update_step_jit(
            self.dual_state,
            jnp.zeros(self.n_constraints),
        )
        jax.block_until_ready((warmup_update_result, warmup_result))
        del (
            warmup_batch,
            warmup_rollout,
            local_obs_w,
            global_obs_w,
            act_w,
            lp_w,
            rew_w,
            val_w,
            discount_w,
            valid_w,
            fv_w,
            metrics_w,
            adv_w,
            tgt_w,
            warmup_update_result,
            warmup_result,
        )
        print(f"JIT compilation: {time.time() - warmup_start:.2f}s")

        # Build history dict dynamically from all constraint names.
        history: dict[str, list] = {
            "cost": [],
            "actor_loss": [],
            "critic_loss": [],
            "entropy": [],
        }
        for name in self.all_constraint_names:
            history[f"vio_{name}"] = []
            history[f"lam_{name}"] = []

        print(f"Starting {self.algorithm.upper()} Training:")
        print(f"  Policy Variant: {self.policy_variant}")
        print(f"  Action Type: {self.action_type}")
        print(f"  Constraint Mode: {self.constraint_mode}")
        print(f"  Constraints: {list(self.all_constraint_names)}")
        lr_str = ", ".join(
            f"{name}={float(self.lrs[i]):g}"
            for i, name in enumerate(self.all_constraint_names)
        )
        print(f"  Constraint LRs: {lr_str}")
        outer_loop_label = (
            "Dual Updates" if self.constraint_mode == "dual" else "Training Cycles"
        )
        print(f"  Outer Loop ({outer_loop_label}): {config.num_dual_iterations}")
        print(f"  Inner Loop (Rollouts per Dual): {config.primal_steps_per_dual}")
        print(f"  PPO Epochs per Rollout: {config.ppo_epochs}")
        print(f"  Episodes Per Batch: {config.episodes_per_batch}")

        training_start = time.time()
        try:
            for outer_i in range(config.num_dual_iterations):
                for inner_j in range(config.primal_steps_per_dual):
                    self.rng, collect_rng = jax.random.split(self.rng)
                    rollout_batch = self._next_episode_batch()
                    (
                        local_obs_traj,
                        global_obs_traj,
                        actions_traj,
                        log_probs_traj,
                        rewards_traj,
                        values_traj,
                        discounts_traj,
                        valid_traj,
                        final_values,
                        step_metrics,
                    ) = self._collect_batch_jit(
                        self.params, collect_rng, self.dual_state, rollout_batch
                    )

                    # float32 (B, T) and float32 (B, T, C_a + C_g).
                    cost_traj = step_metrics["total_cost_GBP"]
                    all_vio_traj = step_metrics["all_vio"]

                    # Preserve cumulative-episode KPI semantics while excluding
                    # fixed-shape filler rows after task termination.
                    valid_float = valid_traj.astype(jnp.float32)
                    mean_cost = jnp.mean(jnp.sum(cost_traj * valid_float, axis=1))
                    mean_vios = (
                        jnp.mean(
                            jnp.sum(
                                all_vio_traj * valid_float[..., None],
                                axis=1,
                            ),
                            axis=0,
                        )
                        / self.constraint_denoms
                    )  # float32 (C_a + C_g,)

                    advantages, targets = self._batch_gae_jit(
                        rewards_traj,
                        values_traj,
                        discounts_traj,
                        valid_traj,
                        final_values,
                    )

                    BT = config.episodes_per_batch * self.episode_length
                    local_obs_flat = local_obs_traj.reshape(
                        (BT,) + local_obs_traj.shape[2:]
                    )
                    global_obs_flat = global_obs_traj.reshape(
                        (BT,) + global_obs_traj.shape[2:]
                    )
                    actions_flat = actions_traj.reshape((BT,) + actions_traj.shape[2:])
                    log_probs_flat = log_probs_traj.reshape(
                        (BT,) + log_probs_traj.shape[2:]
                    )
                    advantages_flat = advantages.reshape((BT,) + advantages.shape[2:])
                    targets_flat = targets.reshape((BT,) + targets.shape[2:])
                    old_values_flat = values_traj.reshape((BT,) + values_traj.shape[2:])
                    valid_flat = valid_traj.reshape((BT,))

                    self.rng, ppo_rng = jax.random.split(self.rng)
                    (
                        self.params,
                        self.opt_state,
                        total_loss,
                        actor_loss,
                        critic_loss,
                        entropy,
                        ratio,
                    ) = self._ppo_update_epochs_jit(
                        self.params,
                        self.opt_state,
                        ppo_rng,
                        local_obs_flat,
                        global_obs_flat,
                        actions_flat,
                        log_probs_flat,
                        advantages_flat,
                        targets_flat,
                        old_values_flat,
                        valid_flat,
                    )

                    history["cost"].append(mean_cost)
                    history["actor_loss"].append(actor_loss)
                    history["critic_loss"].append(critic_loss)
                    history["entropy"].append(entropy)
                    for i, name in enumerate(self.all_constraint_names):
                        history[f"vio_{name}"].append(mean_vios[i])
                        history[f"lam_{name}"].append(self.dual_state["lambdas"][i])

                    if (
                        (inner_j + 1) % config.print_every == 0
                        or inner_j == config.primal_steps_per_dual - 1
                    ):
                        vio_str = " | ".join(
                            f"{n}={float(mean_vios[i]):.4f}"
                            for i, n in enumerate(self.all_constraint_names)
                        )
                        print(
                            f"  Primal [{outer_i + 1}/{config.num_dual_iterations}] "
                            f"Step {inner_j + 1}/{config.primal_steps_per_dual} | "
                            f"Cost: {mean_cost:.4f} | {vio_str} | "
                            f"Loss: {total_loss:.4f} | Actor: {actor_loss:.4f} | "
                            f"Critic: {critic_loss:.4f} | Entropy: {entropy:.4f}"
                        )
                    del (
                        rollout_batch,
                        local_obs_traj,
                        global_obs_traj,
                        actions_traj,
                        log_probs_traj,
                        rewards_traj,
                        values_traj,
                        discounts_traj,
                        valid_traj,
                        final_values,
                        step_metrics,
                        cost_traj,
                        all_vio_traj,
                        valid_float,
                        advantages,
                        targets,
                        local_obs_flat,
                        global_obs_flat,
                        actions_flat,
                        log_probs_flat,
                        advantages_flat,
                        targets_flat,
                        old_values_flat,
                        valid_flat,
                    )

                self.dual_state = self._dual_update_step_jit(self.dual_state, mean_vios)
                lam_str = " | ".join(
                    f"lambda_{n}={float(self.dual_state['lambdas'][i]):.3f}"
                    for i, n in enumerate(self.all_constraint_names)
                )
                update_label = (
                    "Fixed Penalties"
                    if self.constraint_mode == "fixed"
                    else "Dual Update"
                )
                print(
                    f"{update_label} {outer_i + 1}/{config.num_dual_iterations} | "
                    f"Cost: {mean_cost:.4f} | {lam_str}"
                )

        except KeyboardInterrupt:
            print("\nTraining interrupted. Returning current params.")

        jax.tree_util.tree_leaves(self.params)[0].block_until_ready()
        print(f"Training time (excl. JIT): {time.time() - training_start:.2f}s")
        return self.params, history
