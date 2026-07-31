"""Primal-Dual MARL trainer with configurable IPPO / MAPPO critic variants."""

import time
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
import optax
import flax.linen as nn
from flax.linen.initializers import constant, orthogonal

from sageflex.envs import make_training_env
from sageflex.algorithms.config import BaseTrainingConfig
from sageflex.algorithms.util import (
    actions_to_env_dict,
    episode_next_time_indices,
    gaussian_entropy,
    gaussian_log_prob,
    sample_gaussian,
    slice_episode_step,
    stack_agent_obs,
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


def make_critic_obs(obs_stack, policy_variant, device_type_one_hot=None):
    if policy_variant == "ippo":
        return obs_stack
    if policy_variant == "mappo_homo":
        return obs_stack.flatten()
    if policy_variant == "mappo_het":
        N = obs_stack.shape[0]
        global_obs = obs_stack.flatten()
        global_tiled = jnp.tile(global_obs, (N, 1))
        parts = [global_tiled, obs_stack]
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

        self.env = make_training_env(config, mode="train")
        self.num_agents = int(self.env.num_agents)
        self.agent_names = tuple(self.env.agents)
        self.episode_length = self.env.episode_length
        self.agent_action_dims = tuple(
            int(self.env.action_spaces[a].shape[0]) for a in self.agent_names
        )

        init_batch = self._next_episode_batch()
        initial_steps = slice_episode_step(init_batch, 0)
        first_episode_step = jax.tree.map(lambda values: values[0], initial_steps)
        dummy_obs, _ = self.env.reset(
            jax.random.PRNGKey(config.seed),
            episode_step=first_episode_step,
        )
        for name in self.agent_names:
            observation = jnp.asarray(dummy_obs[name])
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
            int(jnp.asarray(dummy_obs[n]).shape[0]) for n in self.agent_names
        )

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
        dummy_obs_stack = stack_agent_obs(dummy_obs, self.agent_names)
        dummy_critic_obs = make_critic_obs(
            dummy_obs_stack,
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

    def _single_episode_rollout(self, params, rng_key, dual_state, episode_data):
        is_discrete = self.action_type == "discrete"
        k1, k2 = jax.random.split(rng_key)
        initial_step = slice_episode_step(episode_data, 0)
        obs, state = self.env.reset(
            k1,
            episode_step=initial_step,
        )
        obs_stack = stack_agent_obs(obs, self.agent_names)

        lambdas = dual_state["lambdas"]  # (n_constraints,) — one per constraint type

        def step_fn(carry, next_time_index):
            c_obs_stack, c_state, c_rng = carry
            c_rng, sample_rng, step_rng = jax.random.split(c_rng, 3)
            critic_obs = make_critic_obs(
                c_obs_stack,
                self.policy_variant,
                self.device_type_one_hot,
            )

            if is_discrete:
                logits, values = self.model.apply(params, c_obs_stack, critic_obs)
                agent_rngs = jax.random.split(sample_rng, self.num_agents)

                def sample_categorical(logit, rng):
                    action = jax.random.categorical(rng, logit)
                    log_prob = jax.nn.log_softmax(logit)[action]
                    return action, log_prob

                actions, log_probs = jax.vmap(sample_categorical)(logits, agent_rngs)
            else:
                action_means, values, log_stds = self.model.apply(
                    params, c_obs_stack, critic_obs
                )
                agent_rngs = jax.random.split(sample_rng, self.num_agents)
                actions, log_probs = jax.vmap(sample_gaussian)(
                    action_means, log_stds, agent_rngs
                )

            env_actions = actions[:, None] if is_discrete else actions
            actions_dict = actions_to_env_dict(self.agent_names, env_actions)
            next_episode_step = slice_episode_step(
                episode_data,
                next_time_index,
            )
            next_obs, next_state, rewards, dones, infos = self.env.step_env(
                step_rng,
                c_state,
                actions_dict,
                next_episode_step,
            )

            n = infos["normalised"]
            ac = n["agent_constraints"]
            gc = n["global_constraints"]
            base_reward = stack_agent_obs(rewards, self.agent_names)

            # Stack per-agent constraint violations — shape (N, C_a).
            ac_stack = (
                jnp.stack([ac[k] for k in self.agent_constraint_names], axis=-1)
                if self.agent_constraint_names
                else jnp.zeros((self.num_agents, 0), dtype=jnp.float32)
            )
            # Global constraint values — shape (C_g,).
            gc_stack = (
                jnp.stack([gc[k] for k in self.global_constraint_names])
                if self.global_constraint_names
                else jnp.zeros((0,), dtype=jnp.float32)
            )

            # Aggregate same-type constraints across all agents for the dual update signal.
            # all_vio[c] = total violation for constraint type c — shape (n_constraints,)
            all_vio = jnp.concatenate(
                [
                    jnp.sum(ac_stack, axis=0),  # (C_a,)
                    gc_stack,  # (C_g,)
                ]
            )

            # Split unified lambdas back into agent-level and global parts for reward shaping.
            lambdas_ac = lambdas[: self.n_agent_constraints]  # (C_a,)
            lambdas_gc = lambdas[self.n_agent_constraints :]  # (C_g,)

            if self.policy_variant == "mappo_homo":
                # A homogeneous critic receives the mean base reward plus an
                # equal share of local penalties and the shared global penalty.
                shared_reward = (
                    jnp.mean(base_reward)
                    - jnp.dot(lambdas_ac, jnp.sum(ac_stack, axis=0))
                    / self.num_agents
                    / 1000.0
                    - jnp.dot(lambdas_gc, gc_stack) / 1000.0
                )
                shaped_reward = jnp.full(
                    (self.num_agents,), shared_reward, dtype=jnp.float32
                )
            else:
                # Per-agent constraints retain local credit assignment. Global
                # penalties are shared because every policy affects the network.
                shaped_reward = base_reward - (
                    ac_stack @ lambdas_ac
                    + jnp.dot(lambdas_gc, gc_stack)
                ) / 1000.0

            shaped_reward = jax.lax.stop_gradient(shaped_reward)
            next_obs_stack = stack_agent_obs(next_obs, self.agent_names)
            transition = (
                c_obs_stack,
                actions,
                log_probs,
                shaped_reward,
                values,
                dones["__all__"],
            )
            info_data = {
                "total_cost_GBP": jnp.sum(infos["original"]["agent_costs_GBP"]),
                "all_vio": all_vio,  # (n_constraints,)
            }
            return (next_obs_stack, next_state, c_rng), (transition, info_data)

        next_time_indices = episode_next_time_indices(
            num_steps=self.episode_length,
            episode_length=self.episode_length,
        )
        (final_obs_stack, _, _), (transitions, info_data) = jax.lax.scan(
            step_fn,
            (obs_stack, state, k2),
            next_time_indices,
        )

        final_critic_obs = make_critic_obs(
            final_obs_stack,
            self.policy_variant,
            self.device_type_one_hot,
        )
        if is_discrete:
            _, final_values = self.model.apply(
                params, final_obs_stack, final_critic_obs
            )
        else:
            _, final_values, _ = self.model.apply(
                params, final_obs_stack, final_critic_obs
            )

        (
            obs_traj,
            actions_traj,
            log_probs_traj,
            rewards_traj,
            values_traj,
            dones_traj,
        ) = transitions
        return (
            obs_traj,
            actions_traj,
            log_probs_traj,
            rewards_traj,
            values_traj,
            dones_traj,
            final_values,
            info_data,
        )

    def _compute_gae(self, rewards, values, dones, final_values):
        config = self.config

        def _per_agent_gae(agent_rewards, agent_values, agent_final_val):
            def _get_advantages(gae_and_next_value, t_data):
                gae, next_value = gae_and_next_value
                reward, value, done = t_data
                delta = reward + config.gamma * next_value * (1 - done) - value
                gae = delta + config.gamma * config.gae_lambda * (1 - done) * gae
                return (gae, value), gae

            _, advantages = jax.lax.scan(
                _get_advantages,
                (jnp.zeros_like(agent_final_val, dtype=jnp.float32), agent_final_val),
                (agent_rewards, agent_values, dones),
                reverse=True,
                unroll=8,
            )
            return advantages, advantages + agent_values

        return jax.vmap(_per_agent_gae, in_axes=(1, 1, 0), out_axes=(1, 1))(
            rewards, values, final_values
        )

    def _ppo_update_epochs(
        self,
        params,
        opt_state,
        rng_key,
        obs_flat,
        actions_flat,
        old_log_probs_flat,
        advantages_flat,
        targets_flat,
        old_values_flat,
    ):
        config = self.config
        is_discrete = self.action_type == "discrete"
        batch_size_total = obs_flat.shape[0]
        num_minibatches = config.num_minibatches
        minibatch_size = batch_size_total // num_minibatches

        def _loss_fn(p, obs_mb, act_mb, old_lp_mb, adv_mb, tgt_mb, old_val_mb):
            def _apply_with_critic_obs(obs):
                critic_obs = make_critic_obs(
                    obs,
                    self.policy_variant,
                    self.device_type_one_hot,
                )
                return self.model.apply(p, obs, critic_obs)

            batched_apply = jax.vmap(_apply_with_critic_obs)
            if is_discrete:
                logits, values = batched_apply(obs_mb)

                def _lp_ent(logit, action):
                    log_softmax = jax.nn.log_softmax(logit)
                    log_prob = log_softmax[action]
                    entropy = -jnp.sum(jax.nn.softmax(logit) * log_softmax)
                    return log_prob, entropy

                log_probs, entropies = jax.vmap(jax.vmap(_lp_ent))(logits, act_mb)
            else:
                action_means, values, log_stds = batched_apply(obs_mb)

                def _lp_ent(mean, log_std, action):
                    return (
                        gaussian_log_prob(action, mean, log_std),
                        gaussian_entropy(log_std),
                    )

                log_probs, entropies = jax.vmap(jax.vmap(_lp_ent))(
                    action_means, log_stds, act_mb
                )

            ratio = jnp.exp(log_probs - old_lp_mb)
            if self.policy_variant == "mappo_homo":
                adv_mean = adv_mb.mean()
                adv_std = adv_mb.std()
            else:
                adv_mean = adv_mb.mean(axis=0, keepdims=True)
                adv_std = adv_mb.std(axis=0, keepdims=True)
            adv_mb = (adv_mb - adv_mean) / (adv_std + 1e-8)

            loss_a1 = ratio * adv_mb
            loss_a2 = (
                jnp.clip(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps) * adv_mb
            )
            loss_actor = -jnp.minimum(loss_a1, loss_a2).mean()

            value_pred_clipped = old_val_mb + (values - old_val_mb).clip(
                -config.clip_eps, config.clip_eps
            )
            value_loss = (
                0.5
                * jnp.maximum(
                    jnp.square(values - tgt_mb),
                    jnp.square(value_pred_clipped - tgt_mb),
                ).mean()
            )
            entropy = entropies.mean()
            total_loss = (
                loss_actor + config.vf_coef * value_loss - config.ent_coef * entropy
            )
            return total_loss, (loss_actor, value_loss, entropy, ratio.mean())

        def _update_minibatch(carry, minibatch):
            params_inner, opt_state_inner = carry
            obs_mb, act_mb, old_lp_mb, adv_mb, tgt_mb, old_val_mb = minibatch
            (total_loss, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(
                params_inner, obs_mb, act_mb, old_lp_mb, adv_mb, tgt_mb, old_val_mb
            )
            updates, new_opt_state = self.tx.update(
                grads, opt_state_inner, params_inner
            )
            new_params = optax.apply_updates(params_inner, updates)
            return (new_params, new_opt_state), (total_loss, *aux)

        def _update_epoch(carry, epoch_rng):
            params_inner, opt_state_inner = carry
            permutation = jax.random.permutation(epoch_rng, batch_size_total)

            def _shuffle_and_split(x):
                return x[permutation][: num_minibatches * minibatch_size].reshape(
                    (num_minibatches, minibatch_size) + x.shape[1:]
                )

            minibatches = tuple(
                _shuffle_and_split(x)
                for x in (
                    obs_flat,
                    actions_flat,
                    old_log_probs_flat,
                    advantages_flat,
                    targets_flat,
                    old_values_flat,
                )
            )
            (params_inner, opt_state_inner), mb_metrics = jax.lax.scan(
                _update_minibatch, (params_inner, opt_state_inner), minibatches
            )
            return (params_inner, opt_state_inner), jax.tree_util.tree_map(
                jnp.mean, mb_metrics
            )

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

    def _collect_batch(self, params, rng_key, dual_state, episode_batch):
        batch_size = int(self.config.episodes_per_batch)
        batch_keys = jax.random.split(rng_key, batch_size)
        return jax.vmap(self._single_episode_rollout, in_axes=(None, 0, None, 0))(
            params,
            batch_keys,
            dual_state,
            episode_batch,
        )

    def _batch_gae(self, rewards, values, dones, final_values):
        return jax.vmap(self._compute_gae)(rewards, values, dones, final_values)

    def train(self):
        config = self.config

        print("Warming up JIT compilation...")
        warmup_start = time.time()
        self.rng, warmup_rng1, warmup_rng2 = jax.random.split(self.rng, 3)
        warmup_batch = self._next_episode_batch()
        warmup_rollout = self._collect_batch_jit(
            self.params, warmup_rng1, self.dual_state, warmup_batch
        )
        obs_w, act_w, lp_w, rew_w, val_w, done_w, fv_w, vio_w = warmup_rollout
        adv_w, tgt_w = self._batch_gae_jit(rew_w, val_w, done_w, fv_w)
        BT_w = config.episodes_per_batch * self.episode_length
        warmup_update_result = self._ppo_update_epochs_jit(
            self.params,
            self.opt_state,
            warmup_rng2,
            obs_w.reshape((BT_w,) + obs_w.shape[2:]),
            act_w.reshape((BT_w,) + act_w.shape[2:]),
            lp_w.reshape((BT_w,) + lp_w.shape[2:]),
            adv_w.reshape((BT_w,) + adv_w.shape[2:]),
            tgt_w.reshape((BT_w,) + tgt_w.shape[2:]),
            val_w.reshape((BT_w,) + val_w.shape[2:]),
        )
        warmup_result = self._dual_update_step_jit(
            self.dual_state,
            jnp.zeros(self.n_constraints),
        )
        jax.block_until_ready((warmup_update_result, warmup_result))
        del (
            warmup_batch,
            warmup_rollout,
            obs_w,
            act_w,
            lp_w,
            rew_w,
            val_w,
            done_w,
            fv_w,
            vio_w,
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
                        obs_traj,
                        actions_traj,
                        log_probs_traj,
                        rewards_traj,
                        values_traj,
                        dones_traj,
                        final_values,
                        info_data,
                    ) = self._collect_batch_jit(
                        self.params, collect_rng, self.dual_state, rollout_batch
                    )

                    # info_data shapes after vmap+scan: (batch, episode) or (batch, episode, C)
                    cost_traj = info_data["total_cost_GBP"]  # (batch, episode)
                    all_vio_traj = info_data[
                        "all_vio"
                    ]  # (batch, episode, n_constraints)

                    mean_cost = jnp.mean(jnp.sum(cost_traj, axis=1))
                    # Sum over episode, mean over batch, normalize by device count.
                    mean_vios = (
                        jnp.mean(jnp.sum(all_vio_traj, axis=1), axis=0)
                        / self.constraint_denoms
                    )  # (n_constraints,)

                    advantages, targets = self._batch_gae_jit(
                        rewards_traj, values_traj, dones_traj, final_values
                    )

                    BT = config.episodes_per_batch * self.episode_length
                    obs_flat = obs_traj.reshape((BT,) + obs_traj.shape[2:])
                    actions_flat = actions_traj.reshape((BT,) + actions_traj.shape[2:])
                    log_probs_flat = log_probs_traj.reshape(
                        (BT,) + log_probs_traj.shape[2:]
                    )
                    advantages_flat = advantages.reshape((BT,) + advantages.shape[2:])
                    targets_flat = targets.reshape((BT,) + targets.shape[2:])
                    old_values_flat = values_traj.reshape((BT,) + values_traj.shape[2:])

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
                        obs_flat,
                        actions_flat,
                        log_probs_flat,
                        advantages_flat,
                        targets_flat,
                        old_values_flat,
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
                        obs_traj,
                        actions_traj,
                        log_probs_traj,
                        rewards_traj,
                        values_traj,
                        dones_traj,
                        final_values,
                        info_data,
                        cost_traj,
                        all_vio_traj,
                        advantages,
                        targets,
                        obs_flat,
                        actions_flat,
                        log_probs_flat,
                        advantages_flat,
                        targets_flat,
                        old_values_flat,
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
