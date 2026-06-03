"""Grouped-agent IPPO trainer aligned with the current Python-config workflow."""

import time
from dataclasses import dataclass, field

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from flax import struct
from flax.linen.initializers import constant, orthogonal

from sageflex.envs import make_training_env
from sageflex.algorithms.config import BaseTrainingConfig
from sageflex.types import Transition

from .util import (
    actions_to_env_dict,
    gae,
    gaussian_entropy,
    gaussian_log_prob,
    sample_gaussian,
    stack_agent_obs,
)

TRAINER_NAME = "ippo"


@struct.dataclass
class IPPORolloutState:
    """State carried across IPPO updates for continuous environment rollout."""

    env_state: object
    obs_stack: jax.Array
    rng: jax.Array


@dataclass
class TrainingConfig(BaseTrainingConfig):
    """Hyperparameters for the grouped-agent IPPO trainer.

    Inherits all fields from :class:`~sageflex.algorithms.config.BaseTrainingConfig`.
    """

    algorithm: str = TRAINER_NAME
    """Trainer identifier. Always ``"ippo"``."""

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


class IPPOPolicy(nn.Module):
    """Continuous actor-critic network with one policy/value pair per agent."""

    action_dim: int
    hidden_dim: int = 16
    activation: str = "tanh"
    init_log_std: float = 0.0

    @nn.compact
    def __call__(self, x):
        activation_fn = nn.relu if self.activation == "relu" else nn.tanh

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
            nn.initializers.constant(self.init_log_std),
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
        activation_fn = nn.relu if self.activation == "relu" else nn.tanh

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


def build_policy_network(config: TrainingConfig, env):
    action_dim = int(getattr(config, "action_dim", 0) or env.action_spaces[env.agents[0]].shape[0])
    config.action_dim = action_dim
    if str(config.action_type).strip().lower() == "discrete":
        return IPPODiscretePolicy(
            action_dim=action_dim,
            action_nbins=int(config.action_nbins),
            hidden_dim=int(config.hidden_dim),
            activation=str(config.activation),
        )
    return IPPOPolicy(
        action_dim=action_dim,
        hidden_dim=int(config.hidden_dim),
        activation=str(config.activation),
        init_log_std=float(config.init_log_std),
    )


def init_policy_params(
    network: IPPOPolicy,
    config: TrainingConfig,
    env,
    key: jax.Array,
    episode_batch: dict[str, jax.Array],
):
    env.set_active_episode_batch(episode_batch)
    dummy_obs, _ = env.reset(
        key,
        episode_batch=episode_batch,
        episode_batch_idx=jnp.asarray(0, dtype=jnp.int32),
    )
    obs_dim = int(jnp.asarray(dummy_obs[env.agents[0]]).shape[-1])
    init_x = jnp.zeros((obs_dim,), dtype=jnp.float32)
    num_agents = int(getattr(config, "num_agents", 0) or env.num_agents)
    config.num_agents = num_agents
    config.obs_dim = obs_dim
    rngs = jax.random.split(key, num_agents)
    return jax.vmap(lambda rng: network.init(rng, init_x))(rngs)


def apply_policy(network: IPPOPolicy, params, obs_stack: jax.Array):
    return jax.vmap(network.apply)(params, obs_stack)


class IPPOTrainer:
    def __init__(self, config: TrainingConfig):
        self.config = config
        self._episode_batch_signature: tuple[tuple[str, tuple[int, ...]], ...] | None = None
        self.algorithm = str(config.algorithm).strip().lower()
        if self.algorithm != TRAINER_NAME:
            raise ValueError(
                f"IPPOTrainer expects algorithm={TRAINER_NAME!r}, "
                f"got {config.algorithm!r}."
            )

        if int(config.episodes_per_batch) <= 0:
            raise ValueError("config.episodes_per_batch must be set to a positive integer.")
        self._configure_episode_provider_for_training()
        self._provider_epoch = 0
        self._start_new_epoch()

        self.env = make_training_env(config, mode="train")
        self.num_agents = int(self.env.num_agents)
        self.agent_names = tuple(self.env.agents)
        self.agent_constraint_names = tuple(self.env.agent_constraint_names)
        self.global_constraint_names = tuple(self.env.global_constraint_names)
        self.all_constraint_names = (
            *self.agent_constraint_names,
            *self.global_constraint_names,
        )
        self.constraint_denoms = jnp.asarray(
            [self.env.agent_constraint_denoms[name] for name in self.agent_constraint_names]
            + [1.0] * len(self.global_constraint_names),
            dtype=jnp.float32,
        )
        self.agent_constraint_coeffs = jnp.asarray(
            [config.constraint_coeffs.get(name, 0.0) for name in self.agent_constraint_names],
            dtype=jnp.float32,
        )
        self.global_constraint_coeffs = jnp.asarray(
            [config.constraint_coeffs.get(name, 0.0) for name in self.global_constraint_names],
            dtype=jnp.float32,
        )

        init_batch = self._next_episode_batch_with_epoch_rollover()
        self.env.set_active_episode_batch(init_batch)
        dummy_obs, _ = self.env.reset(
            jax.random.PRNGKey(config.seed),
            episode_batch=init_batch,
            episode_batch_idx=jnp.asarray(0, dtype=jnp.int32),
        )
        self.agent_obs_dims = tuple(
            int(jnp.asarray(dummy_obs[name]).shape[-1]) for name in self.agent_names
        )
        self.agent_action_dims = tuple(
            int(self.env.action_spaces[name].shape[0]) for name in self.agent_names
        )
        if len(set(self.agent_obs_dims)) != 1 or len(set(self.agent_action_dims)) != 1:
            raise ValueError("IPPOTrainer requires all agents to share the same obs/action dims.")

        self.config.num_agents = self.num_agents
        self.config.obs_dim = self.agent_obs_dims[0]
        self.config.action_dim = self.agent_action_dims[0]

        self.is_discrete = str(config.action_type).strip().lower() == "discrete"
        self.network = build_policy_network(self.config, self.env)
        self.rng = jax.random.PRNGKey(config.seed)
        self.rng, init_rng = jax.random.split(self.rng)
        self.params = init_policy_params(
            self.network,
            self.config,
            self.env,
            init_rng,
            init_batch,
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
        self.opt_state = self.tx.init(self.params)

        self._collect_trajectories_jit = jax.jit(self._collect_trajectories)
        self._compute_advantages_jit = jax.jit(self._compute_advantages)
        self._prepare_agent_batches_jit = jax.jit(self._prepare_agent_batches)
        self._update_epochs_jit = jax.jit(self._update_epochs)
        self._init_rollout_state_jit = jax.jit(self._init_rollout_state)

    def _configure_episode_provider_for_training(self) -> None:
        provider = self.config.episode_provider
        provider.episodes_per_batch = int(self.config.episodes_per_batch)
        if hasattr(provider, "configure_splits"):
            provider.configure_splits(
                test_prop=float(self.config.test_prop),
                validation_prop=float(getattr(self.config, "validation_prop", 0.0)),
            )
        provider.set_split("train")

    def _start_new_epoch(self):
        iter(self.config.episode_provider)
        self._provider_epoch += 1

    def _next_episode_batch(self):
        return next(self.config.episode_provider)

    def _next_episode_batch_with_epoch_rollover(self):
        try:
            batch = self._next_episode_batch()
        except StopIteration:
            self._start_new_epoch()
            batch = self._next_episode_batch()
        return self._prepare_episode_batch_for_jax(batch)

    def _prepare_episode_batch_for_jax(
        self, episode_batch: dict[str, jax.Array]
    ) -> dict[str, jax.Array]:
        required_keys = ("import_price", "export_price", "demand", "solar", "temperature")
        missing = [k for k in required_keys if k not in episode_batch]
        if missing:
            raise KeyError(f"Episode batch missing required signals: {missing}")

        prepared: dict[str, jax.Array] = {}
        signature_items: list[tuple[str, tuple[int, ...]]] = []
        for key in required_keys:
            arr = jnp.asarray(episode_batch[key], dtype=jnp.float32)
            if arr.ndim != 3:
                raise ValueError(
                    f"Episode batch signal [{key}] must have shape (B, D, T), got rank={arr.ndim}."
                )
            prepared[key] = arr
            signature_items.append((key, tuple(int(x) for x in arr.shape)))

        batch_size = int(prepared["demand"].shape[0])
        num_devices = int(prepared["demand"].shape[1])
        episode_length = int(prepared["demand"].shape[2])
        if batch_size <= 0:
            raise ValueError("Episode batch must contain at least one episode.")
        if num_devices <= 0:
            raise ValueError("Episode batch must contain at least one device.")
        if episode_length != int(self.env.episode_length):
            raise ValueError(
                f"Episode batch length mismatch: got {episode_length}, expected {self.env.episode_length}."
            )

        for key in required_keys:
            if tuple(int(x) for x in prepared[key].shape) != (batch_size, num_devices, episode_length):
                raise ValueError(
                    f"Episode batch signal [{key}] shape mismatch: got {prepared[key].shape}, "
                    f"expected {(batch_size, num_devices, episode_length)}."
                )

        signature = tuple(signature_items)
        if self._episode_batch_signature is None:
            self._episode_batch_signature = signature
        elif signature != self._episode_batch_signature:
            raise ValueError(
                "Episode batch shape signature changed across iterations. "
                f"Expected {self._episode_batch_signature}, got {signature}."
            )
        return prepared

    def _sample_actions(self, policy_out, rng: jax.Array):
        if self.is_discrete:
            logits, _ = policy_out  # (num_agents, num_envs, action_dim, action_nbins)
            na, ne, ad, nb = logits.shape
            flat_keys = jax.random.split(rng, na * ne * ad).reshape(na, ne, ad, 2)
            flat_logits = logits.reshape(na * ne * ad, nb)
            flat_keys_2d = flat_keys.reshape(na * ne * ad, 2)
            flat_actions = jax.vmap(
                lambda l, k: jax.random.categorical(k, l)
            )(flat_logits, flat_keys_2d)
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

        if self.is_discrete:
            logits = policy_out[0]  # (mb, action_dim, action_nbins)
            log_sm = jax.nn.log_softmax(logits, axis=-1)
            actions_idx = traj_batch.action.astype(jnp.int32)  # (mb, action_dim)
            log_prob_per_dim = jnp.take_along_axis(
                log_sm, actions_idx[..., None], axis=-1
            ).squeeze(-1)
            log_probs = log_prob_per_dim.sum(axis=-1)  # (mb,)
            entropy = -(jax.nn.softmax(logits, axis=-1) * log_sm).sum(axis=-1).sum(axis=-1).mean()
        else:
            action_means, _, log_stds = policy_out
            log_probs = gaussian_log_prob(traj_batch.action, action_means, log_stds)
            entropy = gaussian_entropy(log_stds).mean()

        value_pred_clipped = traj_batch.value + (values - traj_batch.value).clip(
            -self.config.clip_eps,
            self.config.clip_eps,
        )
        value_loss = 0.5 * jnp.maximum(
            jnp.square(values - targets),
            jnp.square(value_pred_clipped - targets),
        ).mean()

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        ratio = jnp.exp(log_probs - traj_batch.log_prob)
        loss_actor_1 = ratio * advantages
        loss_actor_2 = jnp.clip(
            ratio,
            1.0 - self.config.clip_eps,
            1.0 + self.config.clip_eps,
        ) * advantages
        actor_loss = -jnp.minimum(loss_actor_1, loss_actor_2).mean()

        total_loss = (
            actor_loss
            + self.config.vf_coef * value_loss
            - self.config.ent_coef * entropy
        )
        return total_loss, {
            "actor_loss": actor_loss,
            "critic_loss": value_loss,
            "entropy": entropy,
            "ratio": ratio.mean(),
        }

    def _init_rollout_state(
        self, rng: jax.Array, episode_batch: dict[str, jax.Array]
    ) -> IPPORolloutState:
        rng, reset_rng = jax.random.split(rng)
        batch_size = int(self.config.episodes_per_batch)
        reset_keys = jax.random.split(reset_rng, batch_size)
        row_idx = (
            jnp.arange(batch_size, dtype=jnp.int32)
            % episode_batch["demand"].shape[0]
        )
        obs_dict, env_state = jax.vmap(
            lambda k, i: self.env.reset(
                k, episode_batch=episode_batch, episode_batch_idx=i
            )
        )(reset_keys, row_idx)
        obs_stack = stack_agent_obs(obs_dict, self.agent_names)
        return IPPORolloutState(
            env_state=env_state,
            obs_stack=obs_stack,
            rng=rng,
        )

    def _collect_trajectories(self, params, rollout_state: IPPORolloutState):

        def step_fn(carry, _):
            curr_rollout_state = carry
            next_rng, sample_rng, step_rng = jax.random.split(curr_rollout_state.rng, 3)

            policy_out = apply_policy(
                self.network,
                params,
                curr_rollout_state.obs_stack,
            )
            values = policy_out[1]
            actions, log_probs = self._sample_actions(policy_out, sample_rng)
            env_actions = actions_to_env_dict(self.agent_names, actions)

            step_keys = jax.random.split(step_rng, int(self.config.episodes_per_batch))
            next_obs_dict, next_env_state, rewards, dones, infos = jax.vmap(self.env.step)(
                step_keys,
                curr_rollout_state.env_state,
                env_actions,
            )
            del rewards

            next_obs_stack = stack_agent_obs(next_obs_dict, self.agent_names)
            normalised_infos = infos["normalised"]
            agent_costs = jnp.asarray(
                normalised_infos["agent_costs"],
                dtype=jnp.float32,
            )
            local_lag = agent_costs

            if self.agent_constraint_names:
                agent_constraints = jnp.stack(
                    [
                        jnp.asarray(
                            normalised_infos["agent_constraints"][name],
                            dtype=jnp.float32,
                        )
                        for name in self.agent_constraint_names
                    ],
                    axis=-1,
                )
                local_lag = local_lag + jnp.tensordot(
                    agent_constraints,
                    self.agent_constraint_coeffs,
                    axes=([-1], [0]),
                )

            if self.global_constraint_names:
                global_constraints = jnp.stack(
                    [
                        jnp.asarray(
                            normalised_infos["global_constraints"][name],
                            dtype=jnp.float32,
                        )
                        for name in self.global_constraint_names
                    ],
                    axis=-1,
                )
                global_penalty = global_constraints @ self.global_constraint_coeffs
                local_lag = local_lag + global_penalty[:, None]

            reward_stack = -jnp.swapaxes(
                jax.lax.stop_gradient(local_lag),
                0,
                1,
            ) / 1000.0
            done_env = jnp.asarray(dones["__all__"], dtype=jnp.float32)
            done_stack = jnp.broadcast_to(done_env, reward_stack.shape)
            step_cost = jnp.sum(
                jnp.asarray(infos["original"]["agent_costs_GBP"], dtype=jnp.float32),
                axis=-1,
            )
            all_vio_parts = []
            if self.agent_constraint_names:
                all_vio_parts.append(jnp.sum(agent_constraints, axis=1))
            if self.global_constraint_names:
                all_vio_parts.append(global_constraints)
            all_vio = (
                jnp.concatenate(all_vio_parts, axis=-1)
                if all_vio_parts
                else jnp.zeros((int(self.config.episodes_per_batch), 0), dtype=jnp.float32)
            )

            transition = Transition(
                done=done_stack,
                action=actions,
                value=values,
                reward=reward_stack,
                log_prob=log_probs,
                obs=curr_rollout_state.obs_stack,
                info={
                    "cost": step_cost,
                    "all_vio": all_vio,
                },
            )
            next_rollout_state = curr_rollout_state.replace(
                env_state=next_env_state,
                obs_stack=next_obs_stack,
                rng=next_rng,
            )
            return next_rollout_state, transition

        final_rollout_state, traj_batch = jax.lax.scan(
            step_fn,
            rollout_state,
            None,
            length=self.config.num_envstep_per_update,
        )

        final_values = apply_policy(self.network, params, final_rollout_state.obs_stack)[1]
        return final_rollout_state, traj_batch, final_values

    def _compute_advantages(self, traj_batch: Transition, final_values: jax.Array):
        gamma = jnp.asarray(self.config.gamma, dtype=jnp.float32)
        lam = jnp.asarray(self.config.gae_lambda, dtype=jnp.float32)
        return gae(traj_batch, final_values, gamma, lam)

    def _prepare_agent_batches(self, traj_batch: Transition, advantages, targets):
        return (
            Transition(
                done=_flatten_time_env(traj_batch.done),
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

    def _update_epoch(self, params, opt_state, rng: jax.Array, agent_batch, agent_adv, agent_tgt):
        per_agent_batch_size = agent_batch.done.shape[1]
        if per_agent_batch_size % self.config.num_minibatches != 0:
            raise ValueError(
                "num_envstep_per_update * num_envs must be divisible by num_minibatches."
            )
        per_agent_mb_size = per_agent_batch_size // self.config.num_minibatches
        agent_rngs = jax.random.split(rng, self.num_agents)

        def _shuffle_agent(agent_rng, traj_i, adv_i, tgt_i):
            permutation = jax.random.permutation(agent_rng, per_agent_batch_size)
            return (
                jax.tree.map(lambda x: jnp.take(x, permutation, axis=0), traj_i),
                jnp.take(adv_i, permutation, axis=0),
                jnp.take(tgt_i, permutation, axis=0),
            )

        shuffled_traj, shuffled_adv, shuffled_tgt = jax.vmap(_shuffle_agent)(
            agent_rngs,
            agent_batch,
            agent_adv,
            agent_tgt,
        )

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

        def _update_minibatch(carry, mb_data):
            params_inner, opt_state_inner = carry
            traj_mb, adv_mb, tgt_mb = mb_data
            grad_fn = jax.vmap(jax.value_and_grad(self._loss_fn, has_aux=True))
            (total_loss, aux_metrics), grads = grad_fn(
                params_inner,
                traj_mb,
                adv_mb,
                tgt_mb,
            )
            updates, new_opt_state = self.tx.update(grads, opt_state_inner, params_inner)
            new_params = optax.apply_updates(params_inner, updates)
            metrics = {
                "total_loss": total_loss.mean(),
                "actor_loss": aux_metrics["actor_loss"].mean(),
                "critic_loss": aux_metrics["critic_loss"].mean(),
                "entropy": aux_metrics["entropy"].mean(),
                "ratio": aux_metrics["ratio"].mean(),
            }
            return (new_params, new_opt_state), metrics

        (params_out, opt_state_out), mb_metrics = jax.lax.scan(
            _update_minibatch,
            (params, opt_state),
            (mb_traj, mb_adv, mb_tgt),
        )
        return params_out, opt_state_out, jax.tree.map(jnp.mean, mb_metrics)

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

    def train(self):
        history = {
            "cost": [],
            "actor_loss": [],
            "critic_loss": [],
            "entropy": [],
            "ratio": [],
        }
        for name in self.all_constraint_names:
            history[f"vio_{name}"] = []

        print("Warming up JIT compilation...")
        warmup_start = time.time()
        self.rng, warmup_rollout_rng, warmup_update_rng = jax.random.split(self.rng, 3)
        warmup_batch = self._next_episode_batch_with_epoch_rollover()
        self.env.set_active_episode_batch(warmup_batch)
        warmup_rollout_state = self._init_rollout_state_jit(
            warmup_rollout_rng, warmup_batch
        )
        warmup_rollout_state, warmup_traj, warmup_final_values = self._collect_trajectories_jit(
            self.params,
            warmup_rollout_state,
        )
        warmup_adv, warmup_tgt = self._compute_advantages_jit(
            warmup_traj,
            warmup_final_values,
        )
        warmup_agent_batch, warmup_agent_adv, warmup_agent_tgt = self._prepare_agent_batches_jit(
            warmup_traj,
            warmup_adv,
            warmup_tgt,
        )
        _, _, warmup_metrics = self._update_epochs_jit(
            self.params,
            self.opt_state,
            warmup_update_rng,
            warmup_agent_batch,
            warmup_agent_adv,
            warmup_agent_tgt,
        )
        jax.block_until_ready(warmup_metrics)
        print(f"JIT compilation: {time.time() - warmup_start:.2f}s")

        print("Starting IPPO Training:")
        print(f"  Network: {self.config.network_name}")
        print(f"  Action Type: {self.config.action_type}")
        print(f"  Agents: {self.num_agents}")
        print(f"  Episodes Per Batch: {self.config.episodes_per_batch}")
        print(f"  Env Steps Per Update: {self.config.num_envstep_per_update}")
        print(f"  PPO Epochs: {self.config.ppo_epochs}")
        print(f"  Num Primal Steps: {self.config.num_primal_steps}")

        training_start = time.time()
        self.rng, rollout_init_rng = jax.random.split(self.rng)
        rollout_batch = self._next_episode_batch_with_epoch_rollover()
        self.env.set_active_episode_batch(rollout_batch)
        rollout_state = self._init_rollout_state_jit(rollout_init_rng, rollout_batch)
        try:
            for update_idx in range(int(self.config.num_primal_steps)):
                rollout_batch = self._next_episode_batch_with_epoch_rollover()
                self.env.set_active_episode_batch(rollout_batch)
                self.rng, reset_rng = jax.random.split(self.rng)
                rollout_state = self._init_rollout_state_jit(reset_rng, rollout_batch)
                self.rng, update_rng = jax.random.split(self.rng)
                rollout_state, traj_batch, final_values = self._collect_trajectories_jit(
                    self.params,
                    rollout_state,
                )
                advantages, targets = self._compute_advantages_jit(
                    traj_batch,
                    final_values,
                )
                agent_batch, agent_adv, agent_tgt = self._prepare_agent_batches_jit(
                    traj_batch,
                    advantages,
                    targets,
                )
                self.params, self.opt_state, metrics = self._update_epochs_jit(
                    self.params,
                    self.opt_state,
                    update_rng,
                    agent_batch,
                    agent_adv,
                    agent_tgt,
                )

                mean_cost = jnp.mean(jnp.sum(traj_batch.info["cost"], axis=0))
                mean_vios = jnp.mean(
                    jnp.sum(traj_batch.info["all_vio"], axis=0),
                    axis=0,
                )
                if self.all_constraint_names:
                    mean_vios = mean_vios / self.constraint_denoms
                history["cost"].append(mean_cost)
                history["actor_loss"].append(metrics["actor_loss"])
                history["critic_loss"].append(metrics["critic_loss"])
                history["entropy"].append(metrics["entropy"])
                history["ratio"].append(metrics["ratio"])
                for idx, name in enumerate(self.all_constraint_names):
                    history[f"vio_{name}"].append(mean_vios[idx])

                if (update_idx + 1) % int(self.config.print_every) == 0:
                    if self.all_constraint_names:
                        vio_str = " | ".join(
                            f"{name}={float(mean_vios[idx]):.4f}"
                            for idx, name in enumerate(self.all_constraint_names)
                        )
                    else:
                        vio_str = ""
                    print(
                        f"  Update {update_idx + 1}/{self.config.num_primal_steps} | "
                        f"Cost: {float(mean_cost):.4f} | "
                        f"{vio_str} | "
                        f"Loss: {float(metrics['total_loss']):.4f} | "
                        f"Actor: {float(metrics['actor_loss']):.4f} | "
                        f"Critic: {float(metrics['critic_loss']):.4f} | "
                        f"Entropy: {float(metrics['entropy']):.4f}"
                    )
        except KeyboardInterrupt:
            print("\nTraining interrupted. Returning current params.")

        jax.tree_util.tree_leaves(self.params)[0].block_until_ready()
        print(f"Training time (excl. JIT): {time.time() - training_start:.2f}s")
        return self.params, history
