"""Primal-Dual MARL: IPPO / MAPPO-homo / MAPPO-het with dual ascent constraint handling."""

import time
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import optax
import flax.linen as nn
from flax import struct
from flax.linen.initializers import constant, orthogonal

from sageflex.envs.distnet_env import DistNetEnv

DEVICE_TYPES = ("battery", "heat_pump", "gen")


@dataclass
class TrainingConfig:
    """All hyperparameters for IPPO/MAPPO training with dual ascent."""

    algorithm: str = "mappo_het"
    num_agents: int = 10
    network_name: str = "ieee13"
    action_type: str = "continuous"
    action_nbins: int = 5
    seed: int = 42
    learning_rate: float = 5e-4
    batch_size: int = 500
    num_dual_iterations: int = 40
    primal_steps_per_dual: int = 30
    ppo_epochs: int = 80
    num_minibatches: int = 1
    print_every: int = 5
    data_size: int = 396
    test_prop: float = 31 / 396
    algorithm_dir: str = "rl"

    lambda_voltage_init: float = 0.0
    lambda_soc_init: float = 0.0
    lambda_soc_end_init: float = 0.0
    lambda_heat_pump_init: float = 0.0
    lambda_heat_pump_end_init: float = 0.0
    lambda_gen_init: float = 0.0
    lr_voltage: float = 0.0
    lr_soc: float = 150.0
    lr_soc_end: float = 150.0
    lr_heat_pump: float = 150.0
    lr_heat_pump_end: float = 150.0
    lr_gen: float = 150.0

    gamma: float = 0.9999
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 0.005
    vf_coef: float = 0.25
    max_grad_norm: float = 0.5
    init_log_std: float = 0.0

    agent_configs: object = None


# ==============================================================================
# Helper functions
# ==============================================================================

def stack_agent_obs(obs_dict, agent_names):
    return jnp.stack([jnp.asarray(obs_dict[name], dtype=jnp.float32) for name in agent_names])


def actions_to_env_dict(agent_names, actions):
    return {name: actions[i] for i, name in enumerate(agent_names)}


def make_critic_obs(obs_stack, algorithm, device_type_one_hot=None):
    if algorithm == "ippo":
        return obs_stack
    elif algorithm == "mappo_homo":
        return obs_stack.flatten()
    else:  # mappo_het
        N = obs_stack.shape[0]
        global_obs = obs_stack.flatten()
        global_tiled = jnp.tile(global_obs, (N, 1))
        parts = [global_tiled, obs_stack]
        if device_type_one_hot is not None:
            parts.append(device_type_one_hot)
        return jnp.concatenate(parts, axis=-1)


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
    return jax.nn.one_hot(type_ids, len(label_order), dtype=jnp.float32), tuple(label_order)


# ==============================================================================
# Network architecture
# ==============================================================================

class Actor(nn.Module):
    action_dim: int = 1
    action_type: str = "continuous"
    init_log_std: float = 0.0

    @nn.compact
    def __call__(self, obs):
        a = nn.Dense(16, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0),
                     dtype=jnp.float32, param_dtype=jnp.float32)(obs)
        a = nn.tanh(a)
        a = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0),
                     dtype=jnp.float32, param_dtype=jnp.float32)(a)
        if self.action_type == "continuous":
            log_std = self.param("log_std", nn.initializers.constant(self.init_log_std),
                                 (self.action_dim,), jnp.float32)
            return a, log_std
        return a


class Critic(nn.Module):
    @nn.compact
    def __call__(self, obs):
        c = nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0),
                     dtype=jnp.float32, param_dtype=jnp.float32)(obs)
        c = nn.tanh(c)
        c = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0),
                     dtype=jnp.float32, param_dtype=jnp.float32)(c)
        return jnp.squeeze(c, axis=-1)


class MARLPolicy(nn.Module):
    num_agents: int
    action_dim: int = 1
    action_type: str = "continuous"
    init_log_std: float = 0.0
    algorithm: str = "ippo"

    @nn.compact
    def __call__(self, actor_obs_stack, critic_obs):
        VmappedActor = nn.vmap(
            Actor,
            variable_axes={"params": 0},
            split_rngs={"params": True},
            in_axes=0,
            out_axes=0,
            axis_size=self.num_agents,
        )(action_dim=self.action_dim, action_type=self.action_type,
          init_log_std=self.init_log_std)
        actor_out = VmappedActor(actor_obs_stack)

        if self.algorithm == "mappo_homo":
            value_global = Critic()(critic_obs)
            values = jnp.full((self.num_agents,), value_global)
        elif self.algorithm == "mappo_het":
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
# Dual variables
# ==============================================================================

@struct.dataclass
class DualState:
    lambda_voltage: jnp.ndarray
    lambda_battery_t: jnp.ndarray
    lambda_battery_end: jnp.ndarray
    lambda_heat_pump_t: jnp.ndarray
    lambda_heat_pump_end: jnp.ndarray
    lambda_gen: jnp.ndarray

    lr_voltage: float = 0.0
    lr_battery_t: float = 150.0
    lr_battery_end: float = 150.0
    lr_heat_pump_t: float = 150.0
    lr_heat_pump_end: float = 150.0
    lr_gen: float = 150.0


# ==============================================================================
# Trainer
# ==============================================================================

class MARLTrainer:
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.algorithm = config.algorithm
        self.action_type = config.action_type
        self.action_nbins = config.action_nbins
        self.num_agents = int(config.num_agents)

        self.env = DistNetEnv(
            agent_configs=config.agent_configs,
            mode="train",
            network_name=config.network_name,
            data_size=config.data_size,
            test_prop=config.test_prop,
            action_type=config.action_type,
        )
        self.num_agents = int(self.env.num_agents)
        self.agent_names = tuple(self.env.agents)
        self.episode_length = self.env.episode_length
        self.agent_action_dims = tuple(int(self.env.action_spaces[a].shape[0]) for a in self.agent_names)

        dummy_obs, _ = self.env.reset(jax.random.PRNGKey(config.seed))
        self.agent_obs_dims = tuple(int(jnp.asarray(dummy_obs[n]).shape[0]) for n in self.agent_names)

        if len(set(self.agent_action_dims)) != 1 or len(set(self.agent_obs_dims)) != 1:
            raise ValueError("All agents must share the same obs and action dims.")

        self.agent_type_signatures = tuple(self.env.agent_types_list)
        self.device_type_one_hot, _ = build_type_signature_one_hot(self.agent_type_signatures)

        self.bat_mask = jnp.asarray(
            [1.0 if "battery" in dt else 0.0 for dt in self.env.agent_device_types], dtype=jnp.float32)
        self.hp_mask = jnp.asarray(
            [1.0 if "heat_pump" in dt else 0.0 for dt in self.env.agent_device_types], dtype=jnp.float32)
        self.gen_mask = jnp.asarray(
            [1.0 if "gen" in dt else 0.0 for dt in self.env.agent_device_types], dtype=jnp.float32)

        if config.action_type == "discrete":
            action_dim = config.action_nbins
        else:
            action_dim = self.agent_action_dims[0]

        self.model = MARLPolicy(
            num_agents=self.num_agents,
            action_dim=action_dim,
            action_type=config.action_type,
            init_log_std=config.init_log_std,
            algorithm=config.algorithm,
        )

        self.rng = jax.random.PRNGKey(config.seed)
        dummy_obs_stack = stack_agent_obs(dummy_obs, self.agent_names)
        dummy_critic_obs = make_critic_obs(dummy_obs_stack, self.algorithm, self.device_type_one_hot)
        self.rng, init_rng = jax.random.split(self.rng)
        self.params = self.model.init(init_rng, dummy_obs_stack, dummy_critic_obs)

        self.tx = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm),
            optax.adam(config.learning_rate, eps=1e-5),
        )
        self.opt_state = self.tx.init(self.params)

        self.dual_state = DualState(
            lambda_voltage=jnp.array(config.lambda_voltage_init),
            lambda_battery_t=jnp.array(config.lambda_soc_init),
            lambda_battery_end=jnp.array(config.lambda_soc_end_init),
            lambda_heat_pump_t=jnp.array(config.lambda_heat_pump_init),
            lambda_heat_pump_end=jnp.array(config.lambda_heat_pump_end_init),
            lambda_gen=jnp.array(config.lambda_gen_init),
            lr_voltage=config.lr_voltage,
            lr_battery_t=config.lr_soc,
            lr_battery_end=config.lr_soc_end,
            lr_heat_pump_t=config.lr_heat_pump,
            lr_heat_pump_end=config.lr_heat_pump_end,
            lr_gen=config.lr_gen,
        )

        self._collect_batch_jit = jax.jit(self._collect_batch)
        self._batch_gae_jit = jax.jit(self._batch_gae)
        self._ppo_update_epochs_jit = jax.jit(self._ppo_update_epochs)
        self._dual_update_step_jit = jax.jit(self._dual_update_step)

    def _single_episode_rollout(self, params, rng_key, dual_state):
        config = self.config
        is_discrete = self.action_type == "discrete"
        k1, k2 = jax.random.split(rng_key)
        obs, state = self.env.reset(k1)
        obs_stack = stack_agent_obs(obs, self.agent_names)

        def step_fn(carry, _):
            c_obs_stack, c_state, c_rng = carry
            c_rng, sample_rng, step_rng = jax.random.split(c_rng, 3)
            critic_obs = make_critic_obs(c_obs_stack, self.algorithm, self.device_type_one_hot)

            if is_discrete:
                logits, values = self.model.apply(params, c_obs_stack, critic_obs)
                agent_rngs = jax.random.split(sample_rng, self.num_agents)

                def sample_categorical(logit, rng):
                    action = jax.random.categorical(rng, logit)
                    log_prob = jax.nn.log_softmax(logit)[action]
                    return action, log_prob

                actions, log_probs = jax.vmap(sample_categorical)(logits, agent_rngs)
            else:
                action_means, values, log_stds = self.model.apply(params, c_obs_stack, critic_obs)
                agent_rngs = jax.random.split(sample_rng, self.num_agents)

                def sample_gaussian(mean, log_std, rng):
                    std = jnp.exp(log_std)
                    action = mean + std * jax.random.normal(rng, mean.shape)
                    log_prob = -0.5 * jnp.sum(((action - mean) / std) ** 2 + jnp.log(2 * jnp.pi) + 2 * log_std)
                    return action, log_prob

                actions, log_probs = jax.vmap(sample_gaussian)(action_means, log_stds, agent_rngs)

            actions_dict = actions_to_env_dict(self.agent_names, actions)
            next_obs, next_state, _, dones, infos = self.env.step_env(step_rng, c_state, actions_dict)

            if self.algorithm == "mappo_homo":
                lagrangian_cost = (
                    infos["raw_cost_scaled"]
                    + dual_state.lambda_voltage * infos["raw_voltage_vio"] * self.num_agents
                    + dual_state.lambda_battery_t * infos["raw_soc_vio_battery"] * self.env.n_bat
                    + dual_state.lambda_battery_end * infos["raw_end_soc_vio_battery"] * self.env.n_bat
                    + dual_state.lambda_heat_pump_t * infos["raw_temp_vio_heat_pump"] * self.env.n_hp
                    + dual_state.lambda_heat_pump_end * infos["raw_end_temp_vio_heat_pump"] * self.env.n_hp
                    + dual_state.lambda_gen * infos["raw_ramp_vio_gen"] * self.env.n_gen
                )
                shaped_reward = jnp.full((self.num_agents,), -lagrangian_cost / self.num_agents, dtype=jnp.float32)
            else:
                local_lagrangian = (
                    infos["agent_raw_cost_scaled"]
                    + dual_state.lambda_battery_t * (infos["agent_raw_soc_vio"] * self.bat_mask)
                    + dual_state.lambda_battery_end * (infos["agent_raw_end_soc_vio"] * self.bat_mask)
                    + dual_state.lambda_heat_pump_t * (infos["agent_raw_temp_vio"] * self.hp_mask)
                    + dual_state.lambda_heat_pump_end * (infos["agent_raw_end_temp_vio"] * self.hp_mask)
                    + dual_state.lambda_gen * (infos["agent_raw_ramp_vio"] * self.gen_mask)
                )
                shaped_reward = -(local_lagrangian + dual_state.lambda_voltage * infos["raw_voltage_vio"])

            shaped_reward = jax.lax.stop_gradient(shaped_reward) / 1000.0
            next_obs_stack = stack_agent_obs(next_obs, self.agent_names)
            transition = (c_obs_stack, actions, log_probs, shaped_reward, values, dones["__all__"])
            info_data = (
                infos["raw_cost"],
                infos["raw_voltage_vio"],
                infos["raw_soc_vio_battery"],
                infos["raw_end_soc_vio_battery"],
                infos["raw_temp_vio_heat_pump"],
                infos["raw_end_temp_vio_heat_pump"],
                infos["raw_ramp_vio_gen"],
            )
            return (next_obs_stack, next_state, c_rng), (transition, info_data)

        (final_obs_stack, _, _), (transitions, info_data) = jax.lax.scan(
            step_fn, (obs_stack, state, k2), None, length=self.episode_length,
        )

        final_critic_obs = make_critic_obs(final_obs_stack, self.algorithm, self.device_type_one_hot)
        if is_discrete:
            _, final_values = self.model.apply(params, final_obs_stack, final_critic_obs)
        else:
            _, final_values, _ = self.model.apply(params, final_obs_stack, final_critic_obs)

        obs_traj, actions_traj, log_probs_traj, rewards_traj, values_traj, dones_traj = transitions
        return obs_traj, actions_traj, log_probs_traj, rewards_traj, values_traj, dones_traj, final_values, info_data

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

        return jax.vmap(_per_agent_gae, in_axes=(1, 1, 0), out_axes=(1, 1))(rewards, values, final_values)

    def _ppo_update_epochs(self, params, opt_state, rng_key,
                           obs_flat, actions_flat, old_log_probs_flat,
                           advantages_flat, targets_flat, old_values_flat):
        config = self.config
        is_discrete = self.action_type == "discrete"
        batch_size_total = obs_flat.shape[0]
        num_minibatches = config.num_minibatches
        minibatch_size = batch_size_total // num_minibatches

        def _loss_fn(p, obs_mb, act_mb, old_lp_mb, adv_mb, tgt_mb, old_val_mb):
            def _apply_with_critic_obs(obs):
                critic_obs = make_critic_obs(obs, self.algorithm, self.device_type_one_hot)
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
                    std = jnp.exp(log_std)
                    log_prob = -0.5 * jnp.sum(((action - mean) / std) ** 2 + jnp.log(2 * jnp.pi) + 2 * log_std)
                    entropy = jnp.sum(log_std + 0.5 * jnp.log(2 * jnp.pi * jnp.e))
                    return log_prob, entropy

                log_probs, entropies = jax.vmap(jax.vmap(_lp_ent))(action_means, log_stds, act_mb)

            ratio = jnp.exp(log_probs - old_lp_mb)
            if self.algorithm == "mappo_homo":
                adv_mean = adv_mb.mean()
                adv_std = adv_mb.std()
            else:
                adv_mean = adv_mb.mean(axis=0, keepdims=True)
                adv_std = adv_mb.std(axis=0, keepdims=True)
            adv_mb = (adv_mb - adv_mean) / (adv_std + 1e-8)

            loss_a1 = ratio * adv_mb
            loss_a2 = jnp.clip(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps) * adv_mb
            loss_actor = -jnp.minimum(loss_a1, loss_a2).mean()

            value_pred_clipped = old_val_mb + (values - old_val_mb).clip(-config.clip_eps, config.clip_eps)
            value_loss = 0.5 * jnp.maximum(
                jnp.square(values - tgt_mb),
                jnp.square(value_pred_clipped - tgt_mb),
            ).mean()
            entropy = entropies.mean()
            total_loss = loss_actor + config.vf_coef * value_loss - config.ent_coef * entropy
            return total_loss, (loss_actor, value_loss, entropy, ratio.mean())

        def _update_minibatch(carry, minibatch):
            params_inner, opt_state_inner = carry
            obs_mb, act_mb, old_lp_mb, adv_mb, tgt_mb, old_val_mb = minibatch
            (total_loss, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(
                params_inner, obs_mb, act_mb, old_lp_mb, adv_mb, tgt_mb, old_val_mb
            )
            updates, new_opt_state = self.tx.update(grads, opt_state_inner, params_inner)
            new_params = optax.apply_updates(params_inner, updates)
            return (new_params, new_opt_state), (total_loss, *aux)

        def _update_epoch(carry, epoch_rng):
            params_inner, opt_state_inner = carry
            permutation = jax.random.permutation(epoch_rng, batch_size_total)

            def _shuffle_and_split(x):
                return x[permutation][: num_minibatches * minibatch_size].reshape(
                    (num_minibatches, minibatch_size) + x.shape[1:]
                )

            minibatches = tuple(_shuffle_and_split(x) for x in (
                obs_flat, actions_flat, old_log_probs_flat,
                advantages_flat, targets_flat, old_values_flat,
            ))
            (params_inner, opt_state_inner), mb_metrics = jax.lax.scan(
                _update_minibatch, (params_inner, opt_state_inner), minibatches
            )
            return (params_inner, opt_state_inner), jax.tree_util.tree_map(jnp.mean, mb_metrics)

        epoch_rngs = jax.random.split(rng_key, config.ppo_epochs)
        (final_params, final_opt_state), epoch_metrics = jax.lax.scan(
            _update_epoch, (params, opt_state), epoch_rngs
        )
        last = jax.tree_util.tree_map(lambda x: x[-1], epoch_metrics)
        total_loss, actor_loss, critic_loss, entropy, ratio = last
        return final_params, final_opt_state, total_loss, actor_loss, critic_loss, entropy, ratio

    def _dual_update_step(self, dual_state, mean_v_vio, mean_bat_s_vio, mean_bat_e_vio,
                          mean_hp_t_vio, mean_hp_e_vio, mean_gen_vio):
        return dual_state.replace(
            lambda_voltage=jnp.maximum(0.0, dual_state.lambda_voltage + dual_state.lr_voltage * mean_v_vio),
            lambda_battery_t=jnp.maximum(0.0, dual_state.lambda_battery_t + dual_state.lr_battery_t * mean_bat_s_vio),
            lambda_battery_end=jnp.maximum(0.0, dual_state.lambda_battery_end + dual_state.lr_battery_end * mean_bat_e_vio),
            lambda_heat_pump_t=jnp.maximum(0.0, dual_state.lambda_heat_pump_t + dual_state.lr_heat_pump_t * mean_hp_t_vio),
            lambda_heat_pump_end=jnp.maximum(0.0, dual_state.lambda_heat_pump_end + dual_state.lr_heat_pump_end * mean_hp_e_vio),
            lambda_gen=jnp.maximum(0.0, dual_state.lambda_gen + dual_state.lr_gen * mean_gen_vio),
        )

    def _collect_batch(self, params, rng_key, dual_state):
        batch_keys = jax.random.split(rng_key, self.config.batch_size)
        return jax.vmap(self._single_episode_rollout, in_axes=(None, 0, None))(params, batch_keys, dual_state)

    def _batch_gae(self, rewards, values, dones, final_values):
        return jax.vmap(self._compute_gae)(rewards, values, dones, final_values)

    def train(self):
        config = self.config
        is_discrete = self.action_type == "discrete"

        print("Warming up JIT compilation...")
        warmup_start = time.time()
        self.rng, warmup_rng1, warmup_rng2 = jax.random.split(self.rng, 3)
        warmup_rollout = self._collect_batch_jit(self.params, warmup_rng1, self.dual_state)
        obs_w, act_w, lp_w, rew_w, val_w, done_w, fv_w, _ = warmup_rollout
        adv_w, tgt_w = self._batch_gae_jit(rew_w, val_w, done_w, fv_w)
        BT_w = config.batch_size * self.episode_length
        self._ppo_update_epochs_jit(
            self.params, self.opt_state, warmup_rng2,
            obs_w.reshape((BT_w,) + obs_w.shape[2:]),
            act_w.reshape((BT_w,) + act_w.shape[2:]),
            lp_w.reshape((BT_w,) + lp_w.shape[2:]),
            adv_w.reshape((BT_w,) + adv_w.shape[2:]),
            tgt_w.reshape((BT_w,) + tgt_w.shape[2:]),
            val_w.reshape((BT_w,) + val_w.shape[2:]),
        )
        warmup_result = self._dual_update_step_jit(
            self.dual_state,
            jnp.array(0.0), jnp.array(0.0), jnp.array(0.0),
            jnp.array(0.0), jnp.array(0.0), jnp.array(0.0),
        )
        jax.block_until_ready(warmup_result)
        print(f"JIT compilation: {time.time() - warmup_start:.2f}s")

        history = {
            "cost": [], "v_vio": [], "bat_s_vio": [], "bat_e_vio": [], "bat_vio": [],
            "hp_t_vio": [], "hp_e_vio": [], "hp_vio": [], "gen_vio": [],
            "lam_v": [], "lam_bat_t": [], "lam_bat_e": [], "lam_hp_t": [], "lam_hp_e": [], "lam_gen": [],
            "actor_loss": [], "critic_loss": [], "entropy": [],
        }

        print(f"Starting {self.algorithm.upper()} Training:")
        print(f"  Action Type: {self.action_type}")
        print(f"  Outer Loop (Dual Updates): {config.num_dual_iterations}")
        print(f"  Inner Loop (Rollouts per Dual): {config.primal_steps_per_dual}")
        print(f"  PPO Epochs per Rollout: {config.ppo_epochs}")
        print(f"  Batch Size: {config.batch_size}")

        training_start = time.time()
        try:
            for outer_i in range(config.num_dual_iterations):
                for inner_j in range(config.primal_steps_per_dual):
                    self.rng, collect_rng = jax.random.split(self.rng)
                    (obs_traj, actions_traj, log_probs_traj, rewards_traj,
                     values_traj, dones_traj, final_values, info_data) = self._collect_batch_jit(
                        self.params, collect_rng, self.dual_state
                    )
                    cost_traj, v_vio_traj, bat_s_vio_traj, bat_e_vio_traj, hp_t_vio_traj, hp_e_vio_traj, gen_vio_traj = info_data

                    mean_cost = jnp.mean(jnp.sum(cost_traj, axis=1))
                    mean_v_vio = jnp.mean(jnp.sum(v_vio_traj, axis=1))
                    mean_bat_s_vio = jnp.mean(jnp.sum(bat_s_vio_traj, axis=1))
                    mean_bat_e_vio = jnp.mean(jnp.sum(bat_e_vio_traj, axis=1))
                    mean_bat_vio = mean_bat_s_vio + mean_bat_e_vio
                    mean_hp_t_vio = jnp.mean(jnp.sum(hp_t_vio_traj, axis=1))
                    mean_hp_e_vio = jnp.mean(jnp.sum(hp_e_vio_traj, axis=1))
                    mean_hp_vio = mean_hp_t_vio + mean_hp_e_vio
                    mean_gen_vio = jnp.mean(jnp.sum(gen_vio_traj, axis=1))

                    advantages, targets = self._batch_gae_jit(rewards_traj, values_traj, dones_traj, final_values)

                    BT = config.batch_size * self.episode_length
                    obs_flat = obs_traj.reshape((BT,) + obs_traj.shape[2:])
                    actions_flat = actions_traj.reshape((BT,) + actions_traj.shape[2:])
                    log_probs_flat = log_probs_traj.reshape((BT,) + log_probs_traj.shape[2:])
                    advantages_flat = advantages.reshape((BT,) + advantages.shape[2:])
                    targets_flat = targets.reshape((BT,) + targets.shape[2:])
                    old_values_flat = values_traj.reshape((BT,) + values_traj.shape[2:])

                    self.rng, ppo_rng = jax.random.split(self.rng)
                    (self.params, self.opt_state,
                     total_loss, actor_loss, critic_loss, entropy, ratio) = self._ppo_update_epochs_jit(
                        self.params, self.opt_state, ppo_rng,
                        obs_flat, actions_flat, log_probs_flat,
                        advantages_flat, targets_flat, old_values_flat,
                    )

                    history["cost"].append(mean_cost)
                    history["v_vio"].append(mean_v_vio)
                    history["bat_s_vio"].append(mean_bat_s_vio)
                    history["bat_e_vio"].append(mean_bat_e_vio)
                    history["bat_vio"].append(mean_bat_vio)
                    history["hp_t_vio"].append(mean_hp_t_vio)
                    history["hp_e_vio"].append(mean_hp_e_vio)
                    history["hp_vio"].append(mean_hp_vio)
                    history["gen_vio"].append(mean_gen_vio)
                    history["lam_v"].append(self.dual_state.lambda_voltage)
                    history["lam_bat_t"].append(self.dual_state.lambda_battery_t)
                    history["lam_bat_e"].append(self.dual_state.lambda_battery_end)
                    history["lam_hp_t"].append(self.dual_state.lambda_heat_pump_t)
                    history["lam_hp_e"].append(self.dual_state.lambda_heat_pump_end)
                    history["lam_gen"].append(self.dual_state.lambda_gen)
                    history["actor_loss"].append(actor_loss)
                    history["critic_loss"].append(critic_loss)
                    history["entropy"].append(entropy)

                    if (inner_j + 1) % config.print_every == 0 or inner_j == config.primal_steps_per_dual - 1:
                        print(
                            f"  Primal [{outer_i+1}/{config.num_dual_iterations}] "
                            f"Step {inner_j+1}/{config.primal_steps_per_dual} | "
                            f"Cost: {mean_cost:.4f} | V_Vio: {mean_v_vio:.4f} | "
                            f"Bat_Vio: {mean_bat_vio:.4f} | HP_Vio: {mean_hp_vio:.4f} | "
                            f"Gen_Vio: {mean_gen_vio:.4f} | "
                            f"Loss: {total_loss:.4f} | Actor: {actor_loss:.4f} | "
                            f"Critic: {critic_loss:.4f} | Entropy: {entropy:.4f}"
                        )

                self.dual_state = self._dual_update_step_jit(
                    self.dual_state,
                    mean_v_vio, mean_bat_s_vio, mean_bat_e_vio,
                    mean_hp_t_vio, mean_hp_e_vio, mean_gen_vio,
                )
                print(
                    f"Dual Update {outer_i+1}/{config.num_dual_iterations} | "
                    f"Cost: {mean_cost:.4f} | "
                    f"λ_v={self.dual_state.lambda_voltage:.3f} | "
                    f"λ_bat_t={self.dual_state.lambda_battery_t:.3f} | "
                    f"λ_bat_e={self.dual_state.lambda_battery_end:.3f} | "
                    f"λ_hp_t={self.dual_state.lambda_heat_pump_t:.3f} | "
                    f"λ_hp_e={self.dual_state.lambda_heat_pump_end:.3f} | "
                    f"λ_gen={self.dual_state.lambda_gen:.3f}"
                )

        except KeyboardInterrupt:
            print("\nTraining interrupted. Returning current params.")

        jax.tree_util.tree_leaves(self.params)[0].block_until_ready()
        print(f"Training time (excl. JIT): {time.time() - training_start:.2f}s")
        return self.params, history
