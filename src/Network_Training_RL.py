"""
Network_Training_RL.py
Multi-Agent RL + Dual Ascent for HEMS with Actor-Critic Networks.

Supports three algorithms:
  - ippo: Independent PPO (decentralized actor + decentralized critic)
  - mappo_homo: Multi-Agent PPO with single global value (shared by all agents)
  - mappo_het: Multi-Agent PPO with shared critic params but agent-dependent values
"""

import jax
import jax.numpy as jnp
import optax
import flax.linen as nn
from flax import struct
from flax.linen.initializers import constant, orthogonal
import distrax
import matplotlib.pyplot as plt
import numpy as np
import os
import time
import csv
import argparse
import importlib.util
import copy
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from sageflex.envs.distnet_env import DistNetEnv
from sageflex.viz.rollout_viz_tools import run_and_plot_rollout
from sageflex.utils.evaluate_consecutive_days import run_consecutive_evaluation
from sageflex.utils.training_artifact_utils import (
    build_output_path,
    build_results_path,
    build_run_tag as shared_build_run_tag,
    num_agents_tag,
    save_history_artifacts,
    save_model_artifacts as save_serialized_model_artifacts,
    voltage_penalty_tag,
)

# ==============================================================================
# 0. Configuration
# ==============================================================================

DEFAULT_CONFIG = Path(__file__).parent / "sageflex" / "configs" / "rl_agent_mapping_example.py"
DEVICE_TYPES = ("battery", "heat_pump", "gen")

@dataclass
class TrainingConfig:
    """All hyperparameters for IPPO/MAPPO training.
    Three-layer priority: dataclass defaults < config file < CLI args."""

    algorithm: str = "mappo_het"             # "ippo" | "mappo_homo" | "mappo_het", where the critic network generates value estimate for each agents differently based on its local obs + global obs (no shared critic)
    num_agents: int = 10
    network_name: str = "ieee13"
    action_type: str = "continuous"     # "continuous" | "discrete"
    action_nbins: int = 5              # only for discrete
    seed: int = 42
    learning_rate: float = 5e-4
    batch_size: int = 500
    num_dual_iterations: int = 40
    primal_steps_per_dual: int = 30    # rollout collections per dual update
    ppo_epochs: int = 80                # PPO data-reuse epochs per rollout
    num_minibatches: int = 1           # minibatches per PPO epoch (1 = full batch)
    print_every: int = 5
    data_size: int = 396
    test_prop: float = 31/396
    algorithm_dir: str = "rl"

    # Dual variable init & LR
    lambda_voltage_init: float = 0.0
    lambda_soc_init: float = 0.0      # battery step-violation dual init
    lambda_soc_end_init: float = 0.0  # battery terminal-violation dual init
    lambda_heat_pump_init: float = 0.0
    lambda_heat_pump_end_init: float = 0.0
    lambda_gen_init: float = 0.0
    lr_voltage: float = 0.0
    lr_soc: float = 150.0       # battery step-violation dual lr
    lr_soc_end: float = 150.0   # battery terminal-violation dual lr
    lr_heat_pump: float = 150.0
    lr_heat_pump_end: float = 150.0
    lr_gen: float = 150.0

    # PPO hyperparameters
    gamma: float = 0.9999
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 0.005
    vf_coef: float = 0.25
    max_grad_norm: float = 0.5
    init_log_std: float = 0.0          # continuous only

    # Output paths
    save_plot_path: str = "figures/batch_dual_training_curves.png"
    save_rollout_path: str = "figures/trained_network_policy_rollout.png"
    agent_configs: object = None


def build_run_tag(config: TrainingConfig) -> str:
    return shared_build_run_tag(
        config.network_name,
        config.lr_voltage,
        config.num_agents,
    )


def build_artifact_stem(config: TrainingConfig, run_tag: str) -> str:
    return f"rl_{config.algorithm}_{config.action_type}_{run_tag}"


def _serialize_metadata_value(value):
    if isinstance(value, dict):
        return {k: _serialize_metadata_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_serialize_metadata_value(v) for v in value]
    return value.item() if hasattr(value, "item") else value


def build_model_metadata(config: TrainingConfig) -> dict[str, Any]:
    serialized_agent_configs = _serialize_metadata_value(config.agent_configs)
    return {
        "network_name": config.network_name,
        "voltage_penalty_tag": voltage_penalty_tag(config.lr_voltage),
        "num_agents_tag": num_agents_tag(config.num_agents),
        "algorithm": config.algorithm,
        "critic_has_device_type_one_hot": config.algorithm == "mappo_het",
        "device_type_feature_order": list(getattr(config, "critic_type_feature_order", DEVICE_TYPES)),
        "action_type": config.action_type,
        "action_nbins": int(config.action_nbins),
        "num_agents": int(config.num_agents),
        "seed": int(config.seed),
        "data_size": int(config.data_size),
        "test_prop": float(config.test_prop),
        "lr_voltage": float(config.lr_voltage),
        "algorithm_dir": config.algorithm_dir,
        "agent_mapping_configured": bool(config.agent_configs is not None),
        "agent_configs": serialized_agent_configs,
    }


def load_config() -> TrainingConfig:
    """Load config with priority: dataclass defaults < config file < CLI args."""
    parser = argparse.ArgumentParser(description="MARL (IPPO/MAPPO variants) HEMS Training with Dual Ascent")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG),
                        help="Path to Python config file (e.g. configs/ippo.py)")

    for f in fields(TrainingConfig):
        flag = f"--{f.name}"
        if f.type == int:
            parser.add_argument(flag, type=int, default=None)
        elif f.type == float:
            parser.add_argument(flag, type=float, default=None)
        elif f.type == str:
            parser.add_argument(flag, type=str, default=None)

    args = parser.parse_args()

    # 1. Start with dataclass defaults
    config = TrainingConfig()
    config._num_agents_explicit = False
    config._config_path = args.config

    # 2. Override from config file
    if args.config:
        if not os.path.exists(args.config):
            raise FileNotFoundError(f"Config file not found: {args.config}")
        spec = importlib.util.spec_from_file_location("cfg", args.config)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        field_names = {f.name for f in fields(TrainingConfig)}
        for k, v in mod.config.items():
            if k in field_names:
                setattr(config, k, v)
        if "agent_configs" in mod.config:
            config.agent_configs = mod.config["agent_configs"]
        if "num_agents" in mod.config:
            config._num_agents_explicit = True

    # 3. Override from explicit CLI args
    for k, v in vars(args).items():
        if k != "config" and v is not None:
            setattr(config, k, v)
            if k == "num_agents":
                config._num_agents_explicit = True

    return resolve_agent_mapping_config(config)


def resolve_agent_mapping_config(config: TrainingConfig) -> TrainingConfig:
    if config.agent_configs is None:
        raise ValueError(
            "config.agent_configs must be provided. "
            "Use a Python config file such as configs/rl_agent_mapping_example2.py."
        )

    if not isinstance(config.agent_configs, list):
        raise TypeError("config.agent_configs must be a list of per-agent config dicts.")

    config.agent_configs = copy.deepcopy(config.agent_configs)
    resolved_num_agents = len(config.agent_configs)
    if resolved_num_agents <= 0:
        raise ValueError("config.agent_configs must contain at least one agent config.")

    if getattr(config, "_num_agents_explicit", False) and config.num_agents != resolved_num_agents:
        raise ValueError(
            f"Configured num_agents={config.num_agents} does not match "
            f"len(agent_configs)={resolved_num_agents}."
        )

    config.num_agents = resolved_num_agents
    return config


def stack_agent_obs(obs_dict, agent_names):
    return jnp.stack([jnp.asarray(obs_dict[agent_name], dtype=jnp.float32) for agent_name in agent_names])


def actions_to_env_dict(agent_names, actions):
    return {agent_name: actions[agent_idx] for agent_idx, agent_name in enumerate(agent_names)}


# ==============================================================================
# 1. Actor, Critic, and MARLPolicy (supports IPPO and MAPPO)
# ==============================================================================

def make_critic_obs(obs_stack, algorithm, device_type_one_hot=None):
    """Construct critic observations based on algorithm choice.
    Args:
        obs_stack: (num_agents, obs_dim) -- per-agent local observations
        algorithm: "ippo" | "mappo_homo" | "mappo_het"
        device_type_one_hot: optional (num_agents, num_device_types) critic-only feature
    Returns:
        IPPO:  (num_agents, obs_dim) -- identical to obs_stack (vmapped independent critics)
        MAPPO: (num_agents * obs_dim,) -- a single global observation for centralized value
        MAPPO_HET: (num_agents, num_agents * obs_dim + obs_dim [+ num_device_types])
                   -- per-agent critic inputs
    """
    if algorithm == "ippo":
        return obs_stack
    elif algorithm == "mappo_homo":
        return obs_stack.flatten()                             # (N * obs_dim,)
    else:  # mappo_het
        N = obs_stack.shape[0]
        global_obs = obs_stack.flatten()                       # (N * obs_dim,)
        global_tiled = jnp.tile(global_obs, (N, 1))           # (N, N * obs_dim)
        critic_parts = [global_tiled, obs_stack]
        if device_type_one_hot is not None:
            critic_parts.append(device_type_one_hot)
        return jnp.concatenate(critic_parts, axis=-1)


def build_type_signature_one_hot(type_labels):
    """Create a per-agent one-hot feature for the ordered agent type signature."""
    label_to_id = {}
    label_order = []
    type_ids = []
    for type_label in type_labels:
        if type_label not in label_to_id:
            label_to_id[type_label] = len(label_order)
            label_order.append(type_label)
        type_ids.append(label_to_id[type_label])
    type_ids = jnp.asarray(type_ids, dtype=jnp.int32)
    return jax.nn.one_hot(type_ids, len(label_order), dtype=jnp.float32), tuple(label_order)


class Actor(nn.Module):
    """Single-agent actor network. Will be vmapped across agents."""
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
            log_std = self.param('log_std', nn.initializers.constant(self.init_log_std),
                                (self.action_dim,), jnp.float32)
            return a, log_std
        else:
            return a


class Critic(nn.Module):
    """Critic network. Outputs a scalar value.
    Used as: vmapped independent critics (IPPO) or single shared critic (MAPPO).
    """
    @nn.compact
    def __call__(self, obs):
        c = nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0),
                     dtype=jnp.float32, param_dtype=jnp.float32)(obs)
        c = nn.tanh(c)
        c = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0),
                     dtype=jnp.float32, param_dtype=jnp.float32)(c)
        return jnp.squeeze(c, axis=-1)


class MARLPolicy(nn.Module):
    """Multi-agent policy: vmapped actors + algorithm-dependent critic.
    IPPO:  independent actors + independent critics (all vmapped)
    MAPPO: independent actors (vmapped) + single global value
    MAPPO_HET: independent actors (vmapped) + shared critic params with per-agent outputs
    """
    num_agents: int
    action_dim: int = 1
    action_type: str = "continuous"
    init_log_std: float = 0.0
    algorithm: str = "ippo"

    @nn.compact
    def __call__(self, actor_obs_stack, critic_obs):
        """
        actor_obs_stack: (num_agents, obs_dim) -- always local obs per agent
        critic_obs:      IPPO: (num_agents, obs_dim)
                         MAPPO: (num_agents * obs_dim,)
                         MAPPO_HET: (num_agents, num_agents * obs_dim + obs_dim)
        Returns tuple of arrays with leading dim num_agents.
        """
        # Actors: always vmapped (independent per agent)
        VmappedActor = nn.vmap(
            Actor,
            variable_axes={'params': 0},
            split_rngs={'params': True},
            in_axes=0,
            out_axes=0,
            axis_size=self.num_agents,
        )(action_dim=self.action_dim, action_type=self.action_type,
          init_log_std=self.init_log_std)
        actor_out = VmappedActor(actor_obs_stack)

        if self.algorithm == "mappo_homo":
            # Centralized global value: one scalar, duplicated for all agents.
            value_global = Critic()(critic_obs)          # scalar
            values = jnp.full((self.num_agents,), value_global)
        elif self.algorithm == "mappo_het":
            # Shared-param critic: same weights for all agents,
            # per-agent values via different inputs.
            SharedCritic = nn.vmap(
                Critic,
                variable_axes={'params': None},   # shared params (no batch dim)
                split_rngs={'params': False},
                in_axes=0,
                out_axes=0,
                axis_size=self.num_agents,
            )()
            values = SharedCritic(critic_obs)
        else:  # ippo
            # Independent critics: vmapped (separate params per agent)
            VmappedCritic = nn.vmap(
                Critic,
                variable_axes={'params': 0},
                split_rngs={'params': True},
                in_axes=0,
                out_axes=0,
                axis_size=self.num_agents,
            )()
            values = VmappedCritic(critic_obs)     # (N, obs_dim) → (N,)

        if self.action_type == "continuous":
            action_means, log_stds = actor_out
            return action_means, values, log_stds
        else:
            return actor_out, values


# ==============================================================================
# 2. Dual Variables State Container
# ==============================================================================
@struct.dataclass
class DualState:
    lambda_voltage: jnp.ndarray
    lambda_battery_t: jnp.ndarray
    lambda_battery_end: jnp.ndarray
    lambda_heat_pump_t: jnp.ndarray
    lambda_heat_pump_end: jnp.ndarray
    lambda_gen: jnp.ndarray

    lr_voltage: float = 5e-4
    lr_battery_t: float = 1e-6
    lr_battery_end: float = 1e-4
    lr_heat_pump_t: float = 1e-6
    lr_heat_pump_end: float = 1e-4
    lr_gen: float = 1e-6


# ==============================================================================
# 3. Trainer Class
# ==============================================================================
class MARLTrainer:
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.algorithm = config.algorithm
        self.action_type = config.action_type
        self.action_nbins = config.action_nbins
        self.num_agents = int(config.num_agents)
        self.num_battery = 0
        self.num_heat_pump = 0
        self.num_gen = 0
        self.run_tag = build_run_tag(config)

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
        self.agent_action_dims = tuple(int(self.env.action_spaces[agent].shape[0]) for agent in self.agent_names)
        dummy_obs, _ = self.env.reset(jax.random.PRNGKey(config.seed))
        self.agent_obs_dims = tuple(int(jnp.asarray(dummy_obs[agent_name]).shape[0]) for agent_name in self.agent_names)
        if len(set(self.agent_action_dims)) != 1 or len(set(self.agent_obs_dims)) != 1:
            raise ValueError(
                "Network_Training_RL.py currently supports grouped agents only when all agents share "
                "the same local observation and action dimensions."
            )
        self.agent_type_signatures = tuple(self.env.agent_types_list)
        self.device_type_one_hot, critic_type_feature_order = build_type_signature_one_hot(self.agent_type_signatures)
        self.config.critic_type_feature_order = list(critic_type_feature_order)
        self.bat_mask = jnp.asarray(
            [1.0 if "battery" in device_types else 0.0 for device_types in self.env.agent_device_types],
            dtype=jnp.float32,
        )
        self.hp_mask = jnp.asarray(
            [1.0 if "heat_pump" in device_types else 0.0 for device_types in self.env.agent_device_types],
            dtype=jnp.float32,
        )
        self.gen_mask = jnp.asarray(
            [1.0 if "gen" in device_types else 0.0 for device_types in self.env.agent_device_types],
            dtype=jnp.float32,
        )
        self.num_battery = int(jnp.sum(self.bat_mask))
        self.num_heat_pump = int(jnp.sum(self.hp_mask))
        self.num_gen = int(jnp.sum(self.gen_mask))

        # Network architecture
        if config.action_type == "discrete":
            if self.agent_action_dims[0] != 1:
                raise ValueError(
                    "Network_Training_RL.py discrete policies currently support only one scalar action per agent. "
                    "Use continuous actions for grouped multi-device agents."
                )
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

        # Init params with dummy obs
        dummy_obs_stack = stack_agent_obs(dummy_obs, self.agent_names)
        dummy_critic_obs = make_critic_obs(
            dummy_obs_stack,
            self.algorithm,
            self.device_type_one_hot,
        )
        self.rng, init_rng = jax.random.split(self.rng)
        self.params = self.model.init(init_rng, dummy_obs_stack, dummy_critic_obs)

        # Optimizer with gradient clipping
        self.tx = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm),
            optax.adam(config.learning_rate, eps=1e-5),
        )
        self.opt_state = self.tx.init(self.params)

        # Dual state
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
        """Collect one episode of transitions for all agents."""
        config = self.config
        is_discrete = self.action_type == "discrete"
        k1, k2 = jax.random.split(rng_key)
        obs, state = self.env.reset(k1)
        obs_stack = stack_agent_obs(obs, self.agent_names)

        def step_fn(carry, _):
            c_obs_stack, c_state, c_rng = carry
            c_rng, sample_rng, step_rng = jax.random.split(c_rng, 3)

            critic_obs = make_critic_obs(
                c_obs_stack,
                self.algorithm,
                self.device_type_one_hot,
            )
            if is_discrete:
                logits, values = self.model.apply(params, c_obs_stack, critic_obs)
                agent_rngs = jax.random.split(sample_rng, self.num_agents)

                def sample_categorical(logit, rng):
                    pi = distrax.Categorical(logits=logit)
                    action = pi.sample(seed=rng)
                    log_prob = pi.log_prob(action)
                    return action, log_prob

                actions, log_probs = jax.vmap(sample_categorical)(logits, agent_rngs)
                actions_dict = actions_to_env_dict(self.agent_names, actions)
            else:
                action_means, values, log_stds = self.model.apply(params, c_obs_stack, critic_obs)
                agent_rngs = jax.random.split(sample_rng, self.num_agents)

                def sample_gaussian(mean, log_std, rng):
                    pi = distrax.MultivariateNormalDiag(loc=mean, scale_diag=jnp.exp(log_std))
                    action = pi.sample(seed=rng)
                    log_prob = pi.log_prob(action)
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
                shaped_reward = jnp.full(
                    (self.num_agents,),
                    -lagrangian_cost / self.num_agents,
                    dtype=jnp.float32,
                )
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
            step_fn,
            (obs_stack, state, k2),
            None,
            length=self.episode_length,
        )

        final_critic_obs = make_critic_obs(
            final_obs_stack,
            self.algorithm,
            self.device_type_one_hot,
        )
        if is_discrete:
            _, final_values = self.model.apply(params, final_obs_stack, final_critic_obs)
        else:
            _, final_values, _ = self.model.apply(params, final_obs_stack, final_critic_obs)

        obs_traj, actions_traj, log_probs_traj, rewards_traj, values_traj, dones_traj = transitions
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
        """Compute GAE advantages per agent."""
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
        """Run PPO epochs with minibatch shuffling."""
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
                    pi = distrax.Categorical(logits=logit)
                    return pi.log_prob(action), pi.entropy()

                log_probs, entropies = jax.vmap(jax.vmap(_lp_ent))(logits, act_mb)
            else:
                action_means, values, log_stds = batched_apply(obs_mb)

                def _lp_ent(mean, log_std, action):
                    pi = distrax.MultivariateNormalDiag(loc=mean, scale_diag=jnp.exp(log_std))
                    return pi.log_prob(action), pi.entropy()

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
            value_losses = jnp.square(values - tgt_mb)
            value_losses_clipped = jnp.square(value_pred_clipped - tgt_mb)
            value_loss = 0.5 * jnp.maximum(value_losses, value_losses_clipped).mean()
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

            minibatches = (
                _shuffle_and_split(obs_flat),
                _shuffle_and_split(actions_flat),
                _shuffle_and_split(old_log_probs_flat),
                _shuffle_and_split(advantages_flat),
                _shuffle_and_split(targets_flat),
                _shuffle_and_split(old_values_flat),
            )
            (params_inner, opt_state_inner), minibatch_metrics = jax.lax.scan(
                _update_minibatch, (params_inner, opt_state_inner), minibatches
            )
            return (params_inner, opt_state_inner), jax.tree_util.tree_map(jnp.mean, minibatch_metrics)

        epoch_rngs = jax.random.split(rng_key, config.ppo_epochs)
        (final_params, final_opt_state), epoch_metrics = jax.lax.scan(
            _update_epoch, (params, opt_state), epoch_rngs
        )
        last_epoch = jax.tree_util.tree_map(lambda x: x[-1], epoch_metrics)
        total_loss, actor_loss, critic_loss, entropy, ratio = last_epoch
        return final_params, final_opt_state, total_loss, actor_loss, critic_loss, entropy, ratio

    def _dual_update_step(
        self,
        dual_state,
        mean_v_vio,
        mean_bat_s_vio,
        mean_bat_e_vio,
        mean_hp_t_vio,
        mean_hp_e_vio,
        mean_gen_vio,
    ):
        new_lambda_v = jnp.maximum(0.0, dual_state.lambda_voltage + dual_state.lr_voltage * mean_v_vio)
        new_lambda_bat_t = jnp.maximum(0.0, dual_state.lambda_battery_t + dual_state.lr_battery_t * mean_bat_s_vio)
        new_lambda_bat_end = jnp.maximum(0.0, dual_state.lambda_battery_end + dual_state.lr_battery_end * mean_bat_e_vio)
        new_lambda_hp_t = jnp.maximum(0.0, dual_state.lambda_heat_pump_t + dual_state.lr_heat_pump_t * mean_hp_t_vio)
        new_lambda_hp_end = jnp.maximum(0.0, dual_state.lambda_heat_pump_end + dual_state.lr_heat_pump_end * mean_hp_e_vio)
        new_lambda_gen = jnp.maximum(0.0, dual_state.lambda_gen + dual_state.lr_gen * mean_gen_vio)
        return dual_state.replace(
            lambda_voltage=new_lambda_v,
            lambda_battery_t=new_lambda_bat_t,
            lambda_battery_end=new_lambda_bat_end,
            lambda_heat_pump_t=new_lambda_hp_t,
            lambda_heat_pump_end=new_lambda_hp_end,
            lambda_gen=new_lambda_gen,
        )

    def _collect_batch(self, params, rng_key, dual_state):
        batch_keys = jax.random.split(rng_key, self.config.batch_size)
        batch_fn = jax.vmap(self._single_episode_rollout, in_axes=(None, 0, None))
        return batch_fn(params, batch_keys, dual_state)

    def _batch_gae(self, rewards, values, dones, final_values):
        return jax.vmap(self._compute_gae)(rewards, values, dones, final_values)

    def train(self):
        """Two-Timescale Training Loop: outer dual updates, inner PPO epochs."""
        config = self.config
        is_discrete = self.action_type == "discrete"

        # --- JIT Warmup ---
        print("Warming up JIT compilation...")
        warmup_start = time.time()
        self.rng, warmup_rng1, warmup_rng2 = jax.random.split(self.rng, 3)
        warmup_rollout = self._collect_batch_jit(self.params, warmup_rng1, self.dual_state)
        (obs_w, act_w, lp_w, rew_w, val_w, done_w, fv_w, _) = warmup_rollout
        adv_w, tgt_w = self._batch_gae_jit(rew_w, val_w, done_w, fv_w)
        BT_w = config.batch_size * self.episode_length
        _ = self._ppo_update_epochs_jit(
            self.params, self.opt_state, warmup_rng2,
            obs_w.reshape((BT_w,) + obs_w.shape[2:]),
            act_w.reshape((BT_w,) + act_w.shape[2:]),
            lp_w.reshape((BT_w,) + lp_w.shape[2:]),
            adv_w.reshape((BT_w,) + adv_w.shape[2:]),
            tgt_w.reshape((BT_w,) + tgt_w.shape[2:]),
            val_w.reshape((BT_w,) + val_w.shape[2:]),
        )
        _ = self._dual_update_step_jit(
            self.dual_state,
            jnp.array(0.0),
            jnp.array(0.0),
            jnp.array(0.0),
            jnp.array(0.0),
            jnp.array(0.0),
            jnp.array(0.0),
        )
        jax.block_until_ready(_)
        compile_time = time.time() - warmup_start
        print(f"JIT compilation: {compile_time:.2f}s")

        # --- G. Training Loop ---
        history = {"cost": [], "v_vio": [], "bat_s_vio": [], "bat_e_vio": [], "bat_vio": [],
                   "hp_t_vio": [], "hp_e_vio": [], "hp_vio": [], "gen_vio": [],
                   "lam_v": [], "lam_bat_t": [], "lam_bat_e": [], "lam_hp_t": [], "lam_hp_e": [], "lam_gen": [],
                   "actor_loss": [], "critic_loss": [], "entropy": []}

        num_dual_iterations = config.num_dual_iterations
        primal_steps_per_dual = config.primal_steps_per_dual
        print_every = config.print_every

        # Print header
        print(f"Starting {self.algorithm.upper()} Training:")
        print(f"  Action Type: {self.action_type}"
              + (f" (K={self.action_nbins})" if is_discrete else ""))
        print(f"  Outer Loop (Dual Updates): {num_dual_iterations}")
        print(f"  Inner Loop (Rollouts per Dual): {primal_steps_per_dual}")
        print(f"  PPO Epochs per Rollout: {config.ppo_epochs}")
        print(f"  Minibatches per Epoch: {config.num_minibatches}")
        print(f"  Batch Size: {config.batch_size}")
        print(f"  PPO: gamma={config.gamma}, gae_lambda={config.gae_lambda}, "
              f"clip_eps={config.clip_eps}, ent_coef={config.ent_coef}")

        global_step = 0
        primal_step_records = []
        training_start = time.time()
        try:
            for outer_i in range(num_dual_iterations):
                for inner_j in range(primal_steps_per_dual):
                    # 1. Collect fresh batch of rollouts
                    self.rng, collect_rng = jax.random.split(self.rng)
                    (obs_traj, actions_traj, log_probs_traj, rewards_traj,
                     values_traj, dones_traj, final_values, info_data) = self._collect_batch_jit(
                        self.params, collect_rng, self.dual_state
                    )
                    cost_traj, v_vio_traj, bat_s_vio_traj, bat_e_vio_traj, hp_t_vio_traj, hp_e_vio_traj, gen_vio_traj = info_data

                    # Metrics from this rollout
                    mean_cost = jnp.mean(jnp.sum(cost_traj, axis=1))
                    mean_v_vio = jnp.mean(jnp.sum(v_vio_traj, axis=1))
                    mean_bat_s_vio = jnp.mean(jnp.sum(bat_s_vio_traj, axis=1))
                    mean_bat_e_vio = jnp.mean(jnp.sum(bat_e_vio_traj, axis=1))
                    mean_bat_vio = mean_bat_s_vio + mean_bat_e_vio
                    mean_hp_t_vio = jnp.mean(jnp.sum(hp_t_vio_traj, axis=1))
                    mean_hp_e_vio = jnp.mean(jnp.sum(hp_e_vio_traj, axis=1))
                    mean_hp_vio = mean_hp_t_vio + mean_hp_e_vio
                    mean_gen_vio = jnp.mean(jnp.sum(gen_vio_traj, axis=1))

                    # 2. Compute GAE
                    advantages, targets = self._batch_gae_jit(
                        rewards_traj, values_traj, dones_traj, final_values)

                    # 3. Flatten: (B, T, ...) -> (B*T, ...)
                    BT = config.batch_size * self.episode_length
                    obs_flat = obs_traj.reshape((BT,) + obs_traj.shape[2:])
                    actions_flat = actions_traj.reshape((BT,) + actions_traj.shape[2:])
                    log_probs_flat = log_probs_traj.reshape((BT,) + log_probs_traj.shape[2:])
                    advantages_flat = advantages.reshape((BT,) + advantages.shape[2:])
                    targets_flat = targets.reshape((BT,) + targets.shape[2:])
                    old_values_flat = values_traj.reshape((BT,) + values_traj.shape[2:])

                    # 4. Run PPO epochs with minibatch support
                    self.rng, ppo_rng = jax.random.split(self.rng)
                    (self.params, self.opt_state,
                     total_loss, actor_loss, critic_loss, entropy, ratio) = self._ppo_update_epochs_jit(
                        self.params, self.opt_state, ppo_rng,
                        obs_flat, actions_flat, log_probs_flat,
                        advantages_flat, targets_flat, old_values_flat,
                    )

                    # Record history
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
                    primal_step_records.append((
                        global_step + 1,
                        outer_i + 1,
                        inner_j + 1,
                        float(mean_cost),
                        time.time() - training_start,
                    ))

                    if (inner_j + 1) % print_every == 0 or inner_j == primal_steps_per_dual - 1:
                        print(f"  Primal [{outer_i+1}/{num_dual_iterations}] Step {inner_j+1}/{primal_steps_per_dual} | "
                              f"Cost: {mean_cost:.4f} | "
                              f"V_Vio: {mean_v_vio:.4f} | "
                              f"BatStep_Vio: {mean_bat_s_vio:.4f} | BatEnd_Vio: {mean_bat_e_vio:.4f} | Bat_Vio: {mean_bat_vio:.4f} | "
                              f"HPStep_Vio: {mean_hp_t_vio:.4f} | HPEnd_Vio: {mean_hp_e_vio:.4f} | HP_Vio: {mean_hp_vio:.4f} | "
                              f"Gen_Vio: {mean_gen_vio:.4f} | "
                              f"Loss: {total_loss:.4f} | ActorLoss: {actor_loss:.4f} | "
                              f"CriticLoss: {critic_loss:.4f} | Entropy: {entropy:.4f} | Ratio: {ratio:.4f}")
                    global_step += 1

                # Dual update using violations from last primal step
                self.dual_state = self._dual_update_step_jit(
                    self.dual_state,
                    mean_v_vio,
                    mean_bat_s_vio,
                    mean_bat_e_vio,
                    mean_hp_t_vio,
                    mean_hp_e_vio,
                    mean_gen_vio,
                )

                lam_bat_t = float(self.dual_state.lambda_battery_t) if self.num_battery > 0 else 0.0
                lam_bat_e = float(self.dual_state.lambda_battery_end) if self.num_battery > 0 else 0.0
                lam_hp_t = float(self.dual_state.lambda_heat_pump_t) if self.num_heat_pump > 0 else 0.0
                lam_hp_e = float(self.dual_state.lambda_heat_pump_end) if self.num_heat_pump > 0 else 0.0
                lam_gen = float(self.dual_state.lambda_gen) if self.num_gen > 0 else 0.0

                print(f"Dual Update {outer_i+1}/{num_dual_iterations} | "
                      f"Cost: {mean_cost:.4f} | "
                      f"V_Vio: {mean_v_vio:.4f} (\u03bb={self.dual_state.lambda_voltage:.3f}) | "
                      f"BatStep_Vio: {mean_bat_s_vio:.4f} (\u03bb={lam_bat_t:.3f}) | "
                      f"BatEnd_Vio: {mean_bat_e_vio:.4f} (\u03bb={lam_bat_e:.3f}) | "
                      f"Bat_Vio: {mean_bat_vio:.4f} | "
                      f"HPStep_Vio: {mean_hp_t_vio:.4f} (\u03bb={lam_hp_t:.3f}) | "
                      f"HPEnd_Vio: {mean_hp_e_vio:.4f} (\u03bb={lam_hp_e:.3f}) | "
                      f"HP_Vio: {mean_hp_vio:.4f} | "
                      f"Gen_Vio: {mean_gen_vio:.4f} (\u03bb={lam_gen:.3f}) | "
                      f"Loss: {total_loss:.4f} | ActorLoss: {actor_loss:.4f} | CriticLoss: {critic_loss:.4f}")

        except KeyboardInterrupt:
            print("\nTraining interrupted by user. Returning current params.")

        jax.tree_util.tree_leaves(self.params)[0].block_until_ready()
        training_time = time.time() - training_start
        print(f"Training time (excl. JIT): {training_time:.2f}s")
        csv_path = build_results_path(
            f"{build_artifact_stem(config, self.run_tag)}_primal_cost_time_"
            f"{voltage_penalty_tag(config.lr_voltage)}.csv",
            config.algorithm_dir,
        )
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["global_primal_step", "outer_iter", "inner_iter", "cost", "wall_time_sec"])
            writer.writerows(primal_step_records)
        print(f"Saved primal-step cost/time CSV: {csv_path}")

        return self.params, history


# ==============================================================================
# 4. Execution & Visualization
# ==============================================================================
if __name__ == "__main__":
    config = load_config()
    print(f"Using config file: {config._config_path}")
    run_tag = build_run_tag(config)
    artifact_stem = build_artifact_stem(config, run_tag)

    trainer = MARLTrainer(config)
    time_start = time.time()
    final_params, hist = trainer.train()
    jax.tree_util.tree_leaves(final_params)[0].block_until_ready()
    time_end = time.time()
    print(f"Training time: {time_end - time_start:.2f} seconds")
    model_path, metadata_path = save_serialized_model_artifacts(
        final_params,
        artifact_stem,
        config.algorithm_dir,
        build_model_metadata(config),
    )
    history_path = save_history_artifacts(hist, artifact_stem, config.algorithm_dir)
    print(f"Saved model checkpoint: {model_path}")
    print(f"Saved model metadata: {metadata_path}")
    print(f"Saved training history: {history_path}")

    # --- Plot Training Curves ---
    fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)

    ax1 = axes[0]
    ax1.plot(hist["cost"], label="Economic Cost", color='blue')
    ax1.set_ylabel("Cost")
    ax1.legend(loc="upper left")

    ax1b = ax1.twinx()
    ax1b.plot(hist["v_vio"], label="Voltage Vio", color='red', linestyle='--', alpha=0.7)
    ax1b.plot(hist["bat_vio"], label="Battery Vio", color='orange', linestyle='--', alpha=0.7)
    ax1b.plot(hist["hp_vio"], label="HP Temp Vio", color='green', linestyle='--', alpha=0.7)
    ax1b.plot(hist["gen_vio"], label="Gen Ramp Vio", color='purple', linestyle='--', alpha=0.7)
    ax1b.set_ylabel("Violation Mag")
    ax1b.legend(loc="upper right")
    ax1.set_title("Primal Metrics")

    ax2 = axes[1]
    ax2.plot(hist["lam_v"], label="Lam Voltage", color='red')
    ax2.plot(hist["lam_bat_t"], label="Lam Battery Step", color='orange')
    ax2.plot(hist["lam_bat_e"], label="Lam Battery End", color='brown')
    ax2.plot(hist["lam_hp_t"], label="Lam HP Step", color='green')
    ax2.plot(hist["lam_hp_e"], label="Lam HP End", color='olive')
    ax2.plot(hist["lam_gen"], label="Lam Gen", color='purple')
    ax2.set_ylabel("Dual Value")
    ax2.set_title("Dual Variables")
    ax2.legend()

    ax3 = axes[2]
    ax3.plot(hist["actor_loss"], label="Actor Loss", color='blue')
    ax3.plot(hist["critic_loss"], label="Critic Loss", color='red')
    ax3b = ax3.twinx()
    ax3b.plot(hist["entropy"], label="Entropy", color='green', linestyle='--')
    ax3.set_ylabel("Loss")
    ax3b.set_ylabel("Entropy")
    ax3.set_title("PPO Losses")
    ax3.legend(loc="upper left")
    ax3b.legend(loc="upper right")

    plt.tight_layout()
    plot_path = build_output_path(
        config.save_plot_path,
        "figures",
        config.algorithm_dir,
        f"rl_{config.algorithm}_{config.action_type}_{run_tag}",
    )
    plt.savefig(plot_path)
    print(f"Saved training curves plot: {plot_path}")
    plt.show()

    # --- Run Visualization Rollout ---
    env = DistNetEnv(
            agent_configs=config.agent_configs,
            mode="test",
            network_name=config.network_name,
            data_size=config.data_size,
            test_prop=config.test_prop,
            action_type=config.action_type,
        )
    if env.data_size_eff <= 0:
        raise ValueError(
            "Test split is empty. Increase test_prop or data_size so the test environment has at least one day."
        )
    network = trainer.model
    loaded_params = final_params
    is_discrete = config.action_type == "discrete"
    agent_names = tuple(env.agents)
    num_agents = int(env.num_agents)
    eval_agent_action_dims = tuple(int(env.action_spaces[agent].shape[0]) for agent in agent_names)
    eval_obs, _ = env.reset(jax.random.PRNGKey(config.seed))
    eval_agent_obs_dims = tuple(int(jnp.asarray(eval_obs[agent_name]).shape[0]) for agent_name in agent_names)
    if len(set(eval_agent_action_dims)) != 1 or len(set(eval_agent_obs_dims)) != 1:
        raise ValueError(
            "Network_Training_RL.py evaluation currently supports grouped agents only when all agents share "
            "the same local observation and action dimensions."
        )
    if is_discrete and eval_agent_action_dims[0] != 1:
        raise ValueError(
            "Network_Training_RL.py discrete evaluation currently supports only one scalar action per agent. "
            "Use continuous actions for grouped multi-device agents."
        )
    eval_agent_type_signatures = tuple(env.agent_types_list)
    eval_device_type_one_hot, _ = build_type_signature_one_hot(eval_agent_type_signatures)

    key = jax.random.PRNGKey(config.seed)
    data_idx = 6

    def action_fn(obs, state, key):
        del state
        key, subkey = jax.random.split(key)
        obs_stack = stack_agent_obs(obs, agent_names)
        critic_obs = make_critic_obs(obs_stack, config.algorithm, eval_device_type_one_hot)

        if is_discrete:
            logits, _ = network.apply(loaded_params, obs_stack, critic_obs)
            actions_idx = jnp.argmax(logits, axis=-1)
            actions_dict = actions_to_env_dict(agent_names, actions_idx)
        else:
            action_means, _, _ = network.apply(loaded_params, obs_stack, critic_obs)
            action_means = jnp.clip(action_means, -1.0, 1.0)
            actions_dict = actions_to_env_dict(agent_names, action_means)
        return actions_dict, subkey

    rollout_path = build_output_path(
        config.save_rollout_path,
        "figures",
        config.algorithm_dir,
        f"rl_{config.algorithm}_{config.action_type}_{run_tag}",
    )

    if num_agents <=10:
        run_and_plot_rollout(env, action_fn, key=key, data_idx=data_idx, save_path=rollout_path)
    print(f"Saved rollout plot: {rollout_path}")

    eval_prefix = build_results_path(f"consecutive_eval_{artifact_stem}", config.algorithm_dir)
    eval_result = run_consecutive_evaluation(
        env=env,
        action_fn=action_fn,
        key=jax.random.PRNGKey(config.seed + 12345),
        num_days=int(env.data_size_eff),
        start_day=0,
        init_state_arrays=None,
        save_prefix=eval_prefix,
    )
    summary = eval_result["summary_metrics"]
    print(
        "Consecutive evaluation summary | "
        f"VoltageFreq: {summary['voltage_step_violation_frequency']:.4f} | "
        f"VoltageMag: {summary['voltage_violation_magnitude']:.4f} | "
        f"EndFreq: {summary['end_state_violation_frequency']:.4f} | "
        f"EndMag: {summary['end_state_violation_magnitude']:.4f}"
    )
    print("Done.")
