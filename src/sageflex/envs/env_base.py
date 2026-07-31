from typing import Any

import jax
import jax.numpy as jnp
import numpy as onp
import chex
from flax import struct

from ..data.providers import BaseEpisodeProvider
from ..jaxmarl_util.spaces import Box
from ..jaxmarl_util.multi_agent_env import MultiAgentEnv
from .env_blocks import (
    BlockBattery,
    BlockGen,
    BlockHeatPump,
    BlockNonControllableDemand,
    BlockNonControllableSolar,
)

# =============================================================================
# 1. State & Params Definition
# =============================================================================


@struct.dataclass
class EnvParams:
    """Env Hyperparameters"""

    pass


@struct.dataclass
class State:
    """Global System State"""

    t: int
    step_count: int
    soc: chex.Array  # [N]
    gen_p_prev: chex.Array  # [N]
    substation_power: float
    min_voltage: float
    max_voltage: float
    max_line_loading: float


# =============================================================================
# 2. The Abstract Base Class (The Heavy Lifter)
# =============================================================================


class SAGEflexBase(MultiAgentEnv):
    def __init__(
        self,
        # Universal Configuration Interface: List of Dicts
        agent_configs: list[dict[str, Any]] | None = None,
        hours: int = 24,
        dt: float = 0.25,
        mode: str = "train",
        network_seed: int = 42,
        network_name: str = "ieee13",
        env_params: EnvParams = EnvParams(),
        # Add discrete/continuous toggle as backup default if config is missing it
        action_type: str = "continuous",
        # Fallback defaults if simple initialization is desired
        num_devices: int = 3,
        episode_provider: BaseEpisodeProvider | None = None,
    ):
        self._BlockBattery = BlockBattery
        self._BlockGen = BlockGen
        self._BlockHeatPump = BlockHeatPump
        self._BlockNonControllableDemand = BlockNonControllableDemand
        self._BlockNonControllableSolar = BlockNonControllableSolar

        self.env_params = env_params
        self.dt = float(dt)
        self.mode = mode
        self.hours = hours
        self.episode_length = int(round(hours / dt))
        self.network_seed = int(network_seed)
        self.network_name = network_name
        self.episode_provider = episode_provider

        # --- 1. Device Configuration Parsing ---
        # use default configs if none provided
        if agent_configs is None:
            agent_configs = self._get_default_configs(num_devices, action_type)

        self.num_devices = len(agent_configs)
        self.device_agents = [f"device_{i}" for i in range(self.num_devices)]

        if self.episode_provider is None:
            raise ValueError(
                "SAGEflexBase environments require an injected episode_provider of type BaseEpisodeProvider. "
                "Set config.episode_provider before creating the trainer/env."
            )
        if int(self.episode_provider.num_devices) != self.num_devices:
            raise ValueError(
                f"EpisodeProvider has {self.episode_provider.num_devices} devices, "
                f"but the environment config has {self.num_devices}."
            )
        if int(self.episode_provider.episode_length) != self.episode_length:
            raise ValueError(
                f"EpisodeProvider episode_length={self.episode_provider.episode_length} "
                f"does not match the environment horizon {self.episode_length}."
            )

        # --- 2. Device Blocks ---
        self.init_devices(agent_configs, action_type)
        self._init_action_state_space()

        # --- 3. Data Profiles ---
        self._init_data_profiles()

        # --- 4. Network ---
        self.init_network()

    def _init_data_profiles(self):
        raise NotImplementedError(
            "Subclasses must implement _init_data_profiles to set self.import_price_profile, self.export_price_profile, self.solar_profile, self.demand_profile, self.outdoor_temp_profile."
        )

    def _init_action_state_space(self):
        # Passive demand and solar blocks have no action space.
        self.device_action_spaces = {
            self.device_agents[i]: self.all_device_instances[i].get_action_space()
            for i in self.controllable_indices_list
        }

    def _get_default_configs(self, num_devices, action_type):
        """Helper to create standard heterogeneous battery configs with random efficiency curves"""
        eta_1_chg_opts = onp.linspace(88, 92, 10)
        eta_0_chg_opts = onp.linspace(0, 60, 10)
        k_chg_opts = onp.linspace(3, 10.0, 10)
        eta_1_dis_opts = onp.linspace(88, 92, 10)
        eta_0_dis_opts = onp.linspace(20, 60, 10)
        k_dis_opts = onp.linspace(2.5, 10, 10)

        configs = []
        for _ in range(num_devices):
            configs.append(
                {
                    "type": "battery",
                    "capacity": 10.0,
                    "init_soc": 0.5,
                    "action_type": action_type,
                    "action_dim": 1,
                    "nonlinear_eff_mode": True,
                    "eta_1_chg": float(onp.random.choice(eta_1_chg_opts)),
                    "eta_0_chg": float(onp.random.choice(eta_0_chg_opts)),
                    "k_chg": float(onp.random.choice(k_chg_opts)),
                    "eta_1_dis": float(onp.random.choice(eta_1_dis_opts)),
                    "eta_0_dis": float(onp.random.choice(eta_0_dis_opts)),
                    "k_dis": float(onp.random.choice(k_dis_opts)),
                }
            )
        return configs

    def init_devices(self, agent_configs: list[dict[str, Any]], action_type: str):
        """
        Build all device blocks from configs.

        Populates:

          - all_device_instances, batched_batteries, batched_heat_pumps, batched_gens
          - bat_indices, hp_indices, gen_indices, demand_indices, solar_indices
          - controllable_indices
          - hp_setpoint_list, hp_deadband_list
          - max_power_list, capacity_list, device_types_list, act_dim
        """
        capacity_scaler = float(getattr(self.env_params, "capacity_scaler", 1.0))

        self.bat_indices = []
        self.hp_indices = []
        self.gen_indices = []
        self.demand_indices = []
        self.solar_indices = []
        self.controllable_indices_list = []
        bat_objs = []
        hp_objs = []
        gen_objs = []

        self.device_types_list = []
        self.max_power_list = []
        self.capacity_list = []
        self.hp_setpoint_list = []
        self.hp_deadband_list = []

        self.all_device_instances = []

        for i, cfg in enumerate(agent_configs):
            a_type = str(cfg["type"])
            self.device_types_list.append(a_type)

            # Default action type from global if not in config
            act_type = cfg.get("action_type", action_type)
            act_dim = cfg.get("action_dim", 1)
            action_nbins = cfg.get("action_nbins", 5)

            if a_type == "battery":
                cap = cfg.get("capacity", 10.0) * capacity_scaler
                max_p = (
                    cfg.get("max_power", cfg.get("capacity", 10.0) * 0.5)
                    * capacity_scaler
                )
                end_soc_target = cfg.get("end_soc_target", 0.5 * cap) * capacity_scaler

                agent = self._BlockBattery(
                    battery_capacity=jnp.array(cap, dtype=jnp.float32),
                    max_power=jnp.array(max_p, dtype=jnp.float32),
                    end_soc_target=jnp.array(end_soc_target, dtype=jnp.float32),
                    charge_eff=cfg.get("charge_eff", 0.95),
                    discharge_eff=cfg.get("discharge_eff", 0.95),
                    nonlinear_eff_mode=cfg.get("nonlinear_eff_mode", False),
                    eta_1_chg=cfg.get("eta_1_chg", 90.0),
                    eta_0_chg=cfg.get("eta_0_chg", 30.0),
                    k_chg=cfg.get("k_chg", 5.0),
                    eta_1_dis=cfg.get("eta_1_dis", 90.0),
                    eta_0_dis=cfg.get("eta_0_dis", 40.0),
                    k_dis=cfg.get("k_dis", 5.0),
                    soc_t_penalty_coeff=cfg.get("soc_t_penalty_coeff", 0.01),
                    soc_end_penalty_coeff=cfg.get("soc_end_penalty_coeff", 0.5),
                    dt=self.dt,
                    action_type=act_type,
                    action_nbins=action_nbins,
                    action_dim=act_dim,
                    sim_real=cfg.get("sim_real", "real"),
                )
                bat_objs.append(agent)
                self.all_device_instances.append(agent)

                self.hp_setpoint_list.append(0.0)
                self.hp_deadband_list.append(1.0)
                self.max_power_list.append(max_p)
                self.capacity_list.append(cap)
                self.bat_indices.append(i)
                self.controllable_indices_list.append(i)

            elif a_type == "heat_pump":
                p_rated = cfg.get("p_rated", 5.6) * capacity_scaler
                # Keep the reference rating in physical units (kW) so R/C autoscaling
                # remains meaningful when p_rated is globally scaled.
                p_rated_ref = cfg.get("p_rated_ref", 5.6)
                theta_r = cfg.get("theta_r", 20)
                deadband = max(float(cfg.get("deadband", 1)), 1e-3)
                end_temp_target = cfg.get("end_temp_target", theta_r)
                temp_penalty = float(
                    cfg.get(
                        "temp_t_penalty_coeff",
                        cfg.get("comfort_penalty_coeff", 1.0),
                    )
                )
                end_temp_penalty = max(
                    float(cfg.get("temp_end_penalty_coeff", temp_penalty)),
                    temp_penalty,
                )

                agent = self._BlockHeatPump(
                    c_th=cfg.get("c_th", 2.0),
                    r_th=cfg.get("r_th", 2.0),
                    p_rated=float(p_rated),
                    p_rated_ref=float(p_rated_ref),
                    cop=cfg.get("cop", 2.25),
                    theta_r=theta_r,
                    end_temp_target=end_temp_target,
                    deadband=deadband,
                    comfort_penalty_coeff=temp_penalty,
                    comfort_end_penalty_coeff=end_temp_penalty,
                    dt=self.dt,
                    action_type=act_type,
                    action_nbins=action_nbins,
                    action_dim=act_dim,
                    sim_real=cfg.get("sim_real", "real"),
                )
                hp_objs.append(agent)
                self.all_device_instances.append(agent)

                self.hp_setpoint_list.append(theta_r)
                self.hp_deadband_list.append(deadband)
                self.max_power_list.append(p_rated)
                self.capacity_list.append(p_rated)
                self.hp_indices.append(i)
                self.controllable_indices_list.append(i)

            elif a_type == "gen":
                p_max = cfg.get("p_max", 10.0) * capacity_scaler
                p_min = cfg.get("p_min", 0.0) * capacity_scaler
                ramp_up = cfg.get("ramp_up", 1.0)
                ramp_down = cfg.get("ramp_down", 1.0)

                agent = self._BlockGen(
                    p_min=jnp.array(p_min, dtype=jnp.float32),
                    p_max=jnp.array(p_max, dtype=jnp.float32),
                    ramp_up=jnp.array(ramp_up, dtype=jnp.float32),
                    ramp_down=jnp.array(ramp_down, dtype=jnp.float32),
                    ramp_penalty_coeff=cfg.get("ramp_penalty_coeff", 1.0),
                    # cost_coeff_linear=cfg.get("cost_coeff", 0.05),
                    # cost_coeff_quad=cfg.get("cost_coeff_quad", 0.01),
                    dt=self.dt,
                    action_type=act_type,
                    action_nbins=action_nbins,
                    action_dim=act_dim,
                    sim_real=cfg.get("sim_real", "real"),
                )
                gen_objs.append(agent)
                self.all_device_instances.append(agent)

                self.hp_setpoint_list.append(0.0)
                self.hp_deadband_list.append(1.0)
                self.max_power_list.append(p_max)
                self.capacity_list.append(p_max)
                self.gen_indices.append(i)
                self.controllable_indices_list.append(i)

            elif a_type in {"demand", "solar"}:
                if a_type == "demand":
                    passive_block = self._BlockNonControllableDemand()
                    self.demand_indices.append(i)
                else:
                    passive_block = self._BlockNonControllableSolar()
                    self.solar_indices.append(i)
                self.all_device_instances.append(passive_block)
                self.hp_setpoint_list.append(0.0)
                self.hp_deadband_list.append(1.0)
                self.max_power_list.append(0.0)
                self.capacity_list.append(0.0)
            else:
                raise ValueError(f"Unknown agent type: {a_type}")

        self.max_power_list = jnp.array(self.max_power_list, dtype=jnp.float32)
        self.capacity_list = jnp.array(self.capacity_list, dtype=jnp.float32)
        action_dims = [
            agent_configs[index].get("action_dim", 1)
            for index in self.controllable_indices_list
        ]
        if len(set(action_dims)) != 1:
            raise ValueError(
                "All controllable devices must share the same action_dim, "
                f"got {action_dims}."
            )
        if not action_dims:
            raise ValueError("At least one controllable device must be configured.")
        self.act_dim = action_dims[0]

        control_position = {
            device_index: position
            for position, device_index in enumerate(self.controllable_indices_list)
        }
        self.bat_control_positions = jnp.asarray(
            [control_position[index] for index in self.bat_indices],
            dtype=jnp.int32,
        )
        self.hp_control_positions = jnp.asarray(
            [control_position[index] for index in self.hp_indices],
            dtype=jnp.int32,
        )
        self.gen_control_positions = jnp.asarray(
            [control_position[index] for index in self.gen_indices],
            dtype=jnp.int32,
        )
        self.num_controllable_devices = len(self.controllable_indices_list)
        self.bat_indices = jnp.asarray(self.bat_indices, dtype=jnp.int32)
        self.hp_indices = jnp.asarray(self.hp_indices, dtype=jnp.int32)
        self.gen_indices = jnp.asarray(self.gen_indices, dtype=jnp.int32)
        self.demand_indices = jnp.array(self.demand_indices, dtype=jnp.int32)
        self.solar_indices = jnp.array(self.solar_indices, dtype=jnp.int32)
        self.controllable_indices = jnp.array(
            self.controllable_indices_list,
            dtype=jnp.int32,
        )
        self.hp_setpoint_list = jnp.array(self.hp_setpoint_list, dtype=jnp.float32)
        self.hp_deadband_list = jnp.array(self.hp_deadband_list, dtype=jnp.float32)

        if len(bat_objs) > 0:
            self.batched_batteries = jax.tree_util.tree_map(
                lambda *xs: jnp.stack(xs), *bat_objs
            )
        else:
            self.batched_batteries = None

        if len(hp_objs) > 0:
            self.batched_heat_pumps = jax.tree_util.tree_map(
                lambda *xs: jnp.stack(xs), *hp_objs
            )
        else:
            self.batched_heat_pumps = None

        if len(gen_objs) > 0:
            self.batched_gens = jax.tree_util.tree_map(
                lambda *xs: jnp.stack(xs), *gen_objs
            )
        else:
            self.batched_gens = None

    def init_network(self):
        """
        Build network block. Subclasses can override, or set:
          - self.network_cls
          - self.network_kwargs
        """
        network_cls = getattr(self, "network_cls", None)
        if network_cls is None:
            raise ValueError("network_cls must be set before init_network().")
        network_kwargs = getattr(self, "network_kwargs", {})
        self.network = network_cls.create(**network_kwargs)

    # Common Helpers
    def action_space(self, agent: str) -> Box:
        return self.action_spaces[agent]

    def scaleback_action(self, actions: dict[str, chex.Array]) -> chex.Array:
        """
        Decodes raw actions -> physical power (kW), aligned with DistNetEnv utility.
        """
        controlled_actions = jnp.stack(
            [actions[self.device_agents[i]] for i in self.controllable_indices_list]
        ).astype(jnp.float32)
        raw_action_batch = jnp.zeros(
            (self.num_devices, *controlled_actions.shape[1:]),
            dtype=jnp.float32,
        ).at[self.controllable_indices].set(
            controlled_actions
        )
        power_vals = jnp.zeros([self.num_devices, self.act_dim], dtype=jnp.float32)

        if self.batched_batteries is not None:
            v_fn = jax.vmap(BlockBattery.decode_action, in_axes=(0, 0))
            p = v_fn(self.batched_batteries, raw_action_batch[self.bat_indices])
            power_vals = power_vals.at[self.bat_indices].set(p)

        if self.batched_heat_pumps is not None:
            v_fn = jax.vmap(BlockHeatPump.decode_action, in_axes=(0, 0))
            p = v_fn(self.batched_heat_pumps, raw_action_batch[self.hp_indices])
            power_vals = power_vals.at[self.hp_indices].set(p)

        if self.batched_gens is not None:
            v_fn = jax.vmap(BlockGen.decode_action, in_axes=(0, 0))
            p = v_fn(self.batched_gens, raw_action_batch[self.gen_indices])
            power_vals = power_vals.at[self.gen_indices].set(p)

        return power_vals
