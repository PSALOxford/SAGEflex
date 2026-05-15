import os
from typing import Any

import jax
import jax.numpy as jnp
import numpy as onp
import chex
from flax import struct
import matplotlib.pyplot as plt
import matplotlib

from ..data.providers import BaseEpisodeProvider
from ..jaxmarl_util.spaces import Box
from ..jaxmarl_util.multi_agent_env import MultiAgentEnv
from .env_blocks import BlockBattery, BlockGen, BlockHeatPump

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

    data_idx: int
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
        data_size: int = 30,
        test_prop: float = 0.2,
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

        self.data_size = data_size

        if self.episode_provider is None:
            raise ValueError(
                "SAGEflexBase environments require an injected episode_provider of type BaseEpisodeProvider. "
                "Set config.episode_provider before creating the trainer/env."
            )

        # --- 2. Device Blocks ---
        self.init_devices(agent_configs, action_type)
        self._init_action_state_space()

        # --- 3. Data Profiles ---
        self._init_data_profiles(test_prop, mode)

        # --- 4. Network ---
        self.init_network()

    def _init_data_profiles(self, test_prop, mode):
        raise NotImplementedError(
            "Subclasses must implement _init_data_profiles to set self.import_price_profile, self.export_price_profile, self.solar_profile, self.demand_profile, self.outdoor_temp_profile."
        )

    def _init_action_state_space(self):
        # --- 4. Device-level spaces used by concrete subclasses ---
        self.device_action_spaces = {
            self.device_agents[i]: self.all_device_instances[i].get_action_space()
            for i in range(self.num_devices)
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
          - bat_indices, hp_indices, gen_indices
          - hp_setpoint_list, hp_deadband_list
          - per-device penalty coeff vectors:
              soc_t_penalty_coeff, soc_end_penalty_coeff,
              ramp_penalty_coeff, temp_t_penalty_coeff, temp_end_penalty_coeff
          - max_power_list, capacity_list, device_types_list, act_dim
        """
        capacity_scaler = float(getattr(self.env_params, "capacity_scaler", 1.0))
        default_soc_t = float(getattr(self.env_params, "soc_t_penalty_coeff", 0.01))
        default_soc_end = float(getattr(self.env_params, "soc_end_penalty_coeff", 0.5))
        default_ramp = float(getattr(self.env_params, "ramp_penalty_coeff", 1.0))
        default_temp_t = float(getattr(self.env_params, "temp_t_penalty_coeff", 1.0))
        default_temp_end_raw = float(
            getattr(self.env_params, "temp_end_penalty_coeff", default_temp_t)
        )
        default_temp_end = max(default_temp_end_raw, default_temp_t)

        self.bat_indices = []
        self.hp_indices = []
        self.gen_indices = []
        bat_objs = []
        hp_objs = []
        gen_objs = []

        self.device_types_list = []
        self.max_power_list = []
        self.capacity_list = []
        self.solar_scaler_list = []

        self.hp_setpoint_list = []
        self.hp_deadband_list = []
        self.soc_t_penalty_coeff_list = []
        self.soc_end_penalty_coeff_list = []
        self.ramp_penalty_coeff_list = []
        self.temp_t_penalty_coeff_list = []
        self.temp_end_penalty_coeff_list = []

        self.all_device_instances = []

        for i, cfg in enumerate(agent_configs):
            raw_type = cfg.get("type", "battery")
            a_type = "heat_pump" if raw_type == "heatpump" else raw_type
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
                self.solar_scaler_list.append(cfg.get("solar_scaler", 1.0))
                self.soc_t_penalty_coeff_list.append(
                    float(cfg.get("soc_t_penalty_coeff", default_soc_t))
                )
                self.soc_end_penalty_coeff_list.append(
                    float(cfg.get("soc_end_penalty_coeff", default_soc_end))
                )
                self.ramp_penalty_coeff_list.append(0.0)
                self.temp_t_penalty_coeff_list.append(0.0)
                self.temp_end_penalty_coeff_list.append(0.0)
                self.bat_indices.append(i)

            elif a_type == "heat_pump":
                p_rated = cfg.get("p_rated", 5.6) * capacity_scaler
                # Keep the reference rating in physical units (kW) so R/C autoscaling
                # remains meaningful when p_rated is globally scaled.
                p_rated_ref = cfg.get("p_rated_ref", 5.6)
                theta_r = cfg.get("theta_r", 20)
                deadband = max(float(cfg.get("deadband", 1)), 1e-3)
                end_temp_target = cfg.get("end_temp_target", theta_r)

                agent = self._BlockHeatPump(
                    c_th=cfg.get("c_th", 2.0),
                    r_th=cfg.get("r_th", 2.0),
                    p_rated=float(p_rated),
                    p_rated_ref=float(p_rated_ref),
                    cop=cfg.get("cop", 2.25),
                    theta_r=theta_r,
                    end_temp_target=end_temp_target,
                    deadband=deadband,
                    comfort_penalty_coeff=cfg.get("comfort_penalty_coeff", 1.0),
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
                self.solar_scaler_list.append(cfg.get("solar_scaler", 1.0))
                self.soc_t_penalty_coeff_list.append(0.0)
                self.soc_end_penalty_coeff_list.append(0.0)
                self.ramp_penalty_coeff_list.append(0.0)
                hp_temp_t = float(cfg.get("temp_t_penalty_coeff", default_temp_t))
                hp_temp_end = float(cfg.get("temp_end_penalty_coeff", default_temp_end))
                hp_temp_end = max(hp_temp_end, hp_temp_t)
                self.temp_t_penalty_coeff_list.append(hp_temp_t)
                self.temp_end_penalty_coeff_list.append(hp_temp_end)
                self.hp_indices.append(i)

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
                self.solar_scaler_list.append(cfg.get("solar_scaler", 1.0))
                self.soc_t_penalty_coeff_list.append(0.0)
                self.soc_end_penalty_coeff_list.append(0.0)
                self.ramp_penalty_coeff_list.append(
                    float(cfg.get("ramp_penalty_coeff", default_ramp))
                )
                self.temp_t_penalty_coeff_list.append(0.0)
                self.temp_end_penalty_coeff_list.append(0.0)
                self.gen_indices.append(i)
            else:
                raise ValueError(f"Unknown agent type: {a_type}")

        self.max_power_list = jnp.array(self.max_power_list, dtype=jnp.float32)
        self.capacity_list = jnp.array(self.capacity_list, dtype=jnp.float32)
        self.solar_scaler_list = jnp.array(self.solar_scaler_list, dtype=jnp.float32)

        action_dims = [cfg.get("action_dim", 1) for cfg in agent_configs]
        if len(set(action_dims)) != 1:
            raise ValueError(
                f"All agents must currently share the same action_dim, got {action_dims}."
            )
        self.act_dim = action_dims[0]

        self.bat_indices = jnp.array(self.bat_indices, dtype=jnp.int32)
        self.hp_indices = jnp.array(self.hp_indices, dtype=jnp.int32)
        self.gen_indices = jnp.array(self.gen_indices, dtype=jnp.int32)
        self.hp_setpoint_list = jnp.array(self.hp_setpoint_list, dtype=jnp.float32)
        self.hp_deadband_list = jnp.array(self.hp_deadband_list, dtype=jnp.float32)
        self.soc_t_penalty_coeff = jnp.array(
            self.soc_t_penalty_coeff_list, dtype=jnp.float32
        )
        self.soc_end_penalty_coeff = jnp.array(
            self.soc_end_penalty_coeff_list, dtype=jnp.float32
        )
        self.ramp_penalty_coeff = jnp.array(
            self.ramp_penalty_coeff_list, dtype=jnp.float32
        )
        self.temp_t_penalty_coeff = jnp.array(
            self.temp_t_penalty_coeff_list, dtype=jnp.float32
        )
        self.temp_end_penalty_coeff = jnp.array(
            self.temp_end_penalty_coeff_list, dtype=jnp.float32
        )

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
        raw_action_batch = jnp.stack([actions[a] for a in self.device_agents]).astype(
            jnp.float32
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

    def generate_price_profile_simple(self) -> tuple[jnp.ndarray, jnp.ndarray]:
        import_price = jnp.array(
            [0.2] * 5
            + [0.6] * 2
            + [0.9] * 2
            + [0.6] * 3
            + [0.4] * 3
            + [0.6] * 3
            + [0.9] * 2
            + [0.6] * 2
            + [0.2] * 2
        )
        import_price = jnp.repeat(import_price, int(round(1 / self.dt)))
        import_price = (
            import_price.reshape(1, 1, -1)
            .repeat(self.data_size, axis=0)
            .repeat(self.num_devices, axis=1)
            / 3
        )
        return import_price, import_price / 2

    def generate_solar_profile_simple(self) -> jnp.ndarray:
        # the output shape should be (Data, Agent, Time)
        solar_profile = (
            jnp.array(
                [
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0,
                    0,
                    1,
                    6,
                    10,
                    10,
                    11,
                    12,
                    11,
                    7,
                    2,
                    1,
                    1,
                    1,
                    1,
                    0.0,
                    0.0,
                    0.0,
                ]
            )
            / 12
        )
        solar_profile = jnp.interp(
            jnp.linspace(0, 23, self.episode_length), jnp.arange(24), solar_profile
        )
        solar_scaler = self.max_power_list.reshape([1, self.num_devices, 1]) * 1
        base_curve = solar_profile.reshape([1, 1, self.episode_length])
        solar_profile = base_curve * solar_scaler

        profile_seed = int(getattr(self, "profile_seed", 42))
        key = jax.random.PRNGKey(profile_seed + 101)
        key_day, key_step = jax.random.split(key)

        # Different weather per day and device
        day_scale = jax.random.uniform(
            key_day, shape=(self.data_size, self.num_devices, 1), minval=0.6, maxval=1.4
        )
        # Mild intra-day fluctuation
        step_scale = jax.random.uniform(
            key_step,
            shape=(self.data_size, self.num_devices, self.episode_length),
            minval=0.7,
            maxval=1.3,
        )
        return solar_profile * day_scale * step_scale

    def _plot_rollout(
        self,
        soc_hist,
        power_hist,
        solar_hist,
        demand_hist,
        substation_power_hist,
        v_min_A_hist,
        v_max_A_hist,
        v_min_B_hist,
        v_max_B_hist,
        v_min_C_hist,
        v_max_C_hist,
        data_idx,
        save_path=None,
        plot_voltage=True,
        indoor_temp_hist=None,
    ):
        """Visualize rollout with subplots where each column corresponds to one device."""
        timesteps = onp.arange(soc_hist.shape[-1])
        T = len(timesteps)
        n_devices = self.num_devices

        # configure matplotlib for better aesthetics
        matplotlib.rcParams.update(
            {
                "font.size": 16,
            }
        )

        fig, axes = plt.subplots(
            5, n_devices, figsize=(5 * n_devices, 12), sharex=True, squeeze=False
        )
        for aidx in range(n_devices):
            a_type = self.device_types_list[aidx]
            if (
                hasattr(self, "device_display_names")
                and len(getattr(self, "device_display_names")) == n_devices
            ):
                device_name = str(self.device_display_names[aidx])
            elif hasattr(self, "agents") and len(getattr(self, "agents")) == n_devices:
                device_name = f"{self.agents[aidx]} ({a_type})"
            else:
                device_name = f"{self.device_agents[aidx]} ({a_type})"

            # Row 0: Prices (same for all devices)
            ax = axes[0, aidx]
            # Note: import_price has shape [Data, Device, Time]
            ax.plot(
                timesteps, self.import_price[data_idx, aidx, :T], label="Import Price"
            )
            ax.plot(
                timesteps, self.export_price[data_idx, aidx, :T], label="Export Price"
            )
            ax.set_title(device_name)
            if aidx == 0:
                ax.set_ylabel("Price (£/kWh)")
            ax.grid(True)
            if aidx == 0:
                ax.legend()

            # Row 1: Solar and Demand (per device)
            ax = axes[1, aidx]
            ax.plot(timesteps, solar_hist[aidx, :T], label="Solar")
            ax.plot(timesteps, demand_hist[aidx, :T], label="Demand")
            if aidx == 0:
                ax.set_ylabel("Power (kW)")
                ax.legend()
            ax.grid(True)

            # Row 2: Resource state
            ax = axes[2, aidx]
            if a_type == "battery":
                ax.step(timesteps, soc_hist[aidx, :], where="post", label="SoC")
                cap = self.capacity_list[aidx]
                ax.axhline(cap, color="r", linestyle="--", label="Max SoC")
                ax.axhline(0, color="g", linestyle="--", label="Min SoC")
                if aidx == 0:
                    ax.set_ylabel("SoC (kWh)")
                    # ax.legend()
                ax.grid(True)
            elif a_type == "heat_pump":
                if indoor_temp_hist is not None:
                    temp_series = indoor_temp_hist[aidx, :]
                else:
                    # Backward-compat fallback when older callers only pass soc_hist.
                    temp_series = soc_hist[aidx, :]
                ax.step(timesteps, temp_series, where="post", label="Indoor Temp")
                setpoint = float(self.hp_setpoint_list[aidx])
                deadband = float(self.hp_deadband_list[aidx])
                ax.axhline(setpoint, color="r", linestyle="--", label="Setpoint")
                ax.axhline(
                    setpoint + deadband,
                    color="gray",
                    linestyle="--",
                    label="Upper Band",
                )
                ax.axhline(
                    setpoint - deadband,
                    color="gray",
                    linestyle="--",
                    label="Lower Band",
                )
                if aidx == 0:
                    ax.set_ylabel("Indoor Temp (degC)")
                    # ax.legend()
                ax.grid(True)
            else:
                pass

            # Row 3: Commanded Power
            ax = axes[3, aidx]
            if a_type == "battery":
                limit_p = self.max_power_list[aidx]
                min_p = -limit_p
                max_p = limit_p
            elif a_type == "heat_pump":
                max_p = self.max_power_list[aidx]
                min_p = 0.0
            elif a_type == "gen":
                # Decode mapping uses [p_min, p_max] for generators.
                gen_obj = self.all_device_instances[aidx]
                min_p = float(jnp.asarray(gen_obj.p_min).reshape(-1)[0])
                max_p = float(jnp.asarray(gen_obj.p_max).reshape(-1)[0])
            else:
                limit_p = self.max_power_list[aidx]
                min_p = -limit_p
                max_p = limit_p

            ax.axhline(max_p, color="r", linestyle="--", label="Max Power")
            ax.axhline(min_p, color="g", linestyle="--", label="Min Power")
            ax.step(
                timesteps,
                power_hist[aidx, :],
                where="post",
                label="Actual Power",
                zorder=3,
            )
            if aidx == 0:
                ax.set_ylabel("Power (kW)")
                # ax.legend()
            ax.grid(True)

        # --- Handle the bottom row spanning columns --- #
        # Clean up existing axes in last row
        bottom_row = list(axes[-1, :])
        for ax in bottom_row:
            if ax in fig.axes:
                fig.delaxes(ax)

        # Create three separate subplots at bottom: Phase A, Phase B, Phase C Voltages
        gs = axes[0, 0].get_gridspec()
        sub_gs = gs[-1, :].subgridspec(1, 3)
        ax_volt_a = fig.add_subplot(sub_gs[0, 0])
        ax_volt_b = fig.add_subplot(sub_gs[0, 1])
        ax_volt_c = fig.add_subplot(sub_gs[0, 2])

        # Voltage Plot
        if plot_voltage:
            # Phase A
            ax_volt_a.fill_between(
                timesteps,
                v_min_A_hist[:T],
                v_max_A_hist[:T],
                color="blue",
                alpha=0.3,
                label="Voltage Range",
            )
            ax_volt_a.axhline(self.network.v_min, color="r", linestyle="--")
            ax_volt_a.axhline(self.network.v_max, color="r", linestyle="--")
            ax_volt_a.set_ylabel("Phase A (p.u.)")
            ax_volt_a.set_xlabel("Time step")
            ax_volt_a.grid(True)

            # Phase B
            ax_volt_b.fill_between(
                timesteps,
                v_min_B_hist[:T],
                v_max_B_hist[:T],
                color="green",
                alpha=0.3,
                label="Voltage Range",
            )
            ax_volt_b.axhline(self.network.v_min, color="r", linestyle="--")
            ax_volt_b.axhline(self.network.v_max, color="r", linestyle="--")
            ax_volt_b.set_ylabel("Phase B (p.u.)")
            ax_volt_b.set_xlabel("Time step")
            ax_volt_b.grid(True)

            # Phase C
            ax_volt_c.fill_between(
                timesteps,
                v_min_C_hist[:T],
                v_max_C_hist[:T],
                color="orange",
                alpha=0.3,
                label="Voltage Range",
            )
            ax_volt_c.axhline(self.network.v_min, color="r", linestyle="--")
            ax_volt_c.axhline(self.network.v_max, color="r", linestyle="--")
            ax_volt_c.set_ylabel("Phase C (p.u.)")
            ax_volt_c.set_xlabel("Time step")
            ax_volt_c.grid(True)

        plt.tight_layout()
        if save_path is None:
            # save to the file directory of the script
            save_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "figures",
                "env_network_rollout.png",
            )
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path)
            print(f"\nPlot saved to {save_path}")
        else:
            plt.savefig(save_path)
            print(f"\nPlot saved to {save_path}")
        plt.show()
        return
