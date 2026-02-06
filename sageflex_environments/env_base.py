import jax
import jax.numpy as jnp
import numpy as onp
from jaxmarl.environments.multi_agent_env import MultiAgentEnv
import chex
from jaxmarl.environments.spaces import Box, Discrete
from flax import struct
from typing import Tuple, Optional, Dict, Union, List, Any
from functools import partial
import matplotlib.pyplot as plt
import os
import matplotlib
import pandas as pd

import sys
from pathlib import Path

# --- Imports from your modular files ---
try:
    from sageflex_environments.env_blocks import BlockBattery, BlockGen, BlockNetwork
except ModuleNotFoundError:
    # Fallback when running files directly from this folder.
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from sageflex_environments.env_blocks import BlockBattery, BlockGen, BlockNetwork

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
    soc: chex.Array        # [N]
    gen_p_prev: chex.Array # [N]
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
        agent_configs: List[Dict[str, Any]] = None,
        
        hours: int = 24,
        dt: float = 0.5,
        data_size: int = 30,
        test_prop: float = 0.2,
        mode: str = "train",
        network_seed: int = 42, 
        network_name: str = 'ieee13',
        env_params: EnvParams = EnvParams(),
        # Add discrete/continuous toggle as backup default if config is missing it
        action_type: str = "continuous",
        
        # Fallback defaults if simple initialization is desired
        num_agents: int = 3 
    ):
        # --- Local imports to avoid path issues when used standalone ---
        try:
            from sageflex_environments.env_blocks import BlockBattery, BlockGen
        except ModuleNotFoundError:
            repo_root = Path(__file__).resolve().parents[1]
            if str(repo_root) not in sys.path:
                sys.path.insert(0, str(repo_root))
            from sageflex_environments.env_blocks import BlockBattery, BlockGen

        self._BlockBattery = BlockBattery
        self._BlockGen = BlockGen

        self.env_params = env_params
        self.dt = float(dt)
        self.mode = mode
        self.hours = hours
        self.episode_length = int(round(hours / dt))
        self.network_seed = int(network_seed)
        self.network_name = network_name

        # --- 1. Agent Configuration Parsing ---
        # use default configs if none provided
        if agent_configs is None:
            agent_configs = self._get_default_configs(num_agents, action_type)
            
        self.num_agents = len(agent_configs)
        self.agents = [f"agent_{i}" for i in range(self.num_agents)]

        self.data_size = data_size
        # --- 2. Devices (Agents) ---
        self.init_devices(agent_configs, action_type)
        self._init_action_state_space()

        # --- 3. Data Profiles ---
        self._init_data_profiles(test_prop, mode)

        # --- 4. Network ---
        self.init_network()

    def _init_action_state_space(self):
        # --- 4. Spaces & Data ---
        # [CORRECTED] Extract extract spaces from REAL instances
        self.action_spaces = {
            self.agents[i]: self.all_agent_instances[i].get_action_space() 
            for i in range(self.num_agents)
        }
        
        # Obs space is currently hardcoded as standard for this environment logic
        self.observation_spaces = {a: Box(-jnp.inf, jnp.inf, (6,)) for a in self.agents}
        
    def _get_default_configs(self, num_agents, action_type):
        """Helper to create standard homogenous battery configs"""
        return [{'type': 'battery', 'capacity': 10.0, 'init_soc': 0.5, 'action_type': action_type, 'action_dim': 1} for _ in range(num_agents)]

    def init_devices(self, agent_configs: List[Dict[str, Any]], action_type: str):
        """
        Build all agent devices from configs.
        Populates:
          - all_agent_instances, batched_batteries, batched_gens
          - bat_indices, gen_indices
          - init_soc, init_gen_p
          - max_power_list, capacity_list, agent_types_list, act_dim
        """
        capacity_scaler = float(getattr(self.env_params, "capacity_scaler", 1.0))

        self.bat_indices = []
        self.gen_indices = []
        bat_objs = []
        gen_objs = []

        self.agent_types_list = []
        self.max_power_list = []
        self.capacity_list = []

        self.init_soc_list = []
        self.init_gen_p_list = []

        self.all_agent_instances = []

        for i, cfg in enumerate(agent_configs):
            a_type = cfg.get("type", "battery")
            self.agent_types_list.append(a_type)

            # Default action type from global if not in config
            act_type = cfg.get("action_type", action_type)
            act_dim = cfg.get("action_dim", 1)
            action_nbins = cfg.get("action_nbins", 5)

            if a_type == "battery":
                cap = cfg.get("capacity", 10.0) * capacity_scaler
                max_p = cfg.get("max_power", cfg.get("capacity", 10.0) * 0.5) * capacity_scaler
                init_soc = cfg.get("init_soc", 0.5) * cfg.get("capacity", 10.0) * capacity_scaler

                agent = self._BlockBattery(
                    battery_capacity=jnp.array(cap, dtype=jnp.float32),
                    max_power=jnp.array(max_p, dtype=jnp.float32),
                    charge_eff=cfg.get("charge_eff", 0.95),
                    discharge_eff=cfg.get("discharge_eff", 0.95),
                    dt=self.dt,
                    action_type=act_type,
                    action_nbins=action_nbins,
                    action_dim=act_dim,
                    sim_real="real",
                )
                bat_objs.append(agent)
                self.all_agent_instances.append(agent)

                self.init_soc_list.append(init_soc)
                self.init_gen_p_list.append(0.0)
                self.max_power_list.append(max_p)
                self.capacity_list.append(cap)
                self.bat_indices.append(i)

            elif a_type == "gen":
                p_max = cfg.get("p_max", 10.0) * capacity_scaler
                p_min = cfg.get("p_min", 0.0) * capacity_scaler
                ramp_up = cfg.get("ramp_up", cfg.get("p_max", 10.0) * 1 * self.dt) * capacity_scaler
                ramp_down = cfg.get("ramp_down", cfg.get("p_max", 10.0) * 1 * self.dt) * capacity_scaler
                init_p = cfg.get("init_p", 0.0) * capacity_scaler

                agent = self._BlockGen(
                    p_min=jnp.array(p_min, dtype=jnp.float32),
                    p_max=jnp.array(p_max, dtype=jnp.float32),
                    ramp_up=jnp.array(ramp_up, dtype=jnp.float32),
                    ramp_down=jnp.array(ramp_down, dtype=jnp.float32),
                    cost_coeff_linear=cfg.get("cost_coeff", 0.5),
                    dt=self.dt,
                    action_type=act_type,
                    action_nbins=action_nbins,
                    action_dim=act_dim,
                    sim_real="real",
                )
                gen_objs.append(agent)
                self.all_agent_instances.append(agent)

                self.init_soc_list.append(0.0)
                self.init_gen_p_list.append(init_p)
                self.max_power_list.append(p_max)
                self.capacity_list.append(p_max)
                self.gen_indices.append(i)
            else:
                raise ValueError(f"Unknown agent type: {a_type}")

        self.max_power_list = jnp.array(self.max_power_list, dtype=jnp.float32)
        self.capacity_list = jnp.array(self.capacity_list, dtype=jnp.float32)

        action_dims = [cfg.get("action_dim", 1) for cfg in agent_configs]
        if len(set(action_dims)) != 1:
            raise ValueError(
                f"All agents must currently share the same action_dim, got {action_dims}."
            )
        self.act_dim = action_dims[0]

        self.bat_indices = jnp.array(self.bat_indices, dtype=jnp.int32)
        self.gen_indices = jnp.array(self.gen_indices, dtype=jnp.int32)
        self.init_soc = jnp.array(self.init_soc_list, dtype=jnp.float32)
        self.init_gen_p = jnp.array(self.init_gen_p_list, dtype=jnp.float32)

        if len(bat_objs) > 0:
            self.batched_batteries = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *bat_objs)
        else:
            self.batched_batteries = None

        if len(gen_objs) > 0:
            self.batched_gens = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *gen_objs)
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
    
    def scaleback_action(self, actions: Dict[str, chex.Array]) -> chex.Array:
        """
        Decodes raw actions -> physical power (kW), aligned with DistNetEnv utility.
        """
        raw_action_batch = jnp.stack([actions[a] for a in self.agents]).astype(jnp.float32)
        power_vals = jnp.zeros([self.num_agents, self.act_dim], dtype=jnp.float32)

        if self.batched_batteries is not None:
            v_fn = jax.vmap(BlockBattery.decode_action, in_axes=(0, 0))
            p = v_fn(self.batched_batteries, raw_action_batch[self.bat_indices])
            power_vals = power_vals.at[self.bat_indices].set(p)

        if self.batched_gens is not None:
            v_fn = jax.vmap(BlockGen.decode_action, in_axes=(0, 0))
            p = v_fn(self.batched_gens, raw_action_batch[self.gen_indices])
            power_vals = power_vals.at[self.gen_indices].set(p)

        return power_vals
    
    def generate_price_profile_real(self) -> jnp.ndarray:
        # load the real Octopus Agile price from data/agile-half-hour-actual-rates-23-09-2025_22-10-2025.csv
        # get the location of the current file
        current_dir = os.path.dirname(os.path.abspath(__file__))
        df = pd.read_csv(os.path.join(current_dir, "data", "agile-half-hour-actual-rates-23-09-2025_22-10-2025.csv"))
        import_price = df['Agile Import price (p/kWh)'].values / 100  # convert to £/kWh
        export_price = df['Agile Export price (p/kWh)'].values / 100  # convert to £/kWh
        # convert to jnp array
        import_price = jnp.array(import_price)
        export_price = jnp.array(export_price)
        if self.dt < 0.5:
            # interpolate to higher resolution
            factor = int(round(0.5 / self.dt))
            import_price = jnp.interp(
                jnp.linspace(0, len(import_price)-1, num=len(import_price)*factor),
                jnp.arange(len(import_price)),
                import_price
            )
            export_price = jnp.interp(
                jnp.linspace(0, len(export_price)-1, num=len(export_price)*factor),
                jnp.arange(len(export_price)),
                export_price
            )
        elif self.dt > 0.5:
            # downsample to lower resolution, by averaging
            factor = int(round(self.dt / 0.5))
            import_price = jnp.array([import_price[i:i+factor].mean() for i in range(0, len(import_price), factor)])
            export_price = jnp.array([export_price[i:i+factor].mean() for i in range(0, len(export_price), factor)])

        # reshape to (episode_length * data_size,)
        import_price = import_price.reshape([-1, self.episode_length])
        export_price = export_price.reshape([-1, self.episode_length])
        # select the last self.data_size days
        import_price = import_price[-self.data_size:]
        export_price = export_price[-self.data_size:]

        # for axis 1, we need to repeat it to the number of agents
        import_price = import_price[:, None, :].repeat(self.num_agents, axis=1)
        export_price = export_price[:, None, :].repeat(self.num_agents, axis=1)
        return import_price, export_price
    
    def generate_price_profile_simple(self) -> jnp.ndarray:
        import_price = jnp.array([0.2]*5 + [0.6]*2 + [0.9]*2 + [0.6]*3 + [0.4]*3 + [0.6]*3 + [0.9]*2 + [0.6]*2 + [0.2]*2)
        import_price = jnp.repeat(import_price, int(round(1/self.dt)))
        import_price = import_price.reshape(1, 1, -1).repeat(self.data_size, axis=0).repeat(self.num_agents, axis=1) / 10
        return import_price, import_price/2

    def generate_solar_profile_simple(self) -> jnp.ndarray:
        # the output shape should be (Data, Agent, Time)
        solar_profile = jnp.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0,
                               1, 6, 10, 10, 11, 12, 11, 7,
                               2, 1, 1, 1, 1, 0.0, 0.0, 0.0]) / 12
        solar_profile = jnp.interp(jnp.linspace(0, 23, self.episode_length), jnp.arange(24), solar_profile)
        solar_scaler = self.max_power_list.reshape([1, self.num_agents, 1])
        base_curve = solar_profile.reshape([1, 1, self.episode_length])
        solar_profile = base_curve * solar_scaler

        profile_seed = int(getattr(self, "profile_seed", 42))
        key = jax.random.PRNGKey(profile_seed + 101)
        key_day, key_step = jax.random.split(key)

        # Different weather per day and agent
        day_scale = jax.random.uniform(
            key_day, shape=(self.data_size, self.num_agents, 1), minval=0.6, maxval=1.4
        )
        # Mild intra-day fluctuation
        step_scale = jax.random.uniform(
            key_step, shape=(self.data_size, self.num_agents, self.episode_length), minval=0.7, maxval=1.3
        )
        return solar_profile * day_scale * step_scale

    def generate_demand_profile_simple(self, import_price) -> jnp.ndarray:
        # the output shape should be (Data, Agent, Time)
        base_shape = import_price[0, :, :] / import_price[0, :, :].max()  # shape (Agent, Time)
        
        demand_scaler = self.solar_profile.max(axis=[0,2]) * 0.3
        demand_profile = base_shape * demand_scaler[..., None]

        profile_seed = int(getattr(self, "profile_seed", 42))
        key = jax.random.PRNGKey(profile_seed + 202)

        demand_profile = demand_profile[None, ...].repeat(self.data_size, axis=0)

        random_factors = jax.random.uniform(key, shape=demand_profile.shape, minval=0.7, maxval=1.3)
        demand_profile = demand_profile * random_factors
        
        return demand_profile
    
    def _plot_rollout(self, soc_hist, power_hist, reward_hist, solar_hist, demand_hist, substation_power_hist, v_min_hist, v_max_hist, data_idx, save_path=None, plot_voltage=True):
        """Visualize rollout with subplots where each column corresponds to one agent."""
        timesteps = onp.arange(soc_hist.shape[-1])
        T = len(timesteps)
        n_agents = self.num_agents 

        # configure matplotlib for better aesthetics
        matplotlib.rcParams.update({'font.size': 16,})

        fig, axes = plt.subplots(5, n_agents, figsize=(5 * n_agents, 12), sharex=True, squeeze=False)
        for aidx in range(n_agents):
            a_type = self.agent_types_list[aidx]
            agent_name = f"{self.agents[aidx]} ({a_type})"

            # Row 0: Prices (same for all agents)
            ax = axes[0, aidx]
            # Note: import_price has shape [Data, Agent, Time]
            ax.plot(timesteps, self.import_price[data_idx, aidx, :T], label="Import Price")
            ax.plot(timesteps, self.export_price[data_idx, aidx, :T], label="Export Price")
            ax.set_title(agent_name)
            if aidx == 0:
                ax.set_ylabel("Price (£/kWh)")
            ax.grid(True)
            if aidx == 0:
                ax.legend()

            # Row 1: Solar and Demand (per agent)
            ax = axes[1, aidx]
            ax.plot(timesteps, solar_hist[aidx, :T], label="Solar")
            ax.plot(timesteps, demand_hist[aidx, :T], label="Demand")
            if aidx == 0:
                ax.set_ylabel("Power (kW)")
                ax.legend()
            ax.grid(True)

            # Row 2: SoC
            # If battery, plot SoC; if generator, leave blank
            ax = axes[2, aidx]
            if a_type == 'battery':
                ax.step(timesteps, soc_hist[aidx, :], where="post", label="SoC")
                cap = self.capacity_list[aidx]
                ax.axhline(cap, color='r', linestyle='--', label="Max SoC")
                ax.axhline(0, color='g', linestyle='--', label="Min SoC")
                if aidx == 0:
                    ax.set_ylabel("SoC (kWh)")
                    ax.legend()
                ax.grid(True)
            else:
                # Gen Agent: Leave Blank as requested
                # Option: Hide ticks or explicitly say "No SoC", but keeping it empty is cleaner
                pass

            # Row 3: Commanded Power
            ax = axes[3, aidx]
            ax.step(timesteps, power_hist[aidx, :], where="post", label="Cmd Power")
            
            limit_p = self.max_power_list[aidx]
            
            ax.axhline(limit_p, color='r', linestyle='--', label="Max Power")
            ax.axhline(-limit_p, color='g', linestyle='--', label="Min Power")
            if aidx == 0:
                ax.set_ylabel("Power (kW)")
                ax.legend()
            ax.grid(True)

            # Row 4: Reward
            ax = axes[4, aidx]
            ax.step(timesteps, reward_hist[aidx, :T], where="post", label="Reward")
            if aidx == 0:
                ax.set_ylabel("Reward (£)")
            ax.grid(True)

        # --- Handle the bottom row spanning columns --- #
        # Clean up existing axes in last row
        bottom_row = list(axes[-1, :])
        for ax in bottom_row:
            if ax in fig.axes:
                fig.delaxes(ax)

        # Create two separate subplots at bottom: 1 for Substation, 1 for Voltage
        gs = axes[0, 0].get_gridspec()
        # Splitting the last row area into 2 parts
        ax_sub = fig.add_subplot(gs[-1, :n_agents//2+1])  
        ax_volt = fig.add_subplot(gs[-1, n_agents//2+1:])

        # Substation Plot
        ax_sub.plot(timesteps, substation_power_hist[:T], label="Substation Power")
        ax_sub.set_ylabel("Net Import (kW)")
        ax_sub.set_xlabel("Time step")
        ax_sub.grid(True)
        ax_sub.legend()

        # Voltage Plot
        # make the min max shaded area
        if plot_voltage:
            ax_volt.fill_between(timesteps, v_min_hist[:T], v_max_hist[:T], color='blue', alpha=0.3, label="Voltage Range")
            ax_volt.axhline(self.network.v_min, color='r', linestyle='--')
            ax_volt.axhline(self.network.v_max, color='r', linestyle='--')
            ax_volt.set_ylabel("Voltage (p.u.)")
            ax_volt.set_xlabel("Time step")
            ax_volt.set_title("Network Voltage Bounds")
            ax_volt.grid(True)
        else:
            pass

        plt.tight_layout()
        if save_path is None:
            # save to the file directory of the script
            save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "env_network_rollout.png")
            plt.savefig(save_path)
            print(f"\nPlot saved to {save_path}")
        else:
            plt.savefig(save_path)
            print(f"\nPlot saved to {save_path}")
        plt.show()
        return
