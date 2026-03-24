"""
distnet_env.py
The Coordinator Environment that intergrates different environment blocks.
Supports Heterogeneous blocks (Batteries + Heat Pumps + Generators) using Stacked Vectorization.
"""

import jax
import jax.numpy as jnp
import numpy as onp
import chex
from flax import struct
from typing import Any, Literal
from functools import partial

from .env_blocks import BlockBattery, BlockGen, BlockHeatPump, BlockNetwork
from .env_base import SAGEflexBase

# --- Configuration & State Definitions ---

DEFAULT_PROPORTIONS = [1/3, 1/3, 1/3]

@struct.dataclass
class EnvParams:
    """Contain all required hyperparameters"""
    # Network Constraints
    line_amp_limit: float = 300.0  
    v_min: float = 0.95
    v_max: float = 1.05
    
    # Global Rewards
    softmax_temperature: float = 5.0 # used for more/less aggressive reward sharing based on net load contribution
    capacity_scaler: float | None = None


_AUTO_CAPACITY_SCALER_RULES = {
    ("ieee13", 0.97, "default"): 60,
    ("ieee13", 0.95, "default"): 80, # default is 10
    ("eulv_reduced", 0.97, "default"): 0.40, # default is 100
    ("eulv_reduced", 0.95, "default"): 0.60,
    ("eulv_reduced", 0.95, "1000_plus"): 0.09,
    ("ieee123", 0.95, "default"): 15,
    ("ieee123", 0.95, "1000_plus"): 1.5,
}

@struct.dataclass
class State:
    """
    Global System State.
    For agents that don't use a specific field, it serves as padding.
    """
    data_idx: int         
    t: int                 
    step_count: int        
    soc: chex.Array        
    indoor_temp: chex.Array
    gen_p_prev: chex.Array 
    outdoor_temp: chex.Array
    substation_power: chex.Array 
    v_min_A: float
    v_max_A: float
    v_min_B: float
    v_max_B: float
    v_min_C: float
    v_max_C: float
    max_line_loading: float 
    demand: chex.Array 
    solar: chex.Array 
    p_imp: chex.Array 
    p_exp: chex.Array 
    episode_length: int 
    # --- Penalty Coefficients ---
    soc_t_penalty_coeff: float = 0.0
    soc_end_penalty_coeff: float = 0.0
    ramp_penalty_coeff: float = 0.0
    temp_t_penalty_coeff: float = 0.0
    temp_end_penalty_coeff: float = 0.0
    voltage_penalty_coeff: float = 0.0

class DistNetEnv(SAGEflexBase):
    @staticmethod
    def _resolve_capacity_scaler(
        env_params: EnvParams,
        network_name: str,
        num_agents: int,
    ) -> EnvParams:
        if env_params.capacity_scaler is not None:
            return env_params

        v_min_key = round(float(env_params.v_min), 2)
        agent_bucket = "1000_plus" if int(num_agents) >= 1000 else "default"
        rule_key = (str(network_name), v_min_key, agent_bucket)
        fallback_key = (str(network_name), v_min_key, "default")

        capacity_scaler = _AUTO_CAPACITY_SCALER_RULES.get(rule_key)
        if capacity_scaler is None:
            capacity_scaler = _AUTO_CAPACITY_SCALER_RULES.get(fallback_key)
        if capacity_scaler is None:
            raise ValueError(
                "No automatic capacity_scaler rule for " +
                f"network_name={network_name!r}, v_min={float(env_params.v_min):.3f}, num_agents={int(num_agents)}. " +
                "Set EnvParams(capacity_scaler=...) explicitly or add a rule."
            )
        return env_params.replace(capacity_scaler=float(capacity_scaler))

    @staticmethod
    def _largest_remainder_counts(num_agents: int, proportions: list[float]=DEFAULT_PROPORTIONS) -> list[int]:
        "Implements the largest remainder method to allocate num_agents according to the given proportions"
        if num_agents <= 0:
            raise ValueError(f"num_agents must be positive, got {num_agents}")

        targets = onp.array(proportions, dtype=onp.float32) * float(num_agents)
        counts = onp.floor(targets).astype(onp.int32)
        remainder = int(num_agents - int(counts.sum()))
        fractions = targets - counts
        order = sorted(range(len(proportions)), key=lambda idx: (-fractions[idx], idx))
        for i in range(remainder):
            counts[order[i % len(order)]] += 1
        return [int(x) for x in counts.tolist()]

    def __init__(
        self,
        agent_configs: list[dict[str, Any]] | None = None,
        
        hours: int = 24,
        dt: float = 0.25,
        data_size: int = 30,
        test_prop: float = 0.2,
        mode: str = "train",
        network_seed: int = 42, 
        network_name: str = 'ieee13',
        env_params: EnvParams = EnvParams(),
        # Add discrete/continuous toggle as backup default if config is missing it
        action_type: str = "continuous",
        action_nbins: int = 5,
        
        # Fallback defaults if simple initialization is desired
        num_agents: int = 3 
    ):
        resolved_num_agents = len(agent_configs) if agent_configs is not None else num_agents
        env_params = self._resolve_capacity_scaler(
            env_params=env_params,
            network_name=network_name,
            num_agents=resolved_num_agents,
        )
        self.env_params = env_params
        self.profile_seed = int(network_seed)
        if agent_configs is None:
            agent_configs = self._build_mixed_agent_configs(
                num_agents=num_agents,
                action_type=action_type,
                action_nbins=action_nbins,
                dt=dt,
                hours=hours
            )
        self.agent_configs = agent_configs

        # Network config for base init_network()
        self.network_cls = BlockNetwork
        self.network_kwargs = dict(
            network_name=network_name,
            num_agents=len(self.agent_configs) if self.agent_configs is not None else num_agents,
            seed=network_seed,
            v_min=env_params.v_min,
            v_max=env_params.v_max,
            i_limit=env_params.line_amp_limit,
            episode_length=int(round(hours / dt))
        )

        super().__init__(
            agent_configs=self.agent_configs,
            hours=hours,
            dt=dt,
            data_size=data_size,
            test_prop=test_prop,
            mode=mode,
            network_seed=self.profile_seed,
            action_type=action_type,
            num_agents=num_agents,
            env_params=env_params
        )
        
        # Determine PF Method based on Mode
        if self.mode == 'train':
            # Use the default differentiable method configured in the network class
            # (or we could expose a config for this)
            self.pf_method = None 
        else:
            # Test mode: Use standard fast power flow (no gradients, while_loop)
            self.pf_method = 'no_grad'

        ## init some useful features for the observation
        self.is_bat = jnp.zeros(self.num_agents, dtype=jnp.float32)
        if self.batched_batteries is not None:
            self.is_bat = self.is_bat.at[self.bat_indices].set(1.0)
            
        self.is_hp = jnp.zeros(self.num_agents, dtype=jnp.float32)
        if self.batched_heat_pumps is not None:
            self.is_hp = self.is_hp.at[self.hp_indices].set(1.0)
            
        self.is_gen = jnp.zeros(self.num_agents, dtype=jnp.float32)
        if self.batched_gens is not None:
            self.is_gen = self.is_gen.at[self.gen_indices].set(1.0)
    
    def _build_mixed_agent_configs(
        self,
        num_agents: int,
        action_type: str = "continuous",
        action_nbins: int = 5,
        dt: float = 0.5,
        hours: int = 24,
        configs: dict[str, Any] | None= None,
        n_bat: int | None = None,
        n_hp: int | None = None,
        n_gen: int | None = None,
    ) -> list[dict[str, Any]]:
        
        if configs is not None:
            self.n_bat = n_bat
            self.n_hp = n_hp
            self.n_gen = n_gen
            return configs
            
        else:
            n_bat, n_hp, n_gen = DistNetEnv._largest_remainder_counts(num_agents, proportions=(1 / 3, 1 / 3, 1 / 3))
            self.n_bat = n_bat
            self.n_hp = n_hp
            self.n_gen = n_gen

            episode_length = int(round(hours / dt))

            configs: list[dict[str, Any]] = []

            rng = onp.random.default_rng(seed=42)

            for _ in range(n_bat):
                capacity = 10.0 * rng.uniform(0.7, 1.3) # add some randomization to make it more interesting
                max_power = 0.5 * capacity # 0.5 C-rate
                solar_scaler = 0.5 if _%2==0 else 1.5
                bat_cfg = {
                    "type": "battery",
                    "capacity": capacity,
                    "max_power": max_power,
                    "end_soc_target": 0.5 * capacity, # target 50% SoC at end of episode
                    "solar_scaler": solar_scaler,
                    "action_type": action_type,
                    "action_nbins": action_nbins,
                    "action_dim": 1,
                    "nonlinear_eff_mode": False,
                    "dt": dt,
                    "episode_length": episode_length
                }
                configs.append(bat_cfg)

            for _ in range(n_hp):
                p_rated = 5.6 * rng.uniform(0.7, 1.3)
                solar_scaler = 0.5 if _%2==0 else 1.5

                hp_cfg = {
                    "type": "heat_pump",
                    "p_rated": p_rated,
                    "p_rated_ref": 5.6,
                    "c_th": 2.0,
                    "r_th": 5.0, # we increased this to model a stronger thermal insulation
                    "cop": 2.25,
                    "theta_r": 20.0,
                    "end_temp_target": 20.0,
                    "deadband": 1.0,
                    "temp_t_penalty_coeff": 1.0,
                    "temp_end_penalty_coeff": 2.0,
                    "solar_scaler": solar_scaler,
                    "action_type": action_type,
                    "action_nbins": action_nbins,
                    "action_dim": 1,
                    "sim_real": "real",
                    "dt": dt,
                    "episode_length": episode_length
                }
                configs.append(hp_cfg)
            
            for _ in range(n_gen):
                p_max = 5.0 * rng.uniform(0.7, 1.3)
                p_min = p_max * 0.2
                solar_scaler = 0.5 if _%2==0 else 1.5
                gen_cfg = {
                    "type": "gen",
                    "p_max": p_max,
                    "p_min": p_min,
                    "ramp_up": 0.5, # 0.5 is 50 % per hour
                    "ramp_down": 0.5, # 0.5 is 50 % per hour
                    "solar_scaler": solar_scaler,
                    "action_type": action_type,
                    "action_nbins": action_nbins,
                    "action_dim": 1,
                    "dt": dt,
                    "episode_length": episode_length
                }
                configs.append(gen_cfg)

            return configs

    def _init_data_profiles(self, test_prop: float, mode: Literal["train", "operation"]):
        """Load Data"""
        # self.import_price, self.export_price = self.generate_price_profile_simple()
        # self.solar_profile = self.generate_solar_profile_simple()
        # self.demand_profile = self.generate_demand_profile_simple(self.import_price)
        # self.outdoor_temp_profile = self.generate_outdoor_temperature_profile_oxford()

        self.import_price, self.export_price = self.generate_price_profile_real()
        self.solar_profile = self.generate_solar_profile_real()
        self.demand_profile = self.generate_demand_profile_real()
        self.outdoor_temp_profile = self.generate_outdoor_temperature_profile_real()
        
        # Casting
        self.import_price = self.import_price.astype(jnp.float32)
        self.export_price = self.export_price.astype(jnp.float32)
        self.solar_profile = self.solar_profile.astype(jnp.float32)
        self.demand_profile = self.demand_profile.astype(jnp.float32)
        self.outdoor_temp_profile = self.outdoor_temp_profile.astype(jnp.float32)

        self.train_size = int((1 - test_prop) * self.data_size)
        self.test_size = self.data_size - self.train_size

        # shuffle the dataset, ablation study for the impact of chronological impact on OOD performance
        # key = jax.random.PRNGKey(self.profile_seed)
        # perm = jax.random.permutation(key, self.data_size)
        # self.import_price = self.import_price[perm]
        # self.export_price = self.export_price[perm]
        # self.solar_profile = self.solar_profile[perm]
        # self.demand_profile = self.demand_profile[perm]
        # self.outdoor_temp_profile = self.outdoor_temp_profile[perm]

        # get data normalisor to normalise key features
        norm_data_id = slice(0, self.train_size)
        # use min max normalisation
        self.import_price_max = self.import_price[norm_data_id].max()
        self.import_price_min = self.import_price[norm_data_id].min()
        self.export_price_max = self.export_price[norm_data_id].max()
        self.export_price_min = self.export_price[norm_data_id].min()
        
        net_demand = self.demand_profile[norm_data_id] - self.solar_profile[norm_data_id]
        self.net_demand_max = net_demand.max(axis=(0,2)) # max across time and profiles, for each agent
        self.net_demand_min = net_demand.min(axis=(0,2))

        self.outdoor_temp_max = self.outdoor_temp_profile[norm_data_id].max()
        self.outdoor_temp_min = self.outdoor_temp_profile[norm_data_id].min()
        
        if mode == "train":
            s = slice(0, self.train_size)
            self.data_size_eff = self.train_size
        else:
            s = slice(self.train_size, self.data_size)
            self.data_size_eff = self.test_size
            
        self.import_price = self.import_price[s]
        self.export_price = self.export_price[s]
        self.solar_profile = self.solar_profile[s]
        self.demand_profile = self.demand_profile[s]
        self.outdoor_temp_profile = self.outdoor_temp_profile[s]

    def _build_state(self, data_idx, t, step_count, soc, indoor_temp, gen_p, outdoor_temp, sub_power, v_min_A, v_max_A, v_min_B, v_max_B, v_min_C, v_max_C, line_load,
                     demand, solar, p_imp, p_exp) -> State:
        dtype = jnp.float32
        return State(
            data_idx=data_idx,
            t=t,
            step_count=step_count,
            soc=jnp.asarray(soc, dtype=dtype),
            indoor_temp=jnp.asarray(indoor_temp, dtype=dtype),
            gen_p_prev=jnp.asarray(gen_p, dtype=dtype),
            outdoor_temp=jnp.asarray(outdoor_temp, dtype=dtype),
            substation_power=jnp.asarray(sub_power, dtype=dtype),
            v_min_A=jnp.asarray(v_min_A, dtype=dtype),
            v_max_A=jnp.asarray(v_max_A, dtype=dtype),
            v_min_B=jnp.asarray(v_min_B, dtype=dtype),
            v_max_B=jnp.asarray(v_max_B, dtype=dtype),
            v_min_C=jnp.asarray(v_min_C, dtype=dtype),
            v_max_C=jnp.asarray(v_max_C, dtype=dtype),
            max_line_loading=jnp.asarray(line_load, dtype=dtype),
            demand=jnp.asarray(demand, dtype=dtype),
            solar=jnp.asarray(solar, dtype=dtype),
            p_imp=jnp.asarray(p_imp, dtype=dtype),
            p_exp=jnp.asarray(p_exp, dtype=dtype),
            episode_length=self.episode_length
        )
    
    def _default_init_state_arrays(
        self,
        perturb: bool = True,
        key: chex.PRNGKey | None = None,
    ):
        # This function creates default initial state arrays based on the first time step of the profiles.
        # This is used when reset is called without an init_state, to ensure consistent initial conditions.
        # if perturb is True, we add a small random perturbation to make it more interesting for training. For testing/validation, we can set perturb to False for exact reproducibility.
        capacity_scaler = float(getattr(self.env_params, "capacity_scaler", 1.0))
        init_soc = jnp.array([cfg.get("end_soc_target", 0) * capacity_scaler for cfg in self.agent_configs], dtype=jnp.float32)
        init_indoor_temp = jnp.array([cfg.get("theta_r", 0) for cfg in self.agent_configs], dtype=jnp.float32)
        init_gen_p = jnp.array([cfg.get("p_min", 0) * capacity_scaler for cfg in self.agent_configs], dtype=jnp.float32)
        if perturb:
            # add some perturbation to make it more interesting for training. 
            minval = -0.5 # 50%
            maxval = 0.8 # 80%

            bat_cap_max = jnp.array([cfg.get("capacity", 0) * capacity_scaler for cfg in self.agent_configs], dtype=jnp.float32)
            bat_cap_min = jnp.array([0.0 for cfg in self.agent_configs], dtype=jnp.float32)
            hp_temp_max = jnp.array([cfg.get("theta_r", 0) + cfg.get("deadband", 0) for cfg in self.agent_configs], dtype=jnp.float32)
            hp_temp_min = jnp.array([cfg.get("theta_r", 0) - cfg.get("deadband", 0) for cfg in self.agent_configs], dtype=jnp.float32)
            gen_p_max = jnp.array([cfg.get("p_max", 0) * capacity_scaler for cfg in self.agent_configs], dtype=jnp.float32)
            gen_p_min = jnp.array([cfg.get("p_min", 0) * capacity_scaler for cfg in self.agent_configs], dtype=jnp.float32)

            if key is None:
                key = jax.random.PRNGKey(self.profile_seed)
            key_soc, key_indoor_temp, key_gen_p = jax.random.split(key, 3)
            init_soc += jax.random.uniform(key_soc, init_soc.shape, minval=minval, maxval=maxval) * (bat_cap_max - bat_cap_min)*0.5
            init_indoor_temp += jax.random.uniform(key_indoor_temp, init_indoor_temp.shape, minval=minval, maxval=maxval) * (hp_temp_max - hp_temp_min)*0.5
            init_gen_p += jax.random.uniform(key_gen_p, init_gen_p.shape, minval=minval, maxval=maxval) *(gen_p_max - gen_p_min)

            # clip them to be within the valid ranges (e.g., SoC should be between 0 and capacity, indoor temp should be within reasonable bounds, gen_p should be between p_min and p_max)
            init_soc = jnp.clip(init_soc, bat_cap_min, bat_cap_max)
            init_indoor_temp = jnp.clip(init_indoor_temp, hp_temp_min, hp_temp_max)
            init_gen_p = jnp.clip(init_gen_p, gen_p_min, gen_p_max)
        
        return (init_soc, init_indoor_temp, init_gen_p)

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: chex.PRNGKey, data_idx: int | chex.Array | None = None, init_state_arrays: tuple[chex.Array, chex.Array, chex.Array] | None = None) -> tuple[dict[str, chex.Array], State]:
        key, init_state_key = jax.random.split(key)
        if data_idx is None:
            key, data_key = jax.random.split(key)
            data_idx = jax.random.randint(data_key, (), 0, self.data_size_eff)

        if init_state_arrays is None:
            init_state_arrays = self._default_init_state_arrays(key=init_state_key)

        # Build initial state using init arrays computed in __init__
        data_idx = data_idx % self.data_size_eff  # Ensure within bounds
        state = self._build_state(
            data_idx=data_idx,
            t=0,
            step_count=0,
            soc=init_state_arrays[0],
            indoor_temp=init_state_arrays[1],
            gen_p=init_state_arrays[2],
            outdoor_temp=self.outdoor_temp_profile[data_idx, :, 0],
            sub_power=0.0,
            v_min_A=1.0, 
            v_max_A=1.0,
            v_min_B=1.0, 
            v_max_B=1.0,
            v_min_C=1.0, 
            v_max_C=1.0,
            line_load=0.0,
            demand=self.demand_profile[data_idx, :, 0],
            solar=self.solar_profile[data_idx, :, 0],
            p_imp=self.import_price[data_idx, :, 0],
            p_exp=self.export_price[data_idx, :, 0],
        )

        obs = self.get_obs(state, voltage_obs=jnp.ones(self.num_agents, dtype=jnp.float32))
        return obs, state

    @partial(jax.jit, static_argnums=(0,))
    def step_env(self, key: chex.PRNGKey, state: State, actions: dict[str, chex.Array]):
        # Flatten actions from Dict to Array (matching agent order)
        # Assuming actions is a dict like {'agent_0': act0, 'agent_1': act1...}
        # Note: we assume actions are scalars, raw_action_batch is (N_agents,)
        raw_action_batch = jnp.stack([actions[a] for a in self.agents]).astype(jnp.float32)
        
        # Prepare containers for next state (initialize with copies)
        next_soc = state.soc
        next_indoor_temp = state.indoor_temp
        next_gen_p = state.gen_p_prev
        
        # Prepare containers for results (Initialize with zeros)
        # We will scatter updates into these arrays
        agent_rewards = jnp.zeros(self.num_agents, dtype=jnp.float32)
        agent_net_load_contribs = jnp.zeros(self.num_agents, dtype=jnp.float32) # Watts/kW added to grid
        agent_actual_power = jnp.zeros(self.num_agents, dtype=jnp.float32)
        agent_raw_cost = jnp.zeros(self.num_agents, dtype=jnp.float32)
        agent_raw_soc_vio = jnp.zeros(self.num_agents, dtype=jnp.float32)
        agent_raw_end_soc_vio = jnp.zeros(self.num_agents, dtype=jnp.float32)
        agent_raw_temp_vio = jnp.zeros(self.num_agents, dtype=jnp.float32)
        agent_raw_end_temp_vio = jnp.zeros(self.num_agents, dtype=jnp.float32)
        agent_raw_ramp_vio = jnp.zeros(self.num_agents, dtype=jnp.float32)
        
        # Raw Violation Accumulators (keep float32 to avoid dtype drift into trainer dual vars)
        total_raw_cost = jnp.asarray(0.0, dtype=jnp.float32)
        total_raw_cost_bat = jnp.asarray(0.0, dtype=jnp.float32)
        total_raw_cost_hp = jnp.asarray(0.0, dtype=jnp.float32)
        total_raw_cost_gen = jnp.asarray(0.0, dtype=jnp.float32)
        total_raw_soc_vio_bat = jnp.asarray(0.0, dtype=jnp.float32)
        total_raw_end_soc_vio_bat = jnp.asarray(0.0, dtype=jnp.float32)
        total_raw_temp_vio_hp = jnp.asarray(0.0, dtype=jnp.float32)
        total_raw_end_temp_vio_hp = jnp.asarray(0.0, dtype=jnp.float32)
        total_raw_ramp_vio_gen = jnp.asarray(0.0, dtype=jnp.float32)

        # =====================================================================
        # Step Hierarchy 1. Agent Block Env Dynamics (Grouped Execution)
        # =====================================================================
        
        # --- Group A: Batteries ---
        if self.batched_batteries is not None:
            # Slicing inputs for batteries
            bat_idc = self.bat_indices
            
            # Use vmap to parallelize over the battery batch
            # Signature: step(self, global_state: State, global_action: chex.Array, agent_idc: chex.Array) -> BlockStepResult
            v_step_bat = jax.vmap(BlockBattery.step, in_axes=(0, None, None, 0))
            
            res_bat = v_step_bat(
                self.batched_batteries,       # vmapped struct
                state,
                raw_action_batch,    
                bat_idc
            )
            
            # Scatter results back to global arrays
            next_soc = next_soc.at[bat_idc].set(res_bat.next_phys_state)
            agent_rewards = agent_rewards.at[bat_idc].set(res_bat.reward)
            agent_net_load_contribs = agent_net_load_contribs.at[bat_idc].set(res_bat.net_load_contrib)
            agent_actual_power = agent_actual_power.at[bat_idc].set(jnp.ravel(res_bat.actual_power.astype(jnp.float32)))
            agent_raw_cost = agent_raw_cost.at[bat_idc].set(jnp.ravel(res_bat.raw_cost.astype(jnp.float32)))
            agent_raw_soc_vio = agent_raw_soc_vio.at[bat_idc].set(jnp.ravel(res_bat.raw_soc_vio.astype(jnp.float32)))
            agent_raw_end_soc_vio = agent_raw_end_soc_vio.at[bat_idc].set(jnp.ravel(res_bat.raw_end_soc_vio.astype(jnp.float32)))
            agent_raw_temp_vio = agent_raw_temp_vio.at[bat_idc].set(jnp.ravel(res_bat.raw_temp_vio.astype(jnp.float32)))
            agent_raw_end_temp_vio = agent_raw_end_temp_vio.at[bat_idc].set(jnp.ravel(res_bat.raw_end_temp_vio.astype(jnp.float32)))
            agent_raw_ramp_vio = agent_raw_ramp_vio.at[bat_idc].set(jnp.ravel(res_bat.raw_ramp_vio.astype(jnp.float32)))
            
            # Accumulate Raw Metrics
            total_raw_cost += jnp.sum(res_bat.raw_cost)
            total_raw_cost_bat += jnp.sum(res_bat.raw_cost)
            total_raw_soc_vio_bat += jnp.sum(res_bat.raw_soc_vio)
            total_raw_end_soc_vio_bat += jnp.sum(res_bat.raw_end_soc_vio)

        # --- Group B: Heat Pumps ---
        if self.batched_heat_pumps is not None:
            hp_idc = self.hp_indices
            v_step_hp = jax.vmap(BlockHeatPump.step, in_axes=(0, None, None, 0))

            res_hp = v_step_hp(
                self.batched_heat_pumps,
                state,
                raw_action_batch,
                hp_idc,
            )

            next_indoor_temp = next_indoor_temp.at[hp_idc].set(res_hp.next_phys_state)
            agent_rewards = agent_rewards.at[hp_idc].set(res_hp.reward)
            agent_net_load_contribs = agent_net_load_contribs.at[hp_idc].set(res_hp.net_load_contrib)
            agent_actual_power = agent_actual_power.at[hp_idc].set(jnp.ravel(res_hp.actual_power.astype(jnp.float32)))
            agent_raw_cost = agent_raw_cost.at[hp_idc].set(jnp.ravel(res_hp.raw_cost.astype(jnp.float32)))
            agent_raw_soc_vio = agent_raw_soc_vio.at[hp_idc].set(jnp.ravel(res_hp.raw_soc_vio.astype(jnp.float32)))
            agent_raw_end_soc_vio = agent_raw_end_soc_vio.at[hp_idc].set(jnp.ravel(res_hp.raw_end_soc_vio.astype(jnp.float32)))
            agent_raw_temp_vio = agent_raw_temp_vio.at[hp_idc].set(jnp.ravel(res_hp.raw_temp_vio.astype(jnp.float32)))
            agent_raw_end_temp_vio = agent_raw_end_temp_vio.at[hp_idc].set(jnp.ravel(res_hp.raw_end_temp_vio.astype(jnp.float32)))
            agent_raw_ramp_vio = agent_raw_ramp_vio.at[hp_idc].set(jnp.ravel(res_hp.raw_ramp_vio.astype(jnp.float32)))

            total_raw_cost += jnp.sum(res_hp.raw_cost)
            total_raw_cost_hp += jnp.sum(res_hp.raw_cost)
            total_raw_temp_vio_hp += jnp.sum(res_hp.raw_temp_vio)
            total_raw_end_temp_vio_hp += jnp.sum(res_hp.raw_end_temp_vio)

        # --- Group C: Generators ---
        if self.batched_gens is not None:
            # Slicing inputs for generators
            gen_idc = self.gen_indices
            
            # Signature matches Battery (polymorphic design largely maintained)
            v_step_gen = jax.vmap(BlockGen.step, in_axes=(0, None, None, 0))
            
            res_gen = v_step_gen(
                self.batched_gens,
                state,
                raw_action_batch,
                gen_idc,
            )
            
            # Scatter results
            next_gen_p = next_gen_p.at[gen_idc].set(res_gen.next_phys_state)
            agent_rewards = agent_rewards.at[gen_idc].set(res_gen.reward)
            agent_net_load_contribs = agent_net_load_contribs.at[gen_idc].set(res_gen.net_load_contrib)
            agent_actual_power = agent_actual_power.at[gen_idc].set(jnp.ravel(res_gen.actual_power.astype(jnp.float32)))
            agent_raw_cost = agent_raw_cost.at[gen_idc].set(jnp.ravel(res_gen.raw_cost.astype(jnp.float32)))
            agent_raw_soc_vio = agent_raw_soc_vio.at[gen_idc].set(jnp.ravel(res_gen.raw_soc_vio.astype(jnp.float32)))
            agent_raw_end_soc_vio = agent_raw_end_soc_vio.at[gen_idc].set(jnp.ravel(res_gen.raw_end_soc_vio.astype(jnp.float32)))
            agent_raw_temp_vio = agent_raw_temp_vio.at[gen_idc].set(jnp.ravel(res_gen.raw_temp_vio.astype(jnp.float32)))
            agent_raw_end_temp_vio = agent_raw_end_temp_vio.at[gen_idc].set(jnp.ravel(res_gen.raw_end_temp_vio.astype(jnp.float32)))
            agent_raw_ramp_vio = agent_raw_ramp_vio.at[gen_idc].set(jnp.ravel(res_gen.raw_ramp_vio.astype(jnp.float32)))
            
            # Accumulate Raw Metrics
            total_raw_cost += jnp.sum(res_gen.raw_cost)
            total_raw_cost_gen += jnp.sum(res_gen.raw_cost)
            total_raw_ramp_vio_gen += jnp.sum(res_gen.raw_ramp_vio)

        # =====================================================================
        # Step Hierarchy 2. Network Block Dynamics
        # =====================================================================
        
        # Calculate the agent nodal power injections (in VA)
        agent_net_load_contribs_va = (agent_net_load_contribs + 0.2j * agent_net_load_contribs).astype(jnp.complex64) * 1000.0
        
        # v_mag: Voltage Mag [p.u.], i_mag: Line Current [p.u. or Amps]
        res_network = self.network.step(state, agent_net_load_contribs_va, pf_method=self.pf_method)
        v_mag, _, v_local_obs = res_network.next_phys_state
        substation_power = res_network.net_load_contrib
        line_load = res_network.actual_power
        
        total_raw_voltage_vio = jnp.asarray(res_network.raw_voltage_vio, dtype=jnp.float32)
        
        # =====================================================================
        # Global Reward Sharing & Finalize
        # =====================================================================
        
        total_load_mag = jnp.sum(jnp.abs(agent_net_load_contribs)) + 1e-4
        safety_weights = jax.nn.softmax(jnp.abs(agent_net_load_contribs) / total_load_mag * self.env_params.softmax_temperature)
        
        # Combine Local Agent Reward + Global Safety Reward
        total_rewards = ((agent_rewards + res_network.reward * safety_weights) / self.env_params.capacity_scaler).astype(jnp.float32)
        
        # Construct Next State
        # Clamp t to avoid out-of-bounds during reset logic quirks (optional safety)
        t_safe = jnp.clip(state.t+1, 0, self.episode_length - 1) # add one because this is the "next" state, but ensure we don't go out of bounds for data indexing
        d_safe = state.data_idx
        
        v_valid = v_mag[self.network.non_zero_idx]
        v_A = jnp.where(self.network.non_zero_idx % 3 == 0, v_valid, jnp.nan)
        v_B = jnp.where(self.network.non_zero_idx % 3 == 1, v_valid, jnp.nan)
        v_C = jnp.where(self.network.non_zero_idx % 3 == 2, v_valid, jnp.nan)

        next_state = self._build_state(
            data_idx=state.data_idx,
            t=state.t + 1,
            step_count=state.step_count + 1,
            soc=next_soc,
            indoor_temp=next_indoor_temp,
            gen_p=next_gen_p,
            outdoor_temp=self.outdoor_temp_profile[d_safe, :, t_safe],
            sub_power=substation_power,
            v_min_A=jnp.nanmin(v_A),
            v_max_A=jnp.nanmax(v_A),
            v_min_B=jnp.nanmin(v_B),
            v_max_B=jnp.nanmax(v_B),
            v_min_C=jnp.nanmin(v_C),
            v_max_C=jnp.nanmax(v_C),
            line_load=line_load,
            demand=self.demand_profile[d_safe, :, t_safe],
            solar=self.solar_profile[d_safe, :, t_safe],
            p_imp=self.import_price[d_safe, :, t_safe],
            p_exp=self.export_price[d_safe, :, t_safe],
        )
        
        # Output Parsing
        done = next_state.t >= self.episode_length
        dones = {a: done for a in self.agents}
        dones["__all__"] = done
        
        rewards_dict = {a: total_rewards[i] for i, a in enumerate(self.agents)}
        
        # Populate Info for Dual Ascent
        infos = {
            "raw_cost": jnp.asarray(total_raw_cost, dtype=jnp.float32),
            "raw_cost_scaled": jnp.asarray(total_raw_cost / self.max_power_list.mean() * 200, dtype=jnp.float32),
            "raw_voltage_vio": jnp.asarray(total_raw_voltage_vio, dtype=jnp.float32),
            "raw_cost_battery": jnp.asarray(total_raw_cost_bat, dtype=jnp.float32),
            "raw_cost_heat_pump": jnp.asarray(total_raw_cost_hp, dtype=jnp.float32),
            "raw_cost_gen": jnp.asarray(total_raw_cost_gen, dtype=jnp.float32),
            "raw_soc_vio_battery": jnp.asarray(total_raw_soc_vio_bat / self.n_bat, dtype=jnp.float32),
            "raw_end_soc_vio_battery": jnp.asarray(total_raw_end_soc_vio_bat / self.n_bat, dtype=jnp.float32),
            "raw_temp_vio_heat_pump": jnp.asarray(total_raw_temp_vio_hp / self.n_hp, dtype=jnp.float32),
            "raw_end_temp_vio_heat_pump": jnp.asarray(total_raw_end_temp_vio_hp / self.n_hp, dtype=jnp.float32),
            "raw_ramp_vio_gen": jnp.asarray(total_raw_ramp_vio_gen / self.n_gen, dtype=jnp.float32),
            "agent_actual_power": agent_actual_power,
            "agent_raw_cost": agent_raw_cost, # the following are vectors with per-agent contributions, useful for agent-level dual variables or analysis
            "agent_raw_cost_scaled": agent_raw_cost / self.max_power_list.mean() * 200, # scale to be in a more interpretable range (e.g., dollars)
            "agent_raw_soc_vio": agent_raw_soc_vio,
            "agent_raw_end_soc_vio": agent_raw_end_soc_vio,
            "agent_raw_temp_vio": agent_raw_temp_vio,
            "agent_raw_end_temp_vio": agent_raw_end_temp_vio,
            "agent_raw_ramp_vio": agent_raw_ramp_vio,
        }
        
        # Get Observations
        obs_dict = self.get_obs(next_state, v_local_obs)
        
        return obs_dict, next_state, rewards_dict, dones, infos

    def get_obs(self, state: State, voltage_obs: chex.Array) -> dict[str, chex.Array]:
        """
        Universal Observation Builder.
        Normalizes:
           - Bat SoC -> SoC / Capacity
           - HP Temp -> (T_in - setpoint) / deadband
           - Gen P   -> P_prev / P_max
        Features:
           [t_norm, resource_norm, net_demand_norm, p_imp, p_exp, outdoor_temp, urgency, v_local_norm, voltage_sensitivity_norm]
        """
        t_safe = jnp.minimum(state.t, self.episode_length - 1)
        curr_demand = state.demand
        curr_solar = state.solar
        curr_outdoor_temp = state.outdoor_temp
        curr_p_imp = state.p_imp
        curr_p_exp = state.p_exp
        remaining_steps = jnp.maximum(
            jnp.asarray(1.0, dtype=jnp.float32),
            jnp.asarray(self.episode_length - t_safe, dtype=jnp.float32),
        ) / self.episode_length
        
        # --- Resource Normalization ---
        # Normalize fields by their respective max capacities.
        # Since indices are exclusive, we can just add them up.
        
        norm_resource = jnp.zeros(self.num_agents, dtype=jnp.float32)
        urgency = jnp.zeros(self.num_agents, dtype=jnp.float32)
        caps = self.capacity_list + 1e-5 # used for bats
        pmaxs = self.max_power_list + 1e-5 # used for gens
        net_demand_raw = curr_demand - curr_solar
        
        if self.batched_batteries is not None:
            b_idx = self.bat_indices
            bat_targets = jnp.asarray(self.batched_batteries.end_soc_target, dtype=jnp.float32)
            norm_resource = norm_resource.at[b_idx].set(state.soc[b_idx] / caps[b_idx])
            urgency = urgency.at[b_idx].set((bat_targets - state.soc[b_idx]) / (remaining_steps) / (caps[b_idx] / 2))

        if self.batched_heat_pumps is not None:
            h_idx = self.hp_indices
            hp_targets = jnp.asarray(self.batched_heat_pumps.end_temp_target, dtype=jnp.float32)
            temp_dev = (state.indoor_temp[h_idx] - self.hp_setpoint_list[h_idx]) / (self.hp_deadband_list[h_idx] + 1e-5)
            norm_resource = norm_resource.at[h_idx].set(temp_dev)
            urgency = urgency.at[h_idx].set((hp_targets - state.indoor_temp[h_idx]) / (remaining_steps) / (self.hp_deadband_list[h_idx] + 1e-5))

        if self.batched_gens is not None:
            g_idx = self.gen_indices
            norm_resource = norm_resource.at[g_idx].set(state.gen_p_prev[g_idx] / pmaxs[g_idx])

        net_demand_norm = (net_demand_raw - self.net_demand_min) / (self.net_demand_max - self.net_demand_min + 1e-5)
        curr_p_imp_norm = (curr_p_imp - self.import_price_min) / (self.import_price_max - self.import_price_min + 1e-5)
        curr_p_exp_norm = (curr_p_exp - self.export_price_min) / (self.export_price_max - self.export_price_min + 1e-5)
        curr_outdoor_temp_norm = (curr_outdoor_temp - self.outdoor_temp_min) / (self.outdoor_temp_max - self.outdoor_temp_min + 1e-5)

        t_norm = jnp.full(
            (self.num_agents,),
            jnp.asarray(t_safe, dtype=jnp.float32) / jnp.asarray(self.episode_length, dtype=jnp.float32),
            dtype=jnp.float32,
        )

        voltage_half_band = jnp.maximum(
            jnp.asarray((self.network.v_max - self.network.v_min) / 2.0, dtype=jnp.float32),
            jnp.asarray(1e-6, dtype=jnp.float32),
        )
        v_local_norm = (jnp.asarray(voltage_obs, dtype=jnp.float32) - 1.0) / voltage_half_band
        
        sensitivities = self.network.agent_voltage_sensitivity
        voltage_sensitivity_norm = sensitivities / (jnp.max(jnp.abs(sensitivities)) + 1e-9)

        obs_vecs = jnp.stack(
            [
                t_norm,
                norm_resource,
                net_demand_norm,
                curr_p_imp_norm,
                curr_p_exp_norm,
                curr_outdoor_temp_norm,
                urgency,
                v_local_norm,
                # voltage_sensitivity_norm,
            ],
            axis=-1,
        ).astype(jnp.float32)

        return {a: obs_vecs[i] for i, a in enumerate(self.agents)}

    

def plot_main():
    
    key = jax.random.PRNGKey(42)

    # Initialize environment with configs
    env = DistNetEnv(dt=0.5, mode="test", num_agents=3)

    key, reset_key = jax.random.split(key)
    # specify data_idx for comparability
    data_idx = 2
    obs, state = env.reset(reset_key, data_idx=data_idx)

    # Initialize history lists
    soc_hist = []
    indoor_temp_hist = []
    power_hist = []
    reward_hist = []
    solar_hist = []
    demand_hist = []
    substation_power_hist = []
    v_min_A_hist = []
    v_max_A_hist = []
    v_min_B_hist = []
    v_max_B_hist = []
    v_min_C_hist = []
    v_max_C_hist = []

    print("Running simulation with random actions for Plotting...")
    for i in range(env.episode_length):
        # record the current time step's state
        soc_hist.append(state.soc)
        indoor_temp_hist.append(state.indoor_temp)
        solar_hist.append(env.solar_profile[data_idx, :, state.t])
        demand_hist.append(env.demand_profile[data_idx, :, state.t])
        
        substation_power_hist.append(state.substation_power)
        v_min_A_hist.append(state.v_min_A)
        v_max_A_hist.append(state.v_max_A)
        v_min_B_hist.append(state.v_min_B)
        v_max_B_hist.append(state.v_max_B)
        v_min_C_hist.append(state.v_min_C)
        v_max_C_hist.append(state.v_max_C)

        key, key_act = jax.random.split(key)
        key_act = jax.random.split(key_act, env.num_agents)
        
        actions = {
            agent_id: env.action_space(agent_id).sample(key_act[j])
            for j, agent_id in enumerate(env.agents)
        }
        
        commanded_power = env.scaleback_action(actions)
        power_hist.append(commanded_power[...,0]) # only need the first dim

        key, step_key = jax.random.split(key)
        obs, state, rew, dones, _ = env.step_env(step_key, state, actions)
        
        reward_hist.append(jnp.array([rew[agent_id] for agent_id in env.agents]))
        
        if i % 20 == 0:
            print(f"Step {state.t}/{env.episode_length}...")

        if dones["__all__"]:
            break
            
    print("Simulation finished.")
    
    # Stack lists
    soc_hist = jnp.vstack(soc_hist).T
    indoor_temp_hist = jnp.vstack(indoor_temp_hist).T
    power_hist = jnp.vstack(power_hist).T
    reward_hist = jnp.vstack(reward_hist).T
    solar_hist = jnp.vstack(solar_hist).T
    demand_hist = jnp.vstack(demand_hist).T
    substation_power_hist = jnp.array(substation_power_hist)
    v_min_A_hist = jnp.array(v_min_A_hist)
    v_max_A_hist = jnp.array(v_max_A_hist)
    v_min_B_hist = jnp.array(v_min_B_hist)
    v_max_B_hist = jnp.array(v_max_B_hist)
    v_min_C_hist = jnp.array(v_min_C_hist)
    v_max_C_hist = jnp.array(v_max_C_hist)
    
    # Call plot
    env._plot_rollout(
        soc_hist, power_hist, reward_hist, solar_hist, demand_hist, 
        substation_power_hist, v_min_A_hist, v_max_A_hist, 
        data_idx=data_idx,
        indoor_temp_hist=indoor_temp_hist,
    )


if __name__ == "__main__":
    # Disable JIT for easier debugging if needed, though plot_main works with JIT too
    # config.update("jax_disable_jit", True) 
    plot_main()
