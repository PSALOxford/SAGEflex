"""
Grouped-agent distribution-network environment.

Reading guide for users:
1. Start with ``DistNetEnv.__init__`` to see the public customization surface.
2. Use ``agent_configs`` to decide which devices each agent owns.
3. Use ``network_name`` and ``EnvParams`` to change the feeder/network limits.
4. Use ``_init_data_profiles`` to change exogenous data generation.
5. Use ``get_obs`` if you want a different observation design.

Internally the environment flattens concrete devices and executes typed device
blocks (battery / heat pump / generator) with JAX vectorization, then maps the
results back to grouped agents.
"""

import jax
import jax.numpy as jnp
import chex
import copy
from flax import struct
from functools import partial
from typing import Any, NamedTuple

from ..data.providers import BaseEpisodeProvider
from ..jaxmarl_util.spaces import Box
from .env_blocks import BlockBattery, BlockGen, BlockHeatPump, BlockNetwork
from .env_base import SAGEflexBase
from .registry import register_env


@struct.dataclass
class EnvParams:
    """Network-side knobs most users tweak when changing feeder limits."""

    line_amp_limit: float = 300.0
    v_min: float = 0.95
    v_max: float = 1.05
    capacity_scaler: float | None = None


_AUTO_CAPACITY_SCALER_RULES = {
    ("ieee13", 0.97, "default"): 60,
    ("ieee13", 0.95, "default"): 80,  # default is 10
    ("eulv_reduced", 0.97, "default"): 0.40,  # default is 100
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

    episode_batch_idx: int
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
    demand_ts: chex.Array
    solar_ts: chex.Array
    p_imp_ts: chex.Array
    p_exp_ts: chex.Array
    outdoor_temp_ts: chex.Array
    episode_length: int
    # --- Penalty Coefficients ---
    soc_t_penalty_coeff: float = 0.0
    soc_end_penalty_coeff: float = 0.0
    ramp_penalty_coeff: float = 0.0
    temp_t_penalty_coeff: float = 0.0
    temp_end_penalty_coeff: float = 0.0
    voltage_penalty_coeff: float = 0.0


class StepBuffers(NamedTuple):
    """Per-device step workspace accumulated before agent-level aggregation."""

    net_load_contribs: jnp.ndarray
    actual_power: jnp.ndarray
    local_raw_cost: jnp.ndarray
    normalised_soc_vio: jnp.ndarray
    normalised_end_soc_vio: jnp.ndarray
    normalised_temp_vio: jnp.ndarray
    normalised_end_temp_vio: jnp.ndarray
    normalised_ramp_vio: jnp.ndarray


class RawViolationBuffers(NamedTuple):
    """Per-device raw violations used to populate infos['original']."""

    soc_step: jnp.ndarray
    soc_end: jnp.ndarray
    temp_step: jnp.ndarray
    temp_end: jnp.ndarray
    ramp: jnp.ndarray


@register_env("DistNet-v0")
class DistNetEnv(SAGEflexBase):
    """
    Grouped-agent environment for distribution-network control.

    Public customization surface:
    - ``agent_configs``: choose which devices each agent owns.
    - ``network_name`` / ``EnvParams``: choose feeder physics and limits.
    - ``_init_data_profiles``: swap the price / solar / demand data source.
    - ``get_obs``: change the observation design while keeping the same step
      protocol.

    Internal execution model:
    - The public grouped-agent config is flattened into concrete devices once.
    - Step-time execution runs typed device batches in a fixed order.
    - Results are aggregated back to grouped-agent observations and infos.
    """

    SUPPORTED_DEVICE_TYPES: set[str] = {"battery", "heat_pump", "gen"}

    # --- Configuration and grouped-agent wiring helpers ---------------------

    @staticmethod
    def _resolve_capacity_scaler(
        env_params: EnvParams,
        network_name: str,
        num_devices: int,
    ) -> EnvParams:
        # Input shapes:
        # env_params: scalar dataclass
        # network_name: scalar string
        # num_devices: scalar int
        if env_params.capacity_scaler is not None:
            return env_params

        v_min_key = round(float(env_params.v_min), 2)
        device_bucket = "1000_plus" if int(num_devices) >= 1000 else "default"
        rule_key = (str(network_name), v_min_key, device_bucket)
        fallback_key = (str(network_name), v_min_key, "default")

        capacity_scaler = _AUTO_CAPACITY_SCALER_RULES.get(rule_key)
        if capacity_scaler is None:
            capacity_scaler = _AUTO_CAPACITY_SCALER_RULES.get(fallback_key)
        if capacity_scaler is None:
            raise ValueError(
                "No automatic capacity_scaler rule for "
                + f"network_name={network_name!r}, v_min={float(env_params.v_min):.3f}, num_devices={int(num_devices)}. "
                + "Set EnvParams(capacity_scaler=...) explicitly or add a rule."
            )
        return env_params.replace(capacity_scaler=float(capacity_scaler))

    @staticmethod
    def _coerce_device_entry_list(
        raw_value: None | dict[str, Any] | list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        # Input shapes:
        # raw_value: None, dict, or list[dict]
        # Accept either a single device dict or a list of device dicts.
        if raw_value is None:
            return []
        if isinstance(raw_value, list):
            return raw_value
        return [raw_value]

    def _process_agent_configs(
        self,
        agent_configs: list[dict[str, Any]],
        action_type: str,
        action_nbins: int,
    ) -> tuple[
        list[dict[str, Any]],
        list[dict[str, Any]],
        tuple[str, ...],
        tuple[int | None, ...],
        tuple[tuple[int, ...], ...],
        tuple[tuple[str, ...], ...],
        tuple[tuple[str, ...], ...],
        jnp.ndarray,
    ]:
        # Input shapes:
        # agent_configs: list with length num_agents; each item is a per-agent config dict
        # action_type: scalar string
        # action_nbins: scalar int
        # ==== this block corresponds to the "agent-to-block mappings" step in software_structure.md
        # agent_configs is the user-provided grouped config list, which may have incomplete fields. The following builds a complete config with defaults filled in.
        agent_configs_complete: list[dict[str, Any]] = []
        # Keep a flattened concrete-device view for the internal typed batches.
        device_configs: list[dict[str, Any]] = []
        # Keep one public agent name per grouped agent.
        agent_names: list[str] = []
        # Keep one optional network placement request per concrete device.
        requested_device_net_indices: list[int | None] = []
        # Store the mapping from agent -> concrete device indices.
        agent_device_indices: list[tuple[int, ...]] = []
        # Store the ordered device types owned by each agent.
        agent_device_types: list[tuple[str, ...]] = []
        # Store the ordered device names owned by each agent.
        agent_device_names: list[tuple[str, ...]] = []
        # Store the reverse mapping from concrete device -> agent.
        device_to_agent: list[int] = []
        # Track names to prevent duplicate public agent identifiers.
        used_agent_names = set()

        # Walk through the user-defined agents in the given order.
        for agent_idx, agent_cfg in enumerate(agent_configs):
            # Resolve the public name of the current agent.
            agent_name = str(agent_cfg.get("agent_name", f"agent_{agent_idx}")).strip()
            if not agent_name:
                raise ValueError(
                    f"agent_configs[{agent_idx}] must define a non-empty agent_name."
                )
            if agent_name in used_agent_names:
                raise ValueError(f"Duplicate agent_name detected: {agent_name!r}.")
            used_agent_names.add(agent_name)
            agent_names.append(agent_name)

            # Allow either an explicit canonical device list or the older typed shorthand.
            raw_device_entries: list[dict[str, Any]] = []

            if "devices" not in agent_cfg:
                raise ValueError(
                    f"agent_configs[{agent_idx}] must use the canonical `devices` list format."
                )

            raw_device_entries = self._coerce_device_entry_list(agent_cfg["devices"])

            if len(raw_device_entries) == 0:
                raise ValueError(
                    f"agent_configs[{agent_idx}] must define at least one device in `devices`."
                )

            # agent_cfg is user-specified config, which may have imcomplete fields. The following maintains a config that is complete by filling with defaults.
            agent_cfg_complete_i: dict[str, Any] = {
                "agent_name": agent_name,
                "devices": [],
            }
            # Record the flattened concrete device indices owned by this agent.
            device_indices: list[int] = []
            # Record ordered device types for later plotting and metadata.
            device_types_for_agent: list[str] = []
            # Record ordered device names for later plotting and metadata.
            device_names_for_agent: list[str] = []
            # Keep one running counter per device type for deterministic auto-naming.
            per_type_counts = {
                device_type: 0 for device_type in self.SUPPORTED_DEVICE_TYPES
            }

            for local_device_idx, raw_device_cfg in enumerate(raw_device_entries):
                if not isinstance(raw_device_cfg, dict):
                    raise TypeError(
                        f"agent_configs[{agent_idx}] device entry {local_device_idx} must be a dict."
                    )

                # Copy the user config for this concrete device so we can normalize it safely.
                device_cfg = dict(raw_device_cfg)
                device_type = str(device_cfg.get("type", "")).strip()
                if device_type not in self.SUPPORTED_DEVICE_TYPES:
                    raise ValueError(
                        f"agent_configs[{agent_idx}] device entry {local_device_idx} has unsupported "
                        + f"type {device_type!r}. Supported types are {self.SUPPORTED_DEVICE_TYPES}."
                    )

                per_type_counts[device_type] += 1
                # Use a deterministic per-agent local device name when the user does not provide one.
                default_device_name = f"{device_type}_{per_type_counts[device_type]}"
                device_name = str(
                    device_cfg.get("device_name", default_device_name)
                ).strip()
                if not device_name:
                    raise ValueError(
                        f"agent_configs[{agent_idx}] device entry {local_device_idx} must define a non-empty device_name."
                    )

                # Record the concrete device type explicitly for SAGEflexBase parsing.
                device_cfg["type"] = device_type
                # Keep a readable local name for plotting and debugging.
                device_cfg["device_name"] = device_name
                # Fill missing action type from the environment default.
                device_cfg["action_type"] = device_cfg.get("action_type", action_type)
                # Fill missing action bin count from the environment default.
                device_cfg["action_nbins"] = device_cfg.get(
                    "action_nbins", action_nbins
                )
                # Keep one scalar control action per concrete device.
                user_action_dim = int(device_cfg.get("action_dim", 1))
                if user_action_dim != 1:
                    raise ValueError(
                        f"agent_configs[{agent_idx}] device entry {local_device_idx} requested "
                        + f"action_dim={user_action_dim}, but DistNetEnv currently only supports "
                        + "scalar device power outputs (action_dim == 1)."
                    )
                device_cfg["action_dim"] = 1

                # Preserve the canonical agent config used for reproducible reconstruction.
                agent_cfg_complete_i["devices"].append(dict(device_cfg))
                # Append the same device to the flattened internal device list.
                device_configs.append(device_cfg)
                # Record the flat device index belonging to this agent.
                device_indices.append(len(device_configs) - 1)
                # Record ordered metadata for this agent.
                device_types_for_agent.append(device_type)
                device_names_for_agent.append(device_name)
                # Record the reverse map for later aggregation.
                device_to_agent.append(agent_idx)

                # Preserve explicit net placement if the user provided one.
                net_idx = device_cfg.get("net_index")
                requested_device_net_indices.append(
                    None if net_idx is None else int(net_idx)
                )

            # Save the canonical agent config after all owned devices are normalized.
            agent_configs_complete.append(agent_cfg_complete_i)
            # Save the ordered flat device indices for the current agent.
            agent_device_indices.append(tuple(device_indices))
            # Save ordered per-agent type labels and device names.
            agent_device_types.append(tuple(device_types_for_agent))
            agent_device_names.append(tuple(device_names_for_agent))

        # Return both public-facing and internal mapping representations.
        return (
            agent_configs_complete,
            device_configs,
            tuple(agent_names),
            tuple(requested_device_net_indices),
            tuple(agent_device_indices),
            tuple(agent_device_types),
            tuple(agent_device_names),
            jnp.asarray(device_to_agent, dtype=jnp.int32),
        )

    def _sum_devices_to_agents(self, device_values: chex.Array) -> chex.Array:
        # Input shapes:
        # device_values: (num_devices, ...) where ... can be empty or any trailing dimensions
        # Sum flattened concrete-device values directly into agent bins.
        device_values = jnp.asarray(device_values)
        agent_shape = (self.num_agents,) + device_values.shape[1:]
        return (
            jnp.zeros(agent_shape, dtype=device_values.dtype)
            .at[self.device_to_agent]
            .add(device_values)
        )

    def _build_agent_obs(self, device_obs_vecs: chex.Array) -> tuple[chex.Array, ...]:
        # Input shapes:
        # device_obs_vecs: (num_devices, obs_dim_per_device)
        # Concatenate each agent's owned device observations in its fixed local order.
        agent_obs = []
        for device_indices in self.agent_device_indices_jax:
            agent_obs.append(jnp.reshape(device_obs_vecs[device_indices], (-1,)))
        return tuple(agent_obs)

    def _agent_actions_to_device_actions(
        self, actions: dict[str, chex.Array]
    ) -> chex.Array:
        # Input shapes:
        # actions[agent_name]: (num_devices_owned_by_agent,)
        # Allocate one scalar action per concrete device.
        device_action_batch = jnp.zeros((self.num_devices, 1), dtype=jnp.float32)
        # Scatter each agent's fixed local action vector onto its owned concrete devices.
        for agent_idx, agent_name in enumerate(self.agents):
            device_indices = self.agent_device_indices_jax[agent_idx]
            agent_action = jnp.asarray(actions[agent_name], dtype=jnp.float32).reshape(
                (self.agent_action_dims[agent_idx],)
            )
            device_action_batch = device_action_batch.at[device_indices, 0].set(
                agent_action
            )
        # Return flat concrete-device actions for the typed device blocks.
        return device_action_batch

    def _compute_actual_power_from_actions(
        self,
        state: State,
        actions: dict[str, chex.Array],
    ) -> tuple[chex.Array, chex.Array]:
        # Input shapes:
        # state.soc, state.indoor_temp, state.gen_p_prev, state.outdoor_temp,
        # state.demand, state.solar, state.p_imp, state.p_exp: (num_devices,)
        # actions[agent_name]: (num_devices_owned_by_agent,)
        # This helper is used by rollout/evaluation utilities so infos can stay trainer-only.
        raw_action_batch = self._agent_actions_to_device_actions(actions)
        device_actual_power = jnp.zeros(self.num_devices, dtype=jnp.float32)

        if self.batched_batteries is not None:
            bat_idc = self.bat_indices
            v_step_bat = jax.vmap(BlockBattery.step, in_axes=(0, None, None, 0))
            res_bat = v_step_bat(
                self.batched_batteries, state, raw_action_batch, bat_idc
            )
            device_actual_power = device_actual_power.at[bat_idc].set(
                jnp.ravel(res_bat.actual_power.astype(jnp.float32))
            )

        if self.batched_heat_pumps is not None:
            hp_idc = self.hp_indices
            v_step_hp = jax.vmap(BlockHeatPump.step, in_axes=(0, None, None, 0))
            res_hp = v_step_hp(self.batched_heat_pumps, state, raw_action_batch, hp_idc)
            device_actual_power = device_actual_power.at[hp_idc].set(
                jnp.ravel(res_hp.actual_power.astype(jnp.float32))
            )

        if self.batched_gens is not None:
            gen_idc = self.gen_indices
            v_step_gen = jax.vmap(BlockGen.step, in_axes=(0, None, None, 0))
            res_gen = v_step_gen(self.batched_gens, state, raw_action_batch, gen_idc)
            device_actual_power = device_actual_power.at[gen_idc].set(
                jnp.ravel(res_gen.actual_power.astype(jnp.float32))
            )

        agent_actual_power = self._sum_devices_to_agents(device_actual_power)
        return device_actual_power, agent_actual_power

    # --- Typed-block execution helpers --------------------------------------

    def _init_step_buffers(self) -> StepBuffers:
        return StepBuffers(
            net_load_contribs=jnp.zeros(self.num_devices, dtype=jnp.float32),
            actual_power=jnp.zeros(self.num_devices, dtype=jnp.float32),
            local_raw_cost=jnp.zeros(self.num_devices, dtype=jnp.float32),
            normalised_soc_vio=jnp.zeros(self.num_devices, dtype=jnp.float32),
            normalised_end_soc_vio=jnp.zeros(self.num_devices, dtype=jnp.float32),
            normalised_temp_vio=jnp.zeros(self.num_devices, dtype=jnp.float32),
            normalised_end_temp_vio=jnp.zeros(self.num_devices, dtype=jnp.float32),
            normalised_ramp_vio=jnp.zeros(self.num_devices, dtype=jnp.float32),
        )

    def _run_typed_block(
        self,
        batched_block,
        block_cls,
        device_idx: chex.Array | None,
        next_state_array: jnp.ndarray,
        state: State,
        raw_action_batch: jnp.ndarray,
        buffers: StepBuffers,
    ) -> tuple[jnp.ndarray, StepBuffers, Any | None]:
        if batched_block is None or device_idx is None:
            return next_state_array, buffers, None

        v_step = jax.vmap(block_cls.step, in_axes=(0, None, None, 0))
        result = v_step(batched_block, state, raw_action_batch, device_idx)
        next_state_array, buffers = self._apply_block_result(
            device_idx=device_idx,
            result=result,
            next_state_array=next_state_array,
            buffers=buffers,
        )
        return next_state_array, buffers, result

    def _scatter_result_field(
        self,
        target: jnp.ndarray,
        device_idx: chex.Array | None,
        result: Any | None,
        field_name: str,
    ) -> jnp.ndarray:
        if result is None or device_idx is None:
            return target
        return target.at[device_idx].set(
            jnp.ravel(getattr(result, field_name).astype(jnp.float32))
        )

    def _build_raw_violation_buffers(
        self,
        bat_idx: chex.Array | None,
        bat_result: Any | None,
        hp_idx: chex.Array | None,
        hp_result: Any | None,
        gen_idx: chex.Array | None,
        gen_result: Any | None,
    ) -> RawViolationBuffers:
        zero = jnp.zeros(self.num_devices, dtype=jnp.float32)
        return RawViolationBuffers(
            soc_step=self._scatter_result_field(
                zero, bat_idx, bat_result, "raw_soc_vio"
            ),
            soc_end=self._scatter_result_field(
                zero, bat_idx, bat_result, "raw_end_soc_vio"
            ),
            temp_step=self._scatter_result_field(
                zero, hp_idx, hp_result, "raw_temp_vio"
            ),
            temp_end=self._scatter_result_field(
                zero, hp_idx, hp_result, "raw_end_temp_vio"
            ),
            ramp=self._scatter_result_field(zero, gen_idx, gen_result, "raw_ramp_vio"),
        )

    def _apply_block_result(
        self,
        device_idx: chex.Array,
        result,
        next_state_array: jnp.ndarray,
        buffers: StepBuffers,
    ) -> tuple[jnp.ndarray, StepBuffers]:
        next_state_array = next_state_array.at[device_idx].set(result.next_phys_state)
        updated_buffers = StepBuffers(
            net_load_contribs=buffers.net_load_contribs.at[device_idx].set(
                result.net_load_contrib
            ),
            actual_power=buffers.actual_power.at[device_idx].set(
                jnp.ravel(result.actual_power.astype(jnp.float32))
            ),
            local_raw_cost=buffers.local_raw_cost.at[device_idx].set(
                jnp.ravel(result.raw_cost.astype(jnp.float32))
            ),
            normalised_soc_vio=buffers.normalised_soc_vio.at[device_idx].set(
                jnp.ravel(result.normalised_soc_vio.astype(jnp.float32))
            ),
            normalised_end_soc_vio=buffers.normalised_end_soc_vio.at[device_idx].set(
                jnp.ravel(result.normalised_end_soc_vio.astype(jnp.float32))
            ),
            normalised_temp_vio=buffers.normalised_temp_vio.at[device_idx].set(
                jnp.ravel(result.normalised_temp_vio.astype(jnp.float32))
            ),
            normalised_end_temp_vio=buffers.normalised_end_temp_vio.at[device_idx].set(
                jnp.ravel(result.normalised_end_temp_vio.astype(jnp.float32))
            ),
            normalised_ramp_vio=buffers.normalised_ramp_vio.at[device_idx].set(
                jnp.ravel(result.normalised_ramp_vio.astype(jnp.float32))
            ),
        )
        return next_state_array, updated_buffers

    def __init__(
        self,
        agent_configs: list[dict[str, Any]] | None = None,
        hours: int = 24,
        dt: float = 0.25,
        data_size: int = 30,
        test_prop: float = 0.2,
        mode: str = "train",
        network_seed: int = 42,
        network_name: str = "ieee13",
        env_params: EnvParams = EnvParams(),
        action_type: str = "continuous",
        action_nbins: int = 5,
        episode_provider: BaseEpisodeProvider | None = None,
    ):
        """
        Build the grouped-agent environment.

        Most users only need to touch:
        - ``agent_configs`` to define homes and owned devices
        - ``network_name`` / ``env_params`` to change feeder physics
        - ``data_size`` / ``test_prop`` / ``mode`` to change dataset splits
        """
        # Input shapes:
        # agent_configs: list with length num_agents; each item is a per-agent config dict
        # hours, dt, test_prop: scalar floats
        # data_size, network_seed, action_nbins: scalar ints
        # mode, network_name, action_type: scalar strings
        # env_params: scalar dataclass
        if agent_configs is None:
            raise ValueError(
                "DistNetEnv requires explicit `agent_configs`. "
                + "Use a Python config file such as configs/gradmap_agent_mapping_example.py."
            )
        # Copy nested configs so we can inject net indices later without aliasing caller state.
        agent_configs = copy.deepcopy(agent_configs)

        # --- 1) Resolve the public grouped-agent specification ----------------
        num_control_agents = len(agent_configs)
        (
            agent_configs_complete,
            device_configs,
            agent_names,
            requested_device_net_indices,
            agent_device_indices,
            agent_device_types,
            agent_device_names,
            device_to_agent,
        ) = self._process_agent_configs(agent_configs, action_type, action_nbins)
        num_devices = len(device_configs)

        # --- 2) Resolve network scaling and preserve the public mapping -------
        env_params = self._resolve_capacity_scaler(
            env_params=env_params,
            network_name=network_name,
            num_devices=num_devices,
        )
        # Store the environment params for later access.
        self.env_params = env_params
        # Keep the profile/network seed in a stable integer form.
        self.profile_seed = int(network_seed)
        # Preserve the agent config view as the public mapping contract.
        self.agent_configs_complete = agent_configs_complete
        # Reuse the traditional `agent_configs` name for the public agent interface.
        self.agent_configs = self.agent_configs_complete
        # Keep the flattened concrete-device config list for SAGEflexBase.
        self.device_configs = device_configs
        # Keep the optional per-device placement requests for network creation.
        self.requested_device_net_indices = tuple(requested_device_net_indices)
        # Store the agent -> device-index map in the fixed user-defined local order.
        # Keep the Python tuple form because some setup and plotting code still iterates in Python.
        self.agent_device_indices = tuple(agent_device_indices)
        # Keep JAX arrays of the same fixed indices for fast gather/scatter during stepping.
        self.agent_device_indices_jax = tuple(
            jnp.asarray(device_indices, dtype=jnp.int32)
            for device_indices in self.agent_device_indices
        )
        # Store the ordered device-type labels owned by each agent.
        self.agent_device_types = tuple(agent_device_types)
        # Store the ordered human-readable device names owned by each agent.
        self.agent_device_names = tuple(agent_device_names)
        # Store the reverse device -> agent map.
        self.device_to_agent = device_to_agent
        # Use the first owned concrete device as the agent's meter tariff source.
        # The current data pipeline repeats the same tariff across all devices within a home.
        self.agent_meter_device_idx = jnp.asarray(
            [int(device_indices[0]) for device_indices in self.agent_device_indices],
            dtype=jnp.int32,
        )
        # Cache the fixed number of devices controlled by each agent.
        self.agent_action_dims = tuple(
            len(device_indices) for device_indices in self.agent_device_indices
        )

        # --- 3) Configure the physical network block consumed by the base env -
        self.network_cls = BlockNetwork
        self.network_kwargs = dict(
            network_name=network_name,
            num_devices=num_devices,
            seed=network_seed,
            v_min=env_params.v_min,
            v_max=env_params.v_max,
            i_limit=env_params.line_amp_limit,
            episode_length=int(round(hours / dt)),
            agent_net_indices=self.requested_device_net_indices,
        )

        # --- 4) Build the concrete device-level base environment --------------
        super().__init__(
            agent_configs=self.device_configs,
            hours=hours,
            dt=dt,
            data_size=data_size,
            test_prop=test_prop,
            mode=mode,
            network_seed=self.profile_seed,
            action_type=action_type,
            num_devices=num_devices,
            env_params=env_params,
            episode_provider=episode_provider,
        )

        # Cache concrete-device network indices from the created network.
        self.device_net_indices = jnp.asarray(
            self.network.agent_net_indices, dtype=jnp.int32
        )
        # Encode device types numerically for compact info outputs.
        type_to_code = {"battery": 0, "heat_pump": 1, "gen": 2}
        self.device_type_codes = jnp.asarray(
            [type_to_code[a_type] for a_type in self.device_types_list],
            dtype=jnp.int32,
        )

        # --- 5) Publish the grouped-agent interface seen by algorithms --------
        self.num_agents = num_control_agents
        self.agents = list(agent_names)
        # Expose per-agent action boxes that match each agent's own device count.
        self.action_spaces = {
            agent: Box(-1, 1, (self.agent_action_dims[agent_idx],))
            for agent_idx, agent in enumerate(self.agents)
        }

        # Map each agent to the network indices of its owned concrete devices.
        self.agent_net_indices = tuple(
            self.device_net_indices[device_indices]
            for device_indices in self.agent_device_indices_jax
        )
        # Map each agent to the encoded types of its owned devices.
        self.agent_type_codes = tuple(
            self.device_type_codes[device_indices]
            for device_indices in self.agent_device_indices_jax
        )
        # Expose a readable per-agent device signature instead of a single broad label.
        self.agent_types_list = [
            "+".join(device_types) for device_types in self.agent_device_types
        ]
        # Record which agent owns each concrete device.
        self.device_owner_names = [
            self.agents[int(self.device_to_agent[device_idx])]
            for device_idx in range(self.num_devices)
        ]
        # Keep each concrete device's local name in flattened device order.
        self.device_local_names = [
            str(cfg["device_name"]) for cfg in self.device_configs
        ]
        # Build readable labels for grouped-device rollout plots.
        self.device_display_names = [
            f"{self.device_owner_names[device_idx]} | {self.device_local_names[device_idx]}"
            for device_idx in range(self.num_devices)
        ]
        # Recompute per-type device counts from the base-class typed index arrays.
        self.n_bat = int(self.bat_indices.shape[0])
        self.n_hp = int(self.hp_indices.shape[0])
        self.n_gen = int(self.gen_indices.shape[0])

        # --- 6) Publish the standard constraint interface for trainers --------
        # agent_constraint_names must match the keys in infos["normalised"]["agent_constraints"].
        # global_constraint_names must match the keys in infos["normalised"]["global_constraints"].
        self.agent_constraint_names: list[str] = [
            "soc_step",
            "soc_end",
            "temp_step",
            "temp_end",
            "gen_ramp",
        ]
        self.global_constraint_names: list[str] = ["voltage"]
        # Per-constraint normalizer: total violation is divided by this before dual update.
        self.agent_constraint_denoms: dict[str, int] = {
            "soc_step": max(1, self.n_bat),
            "soc_end": max(1, self.n_bat),
            "temp_step": max(1, self.n_hp),
            "temp_end": max(1, self.n_hp),
            "gen_ramp": max(1, self.n_gen),
        }
        # Write the placements back into the public config for reproducibility and test-env reuse.
        for agent_idx in range(self.num_agents):
            for local_device_idx, device_idx in enumerate(
                self.agent_device_indices[agent_idx]
            ):
                self.agent_configs[agent_idx]["devices"][local_device_idx][
                    "net_index"
                ] = int(self.device_net_indices[int(device_idx)])

        # Determine PF Method based on Mode
        if self.mode == "train":
            # Use the default differentiable method configured in the network class
            # (or we could expose a config for this)
            self.pf_method = None
        else:
            # Test mode: Use standard fast power flow (no gradients, while_loop)
            self.pf_method = "no_grad"

    # --- Data/profile hooks --------------------------------------------------

    # --- Data/profile hooks --------------------------------------------------

    def _init_data_profiles(self):
        """Initialize normalization defaults; exogenous episode data comes from provider batches at reset time."""
        provider_split = "train" if self.mode == "train" else "test"
        self.episode_provider.set_split(provider_split)
        self.data_size_eff = int(self.data_size)
        try:
            self._active_episode_batch = next(iter(self.episode_provider))
        except StopIteration:
            # Small datasets can leave a split empty after partitioning; fallback to train.
            self.episode_provider.set_split("train")
            self._active_episode_batch = next(iter(self.episode_provider))
        try:
            norm_stats = self.episode_provider.get_normalization_stats(provider_split)
            self.import_price_min = self._align_device_vector(
                jnp.asarray(norm_stats["import_price_min"], dtype=jnp.float32)
            )
            self.import_price_max = self._align_device_vector(
                jnp.asarray(norm_stats["import_price_max"], dtype=jnp.float32)
            )
            self.export_price_min = self._align_device_vector(
                jnp.asarray(norm_stats["export_price_min"], dtype=jnp.float32)
            )
            self.export_price_max = self._align_device_vector(
                jnp.asarray(norm_stats["export_price_max"], dtype=jnp.float32)
            )
            self.net_demand_min = self._align_device_vector(
                jnp.asarray(norm_stats["net_demand_min"], dtype=jnp.float32)
            )
            self.net_demand_max = self._align_device_vector(
                jnp.asarray(norm_stats["net_demand_max"], dtype=jnp.float32)
            )
            self.outdoor_temp_min = self._align_device_vector(
                jnp.asarray(norm_stats["outdoor_temp_min"], dtype=jnp.float32)
            )
            self.outdoor_temp_max = self._align_device_vector(
                jnp.asarray(norm_stats["outdoor_temp_max"], dtype=jnp.float32)
            )
        except NotImplementedError:
            demand_profile = jnp.asarray(self._active_episode_batch["demand"], dtype=jnp.float32)
            solar_profile = jnp.asarray(self._active_episode_batch["solar"], dtype=jnp.float32)
            import_price = jnp.asarray(self._active_episode_batch["import_price"], dtype=jnp.float32)
            export_price = jnp.asarray(self._active_episode_batch["export_price"], dtype=jnp.float32)
            outdoor_temp = jnp.asarray(self._active_episode_batch["temperature"], dtype=jnp.float32)
            self.import_price_min = self._align_device_vector(
                jnp.min(import_price, axis=(0, 2))
            )
            self.import_price_max = self._align_device_vector(
                jnp.max(import_price, axis=(0, 2))
            )
            self.export_price_min = self._align_device_vector(
                jnp.min(export_price, axis=(0, 2))
            )
            self.export_price_max = self._align_device_vector(
                jnp.max(export_price, axis=(0, 2))
            )
            self.net_demand_min = self._align_device_vector(
                jnp.min(demand_profile - solar_profile, axis=(0, 2))
            )
            self.net_demand_max = self._align_device_vector(
                jnp.max(demand_profile - solar_profile, axis=(0, 2))
            )
            self.outdoor_temp_min = self._align_device_vector(
                jnp.min(outdoor_temp, axis=(0, 2))
            )
            self.outdoor_temp_max = self._align_device_vector(
                jnp.max(outdoor_temp, axis=(0, 2))
            )
        self.import_price = jnp.asarray(
            self._active_episode_batch["import_price"], dtype=jnp.float32
        )
        self.export_price = jnp.asarray(
            self._active_episode_batch["export_price"], dtype=jnp.float32
        )
        self.demand_profile = jnp.asarray(
            self._active_episode_batch["demand"], dtype=jnp.float32
        )
        self.solar_profile = jnp.asarray(
            self._active_episode_batch["solar"], dtype=jnp.float32
        )
        self.outdoor_temp_profile = jnp.asarray(
            self._active_episode_batch["temperature"], dtype=jnp.float32
        )
        # Avoid consuming one epoch element during env construction.
        iter(self.episode_provider)

    def set_active_episode_batch(self, episode_batch: dict[str, chex.Array]) -> None:
        self._active_episode_batch = episode_batch

    def _align_episode_devices(self, signal_ts: chex.Array) -> chex.Array:
        """Match provider device axis to the configured env device count."""
        signal_ts = jnp.asarray(signal_ts, dtype=jnp.float32)
        available = signal_ts.shape[0]
        if available >= self.num_devices:
            return signal_ts[: self.num_devices]
        repeats = (self.num_devices + available - 1) // available
        tiled = jnp.tile(signal_ts, (repeats, 1))
        return tiled[: self.num_devices]

    def _align_device_vector(self, values: chex.Array) -> chex.Array:
        """Match provider 1D device vector to configured env device count."""
        values = jnp.asarray(values, dtype=jnp.float32)
        available = values.shape[0]
        if available >= self.num_devices:
            return values[: self.num_devices]
        repeats = (self.num_devices + available - 1) // available
        tiled = jnp.tile(values, (repeats,))
        return tiled[: self.num_devices]

    def _build_state(
        self,
        episode_batch_idx,
        t,
        step_count,
        soc,
        indoor_temp,
        gen_p,
        outdoor_temp,
        sub_power,
        v_min_A,
        v_max_A,
        v_min_B,
        v_max_B,
        v_min_C,
        v_max_C,
        line_load,
        demand,
        solar,
        p_imp,
        p_exp,
        demand_ts,
        solar_ts,
        p_imp_ts,
        p_exp_ts,
        outdoor_temp_ts,
    ) -> State:
        # Input shapes:
        # data_idx, t, step_count: scalar ints
        # soc, indoor_temp, gen_p, outdoor_temp, demand, solar, p_imp, p_exp: (num_devices,)
        # sub_power, v_min_A, v_max_A, v_min_B, v_max_B, v_min_C, v_max_C, line_load: scalar
        dtype = jnp.float32
        return State(
            episode_batch_idx=episode_batch_idx,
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
            demand_ts=jnp.asarray(demand_ts, dtype=dtype),
            solar_ts=jnp.asarray(solar_ts, dtype=dtype),
            p_imp_ts=jnp.asarray(p_imp_ts, dtype=dtype),
            p_exp_ts=jnp.asarray(p_exp_ts, dtype=dtype),
            outdoor_temp_ts=jnp.asarray(outdoor_temp_ts, dtype=dtype),
            episode_length=self.episode_length,
        )

    def _default_init_state_arrays(
        self,
        perturb: bool = True,
        key: chex.PRNGKey | None = None,
    ):
        # Input shapes:
        # perturb: scalar bool
        # key: None or PRNGKey with shape (2,)
        # This function creates default initial state arrays based on the first time step of the profiles.
        # This is used when reset is called without an init_state, to ensure consistent initial conditions.
        # if perturb is True, we add a small random perturbation to make it more interesting for training. For testing/validation, we can set perturb to False for exact reproducibility.
        capacity_scaler = float(getattr(self.env_params, "capacity_scaler", 1.0))
        init_soc = jnp.array(
            [
                cfg.get("end_soc_target", 0) * capacity_scaler
                for cfg in self.device_configs
            ],
            dtype=jnp.float32,
        )
        init_indoor_temp = jnp.array(
            [cfg.get("theta_r", 0) for cfg in self.device_configs], dtype=jnp.float32
        )
        init_gen_p = jnp.array(
            [cfg.get("p_min", 0) * capacity_scaler for cfg in self.device_configs],
            dtype=jnp.float32,
        )
        if perturb:
            # add some perturbation to make it more interesting for training.
            minval = -0.5  # 50%
            maxval = 0.8  # 80%

            bat_cap_max = jnp.array(
                [
                    cfg.get("capacity", 0) * capacity_scaler
                    for cfg in self.device_configs
                ],
                dtype=jnp.float32,
            )
            bat_cap_min = jnp.array(
                [0.0 for cfg in self.device_configs], dtype=jnp.float32
            )
            hp_temp_max = jnp.array(
                [
                    cfg.get("theta_r", 0) + cfg.get("deadband", 0)
                    for cfg in self.device_configs
                ],
                dtype=jnp.float32,
            )
            hp_temp_min = jnp.array(
                [
                    cfg.get("theta_r", 0) - cfg.get("deadband", 0)
                    for cfg in self.device_configs
                ],
                dtype=jnp.float32,
            )
            gen_p_max = jnp.array(
                [cfg.get("p_max", 0) * capacity_scaler for cfg in self.device_configs],
                dtype=jnp.float32,
            )
            gen_p_min = jnp.array(
                [cfg.get("p_min", 0) * capacity_scaler for cfg in self.device_configs],
                dtype=jnp.float32,
            )

            if key is None:
                key = jax.random.PRNGKey(self.profile_seed)
            key_soc, key_indoor_temp, key_gen_p = jax.random.split(key, 3)
            init_soc += (
                jax.random.uniform(
                    key_soc, init_soc.shape, minval=minval, maxval=maxval
                )
                * (bat_cap_max - bat_cap_min)
                * 0.5
            )
            init_indoor_temp += (
                jax.random.uniform(
                    key_indoor_temp,
                    init_indoor_temp.shape,
                    minval=minval,
                    maxval=maxval,
                )
                * (hp_temp_max - hp_temp_min)
                * 0.5
            )
            init_gen_p += jax.random.uniform(
                key_gen_p, init_gen_p.shape, minval=minval, maxval=maxval
            ) * (gen_p_max - gen_p_min)

            # clip them to be within the valid ranges (e.g., SoC should be between 0 and capacity, indoor temp should be within reasonable bounds, gen_p should be between p_min and p_max)
            init_soc = jnp.clip(init_soc, bat_cap_min, bat_cap_max)
            init_indoor_temp = jnp.clip(init_indoor_temp, hp_temp_min, hp_temp_max)
            init_gen_p = jnp.clip(init_gen_p, gen_p_min, gen_p_max)

        return (init_soc, init_indoor_temp, init_gen_p)

    # --- Public MARL interface ----------------------------------------------

    @partial(jax.jit, static_argnums=(0,))
    def reset(
        self,
        key: chex.PRNGKey,
        episode_batch: dict[str, chex.Array] | None = None,
        episode_batch_idx: int | chex.Array | None = None,
        init_state_arrays: tuple[chex.Array, chex.Array, chex.Array] | None = None,
    ) -> tuple[dict[str, chex.Array], State]:
        # Input shapes:
        # key: PRNGKey with shape (2,)
        # episode_batch_idx: None or scalar int
        # init_state_arrays: None or tuple of three arrays, each with shape (num_devices,)
        key, init_state_key = jax.random.split(key)
        if episode_batch is None:
            if self._active_episode_batch is None:
                raise ValueError(
                    "reset() requires episode_batch or a previously set active batch."
                )
            episode_batch = self._active_episode_batch
        if episode_batch_idx is None:
            episode_batch_idx = jnp.asarray(0, dtype=jnp.int32)

        if init_state_arrays is None:
            init_state_arrays = self._default_init_state_arrays(key=init_state_key)

        batch_size = episode_batch["demand"].shape[0]
        episode_batch_idx = episode_batch_idx % batch_size
        demand_ts = self._align_episode_devices(episode_batch["demand"][episode_batch_idx])
        solar_ts = self._align_episode_devices(episode_batch["solar"][episode_batch_idx])
        p_imp_ts = self._align_episode_devices(
            episode_batch["import_price"][episode_batch_idx]
        )
        p_exp_ts = self._align_episode_devices(
            episode_batch["export_price"][episode_batch_idx]
        )
        outdoor_temp_ts = self._align_episode_devices(
            episode_batch["temperature"][episode_batch_idx]
        )

        # Build the full concrete-device state used internally by the environment.
        state = self._build_state(
            episode_batch_idx=episode_batch_idx,
            t=0,
            step_count=0,
            soc=init_state_arrays[0],
            indoor_temp=init_state_arrays[1],
            gen_p=init_state_arrays[2],
            outdoor_temp=outdoor_temp_ts[:, 0],
            sub_power=0.0,
            v_min_A=1.0,
            v_max_A=1.0,
            v_min_B=1.0,
            v_max_B=1.0,
            v_min_C=1.0,
            v_max_C=1.0,
            line_load=0.0,
            demand=demand_ts[:, 0],
            solar=solar_ts[:, 0],
            p_imp=p_imp_ts[:, 0],
            p_exp=p_exp_ts[:, 0],
            demand_ts=demand_ts,
            solar_ts=solar_ts,
            p_imp_ts=p_imp_ts,
            p_exp_ts=p_exp_ts,
            outdoor_temp_ts=outdoor_temp_ts,
        )

        # Voltage observations are computed per concrete device and then mapped back
        # to the grouped agent interface in get_obs(...).
        obs = self.get_obs(
            state, voltage_obs=jnp.ones(self.num_devices, dtype=jnp.float32)
        )
        return obs, state

    @partial(jax.jit, static_argnums=(0,))
    def step_env(
        self, key: chex.PRNGKey, state: State, actions: dict[str, chex.Array]
    ) -> tuple[dict[str, chex.Array], State, dict, dict[str, bool], dict[str, Any]]:
        """
        Execute one grouped-agent environment step.

        Protocol order is fixed on purpose:
        battery batch -> heat-pump batch -> generator batch -> network block.
        Users who want different device physics usually customize the blocks;
        users who want a different observation or reward view usually customize
        ``get_obs`` or the final ``infos`` assembly below.
        """
        # Input shapes:
        # key: PRNGKey with shape (2,)
        # state.soc, state.indoor_temp, state.gen_p_prev, state.outdoor_temp,
        # state.demand, state.solar, state.p_imp, state.p_exp: (num_devices,)
        # actions[agent_name]: (num_devices_owned_by_agent,)
        # ==== this block corresponds to the "Protocol Scheduler user-defined execution order" step in software_structure.md
        # The current prototype keeps a fixed protocol:
        # battery block batch -> heat-pump block batch -> generator block batch -> network block.
        # Convert grouped agent actions into one flat action per concrete device.
        raw_action_batch = self._agent_actions_to_device_actions(actions)

        # Initialize the next physical state with the current values.
        next_soc = state.soc
        next_indoor_temp = state.indoor_temp
        next_gen_p = state.gen_p_prev
        buffers = self._init_step_buffers()
        bat_idc = self.bat_indices if self.batched_batteries is not None else None
        hp_idc = self.hp_indices if self.batched_heat_pumps is not None else None
        gen_idc = self.gen_indices if self.batched_gens is not None else None

        next_soc, buffers, res_bat = self._run_typed_block(
            batched_block=self.batched_batteries,
            block_cls=BlockBattery,
            device_idx=bat_idc,
            next_state_array=next_soc,
            state=state,
            raw_action_batch=raw_action_batch,
            buffers=buffers,
        )
        next_indoor_temp, buffers, res_hp = self._run_typed_block(
            batched_block=self.batched_heat_pumps,
            block_cls=BlockHeatPump,
            device_idx=hp_idc,
            next_state_array=next_indoor_temp,
            state=state,
            raw_action_batch=raw_action_batch,
            buffers=buffers,
        )
        next_gen_p, buffers, res_gen = self._run_typed_block(
            batched_block=self.batched_gens,
            block_cls=BlockGen,
            device_idx=gen_idc,
            next_state_array=next_gen_p,
            state=state,
            raw_action_batch=raw_action_batch,
            buffers=buffers,
        )

        # ==== this block corresponds to the "Network / Physics Blocks" step in software_structure.md
        # Convert active-power-like device contributions into complex nodal injections in VA.
        device_net_load_contribs_va = (
            buffers.net_load_contribs + 0.2j * buffers.net_load_contribs
        ).astype(jnp.complex64) * 1000.0

        # Run the network block once after all typed device batches have updated.
        res_network = self.network.step(
            state, device_net_load_contribs_va, pf_method=self.pf_method
        )
        v_mag, i_mag, v_local_obs = res_network.next_phys_state
        substation_power = res_network.net_load_contrib
        line_load = res_network.actual_power

        total_raw_voltage_vio_pu = jnp.asarray(
            res_network.raw_voltage_vio, dtype=jnp.float32
        )
        total_normalised_voltage_vio = jnp.asarray(
            res_network.normalised_voltage_vio, dtype=jnp.float32
        )

        # ==== this block corresponds to the "Accounting and evaluation compute costs and violations" step in software_structure.md
        # First compute the agent meter bill from the netted home import/export power.
        agent_net_load_contribs = self._sum_devices_to_agents(buffers.net_load_contribs)
        agent_meter_imports = jax.nn.relu(agent_net_load_contribs)
        agent_meter_exports = jax.nn.relu(-agent_net_load_contribs)
        # The prototype assumes one shared tariff per agent/home.
        # Use the first owned concrete device as the tariff source because the current data
        # pipeline repeats the same price profile across all devices in a home.
        agent_p_imp = state.p_imp[self.agent_meter_device_idx]
        agent_p_exp = state.p_exp[self.agent_meter_device_idx]
        agent_energy_cost = (
            agent_meter_imports * agent_p_imp - agent_meter_exports * agent_p_exp
        ) * self.dt
        agent_local_raw_cost = self._sum_devices_to_agents(buffers.local_raw_cost)
        agent_raw_cost = (agent_local_raw_cost + agent_energy_cost).astype(jnp.float32)

        # Aggregate normalised violations (used for training) to agent order.
        agent_normalised_soc_vio = self._sum_devices_to_agents(
            buffers.normalised_soc_vio
        )
        agent_normalised_end_soc_vio = self._sum_devices_to_agents(
            buffers.normalised_end_soc_vio
        )
        agent_normalised_temp_vio = self._sum_devices_to_agents(
            buffers.normalised_temp_vio
        )
        agent_normalised_end_temp_vio = self._sum_devices_to_agents(
            buffers.normalised_end_temp_vio
        )
        agent_normalised_ramp_vio = self._sum_devices_to_agents(
            buffers.normalised_ramp_vio
        )

        # Aggregate raw physical violations (used for logging/original info) to agent order.
        raw_vios = self._build_raw_violation_buffers(
            bat_idx=bat_idc,
            bat_result=res_bat,
            hp_idx=hp_idc,
            hp_result=res_hp,
            gen_idx=gen_idc,
            gen_result=res_gen,
        )
        agent_raw_soc_vio = self._sum_devices_to_agents(raw_vios.soc_step)
        agent_raw_end_soc_vio = self._sum_devices_to_agents(raw_vios.soc_end)
        agent_raw_temp_vio = self._sum_devices_to_agents(raw_vios.temp_step)
        agent_raw_end_temp_vio = self._sum_devices_to_agents(raw_vios.temp_end)
        agent_raw_ramp_vio = self._sum_devices_to_agents(raw_vios.ramp)

        # Clamp the next time index to stay within profile bounds when reading exogenous data.
        t_safe = jnp.clip(state.t + 1, 0, self.episode_length - 1)
        # Restrict the voltage summary to valid non-zero network phases.
        v_valid = v_mag[self.network.non_zero_idx]
        # Slice phase-A voltages while masking the other phases with NaN.
        v_A = jnp.where(self.network.non_zero_idx % 3 == 0, v_valid, jnp.nan)
        # Slice phase-B voltages while masking the other phases with NaN.
        v_B = jnp.where(self.network.non_zero_idx % 3 == 1, v_valid, jnp.nan)
        # Slice phase-C voltages while masking the other phases with NaN.
        v_C = jnp.where(self.network.non_zero_idx % 3 == 2, v_valid, jnp.nan)

        # Build the next full environment state after all blocks have executed.
        next_state = self._build_state(
            episode_batch_idx=state.episode_batch_idx,
            t=state.t + 1,
            step_count=state.step_count + 1,
            soc=next_soc,
            indoor_temp=next_indoor_temp,
            gen_p=next_gen_p,
            outdoor_temp=state.outdoor_temp_ts[:, t_safe],
            sub_power=substation_power,
            v_min_A=jnp.nanmin(v_A),
            v_max_A=jnp.nanmax(v_A),
            v_min_B=jnp.nanmin(v_B),
            v_max_B=jnp.nanmax(v_B),
            v_min_C=jnp.nanmin(v_C),
            v_max_C=jnp.nanmax(v_C),
            line_load=line_load,
            demand=state.demand_ts[:, t_safe],
            solar=state.solar_ts[:, t_safe],
            p_imp=state.p_imp_ts[:, t_safe],
            p_exp=state.p_exp_ts[:, t_safe],
            demand_ts=state.demand_ts,
            solar_ts=state.solar_ts,
            p_imp_ts=state.p_imp_ts,
            p_exp_ts=state.p_exp_ts,
            outdoor_temp_ts=state.outdoor_temp_ts,
        )

        # Terminate the episode once the time index reaches the configured horizon.
        done = next_state.t >= self.episode_length
        # Broadcast the same done flag to all agents for the MARL API.
        dones = {a: done for a in self.agents}
        dones["__all__"] = done

        # Protect normalization scalars against empty typed fleets and zero mean power.
        mean_power_scale = jnp.maximum(
            self.max_power_list.mean(), jnp.asarray(1e-6, dtype=jnp.float32)
        )

        # ==== this block corresponds to the "Map results back to agents" step in software_structure.md
        infos = {
            "normalised": {
                "agent_costs": (agent_raw_cost / mean_power_scale * 200).astype(
                    jnp.float32
                ),
                "agent_constraints": {
                    "soc_step": agent_normalised_soc_vio.astype(jnp.float32),
                    "soc_end": agent_normalised_end_soc_vio.astype(jnp.float32),
                    "temp_step": agent_normalised_temp_vio.astype(jnp.float32),
                    "temp_end": agent_normalised_end_temp_vio.astype(jnp.float32),
                    "gen_ramp": agent_normalised_ramp_vio.astype(jnp.float32),
                },
                "global_cost_extra": jnp.float32(0.0),
                "global_constraints": {
                    "voltage": total_normalised_voltage_vio,
                },
            },
            "original": {
                "agent_costs_GBP": agent_raw_cost.astype(jnp.float32),
                "agent_constraints": {
                    "soc_step_kWh": agent_raw_soc_vio,
                    "soc_end_kWh": agent_raw_end_soc_vio,
                    "temp_step_degC": agent_raw_temp_vio,
                    "temp_end_degC": agent_raw_end_temp_vio,
                    "gen_ramp_kW": agent_raw_ramp_vio,
                },
                "global_cost_extra_GBP": jnp.float32(0.0),
                "global_constraints": {
                    "voltage_pu": total_raw_voltage_vio_pu,
                },
            },
        }

        # ==== this block corresponds to the "Structured Step Output next observations cost terms constraint violations metrics" step in software_structure.md
        # Build the next agent observations from the concrete-device local observations.
        obs_dict = self.get_obs(next_state, v_local_obs)

        return obs_dict, next_state, {}, dones, infos

    def get_obs(self, state: State, voltage_obs: chex.Array) -> dict[str, chex.Array]:
        """
        Build grouped-agent observations from flattened device state.

        This is the main hook to customize observation design without changing
        the rest of the environment protocol.

        Input shapes:
           - state.soc, state.indoor_temp, state.gen_p_prev, state.outdoor_temp,
             state.demand, state.solar, state.p_imp, state.p_exp: (num_devices,)
           - voltage_obs: (num_devices,)
        Normalizes:
           - Bat SoC -> SoC / Capacity
           - HP Temp -> (T_in - setpoint) / deadband
           - Gen P   -> P_prev / P_max
        Features per concrete device:
           [t_norm, resource_norm, net_demand_norm, p_imp, p_exp,
            outdoor_temp, urgency, v_local_norm]
        """
        # Clamp the time index before reading exogenous profiles.
        t_safe = jnp.minimum(state.t, self.episode_length - 1)
        # Read the exogenous signals already stored in the state.
        curr_demand = state.demand
        curr_solar = state.solar
        curr_outdoor_temp = state.outdoor_temp
        curr_p_imp = state.p_imp
        curr_p_exp = state.p_exp
        # Express the remaining horizon as a normalized fraction for urgency features.
        remaining_steps = (
            jnp.maximum(
                jnp.asarray(1.0, dtype=jnp.float32),
                jnp.asarray(self.episode_length - t_safe, dtype=jnp.float32),
            )
            / self.episode_length
        )

        # --- Resource Normalization ---
        # Normalize fields by their respective max capacities.
        # Since indices are exclusive, we can just add them up.

        # Allocate one normalized resource feature per concrete device.
        norm_resource = jnp.zeros(self.num_devices, dtype=jnp.float32)
        # Allocate one urgency feature per concrete device.
        urgency = jnp.zeros(self.num_devices, dtype=jnp.float32)
        # Use capacity-like magnitudes for safe normalization of battery states.
        caps = self.capacity_list + 1e-5
        # Use maximum power magnitudes for safe normalization of generator states.
        pmaxs = self.max_power_list + 1e-5
        # Compute the local net demand signal seen by each concrete device.
        net_demand_raw = curr_demand - curr_solar

        if self.batched_batteries is not None:
            # Select the concrete battery indices.
            b_idx = self.bat_indices
            # Read battery terminal targets from the batched block struct.
            bat_targets = jnp.asarray(
                self.batched_batteries.end_soc_target, dtype=jnp.float32
            )
            # Normalize battery SoC by battery capacity.
            norm_resource = norm_resource.at[b_idx].set(state.soc[b_idx] / caps[b_idx])
            # Measure how urgently the battery should move toward its terminal SoC target.
            urgency = urgency.at[b_idx].set(
                (bat_targets - state.soc[b_idx]) / (remaining_steps) / (caps[b_idx] / 2)
            )

        if self.batched_heat_pumps is not None:
            # Select the concrete heat-pump indices.
            h_idx = self.hp_indices
            # Read heat-pump terminal temperature targets from the batched block struct.
            hp_targets = jnp.asarray(
                self.batched_heat_pumps.end_temp_target, dtype=jnp.float32
            )
            # Normalize indoor temperature deviation by the configured deadband.
            temp_dev = (state.indoor_temp[h_idx] - self.hp_setpoint_list[h_idx]) / (
                self.hp_deadband_list[h_idx] + 1e-5
            )
            norm_resource = norm_resource.at[h_idx].set(temp_dev)
            # Measure how urgently the temperature should move toward the terminal comfort target.
            urgency = urgency.at[h_idx].set(
                (hp_targets - state.indoor_temp[h_idx])
                / (remaining_steps)
                / (self.hp_deadband_list[h_idx] + 1e-5)
            )

        if self.batched_gens is not None:
            # Select the concrete generator indices.
            g_idx = self.gen_indices
            # Normalize generator output by the generator maximum power.
            norm_resource = norm_resource.at[g_idx].set(
                state.gen_p_prev[g_idx] / pmaxs[g_idx]
            )

        # Normalize exogenous signals using split-level statistics.
        net_demand_norm = (net_demand_raw - self.net_demand_min) / (
            self.net_demand_max - self.net_demand_min + 1e-5
        )
        curr_p_imp_norm = (curr_p_imp - self.import_price_min) / (
            self.import_price_max - self.import_price_min + 1e-5
        )
        curr_p_exp_norm = (curr_p_exp - self.export_price_min) / (
            self.export_price_max - self.export_price_min + 1e-5
        )
        curr_outdoor_temp_norm = (curr_outdoor_temp - self.outdoor_temp_min) / (
            self.outdoor_temp_max - self.outdoor_temp_min + 1e-5
        )

        # Broadcast the normalized time step to every concrete device.
        t_norm = jnp.broadcast_to(
            jnp.asarray(t_safe, dtype=jnp.float32)
            / jnp.asarray(self.episode_length, dtype=jnp.float32),
            (self.num_devices,),
        )

        # Use half the admissible voltage band to normalize local voltage deviations around 1.0 p.u.
        voltage_half_band = jnp.maximum(
            jnp.asarray(
                (self.network.v_max - self.network.v_min) / 2.0, dtype=jnp.float32
            ),
            jnp.asarray(1e-6, dtype=jnp.float32),
        )
        # Normalize local voltage observations on a roughly unit scale.
        v_local_norm = (
            jnp.asarray(voltage_obs, dtype=jnp.float32) - 1.0
        ) / voltage_half_band

        # Stack the per-device observation features along the feature axis.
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
            ],
            axis=-1,
        ).astype(jnp.float32)

        # Concatenate each agent's owned concrete-device vectors in its fixed local order.
        agent_obs = self._build_agent_obs(obs_vecs)
        # Return observations in the standard MARL dictionary format.
        return {a: agent_obs[i] for i, a in enumerate(self.agents)}


# --- Demo helpers -------------------------------------------------------------


def build_plot_demo_agent_configs() -> list[dict[str, Any]]:
    """Minimal grouped-agent config template for debugging and plotting."""
    return [
        {
            "agent_name": "agent_home_0",
            "devices": [
                {
                    "type": "battery",
                    "device_name": "battery_main",
                    "capacity": 9.0,
                    "max_power": 4.0,
                    "end_soc_target": 4.5,
                    "solar_scaler": 0.8,
                },
                {
                    "type": "heat_pump",
                    "device_name": "heat_pump_main",
                    "p_rated": 5.6,
                    "p_rated_ref": 5.6,
                    "c_th": 2.0,
                    "r_th": 5.0,
                    "cop": 2.25,
                    "theta_r": 20.0,
                    "end_temp_target": 20.0,
                    "deadband": 1.0,
                    "temp_t_penalty_coeff": 1.0,
                    "temp_end_penalty_coeff": 2.0,
                },
            ],
        },
        {
            "agent_name": "agent_home_1",
            "devices": [
                {
                    "type": "battery",
                    "device_name": "battery_aux",
                    "capacity": 10.5,
                    "max_power": 5.0,
                    "end_soc_target": 5.25,
                    "solar_scaler": 1.0,
                },
                {
                    "type": "heat_pump",
                    "device_name": "heat_pump_living",
                    "p_rated": 5.2,
                    "p_rated_ref": 5.6,
                    "c_th": 2.1,
                    "r_th": 5.0,
                    "cop": 2.25,
                    "theta_r": 20.0,
                    "end_temp_target": 20.0,
                    "deadband": 1.0,
                    "temp_t_penalty_coeff": 1.0,
                    "temp_end_penalty_coeff": 2.0,
                },
            ],
        },
        {
            "agent_name": "agent_home_2",
            "devices": [
                {
                    "type": "battery",
                    "device_name": "battery_peak",
                    "capacity": 11.0,
                    "max_power": 5.5,
                    "end_soc_target": 5.5,
                    "solar_scaler": 1.2,
                },
                {
                    "type": "gen",
                    "device_name": "gen_roof",
                    "p_max": 4.8,
                    "p_min": 0.96,
                    "ramp_up": 0.5,
                    "ramp_down": 0.5,
                    "solar_scaler": 0.9,
                },
            ],
        },
    ]


def plot_main():
    # Input shapes:
    # no external inputs; this helper builds its own env, rng key, and random actions internally
    from ..viz.rollout_viz_tools import plot_grouped_rollout

    key = jax.random.PRNGKey(42)

    # Initialize environment with configs
    env = DistNetEnv(agent_configs=build_plot_demo_agent_configs(), dt=0.5, mode="test")

    key, reset_key = jax.random.split(key)
    # specify data_idx for comparability
    data_idx = 2
    obs, state = env.reset(reset_key, episode_batch_idx=data_idx)

    # Initialize history lists
    soc_hist = []
    indoor_temp_hist = []
    gen_p_hist = []
    power_hist = []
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
        gen_p_hist.append(state.gen_p_prev)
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

        key, step_key = jax.random.split(key)
        device_power, _ = env._compute_actual_power_from_actions(state, actions)
        obs, state, _, dones, _ = env.step_env(step_key, state, actions)
        power_hist.append(device_power)

        if i % 20 == 0:
            print(f"Step {state.t}/{env.episode_length}...")

        if dones["__all__"]:
            break

    print("Simulation finished.")

    # Stack lists
    soc_hist = jnp.vstack(soc_hist).T
    indoor_temp_hist = jnp.vstack(indoor_temp_hist).T
    gen_p_hist = jnp.vstack(gen_p_hist).T
    power_hist = jnp.vstack(power_hist).T
    solar_hist = jnp.vstack(solar_hist).T
    demand_hist = jnp.vstack(demand_hist).T
    substation_power_hist = jnp.array(substation_power_hist)
    v_min_A_hist = jnp.array(v_min_A_hist)
    v_max_A_hist = jnp.array(v_max_A_hist)
    v_min_B_hist = jnp.array(v_min_B_hist)
    v_max_B_hist = jnp.array(v_max_B_hist)
    v_min_C_hist = jnp.array(v_min_C_hist)
    v_max_C_hist = jnp.array(v_max_C_hist)

    # DistNetEnv always exposes agents as ordered device groups, even when a group has one device.
    plot_grouped_rollout(
        env,
        soc_hist,
        indoor_temp_hist,
        gen_p_hist,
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
        data_idx=data_idx,
    )


if __name__ == "__main__":
    # Disable JIT for easier debugging if needed, though plot_main works with JIT too
    # config.update("jax_disable_jit", True)
    plot_main()
