"""
Grouped-agent distribution-network environment.

Reading guide for users:
1. Start with ``DistNetEnv.__init__`` to see the public customization surface.
2. Use ``agent_configs`` to decide which devices each agent owns.
3. Use ``network_name`` and ``EnvParams`` to change the feeder/network limits.
4. Use ``episode_provider`` to supply compact agent and device profile data.
5. Use ``get_obs`` if you want a different observation design.

Internally the environment flattens concrete devices and executes typed device
blocks with JAX vectorization, then maps controllable and passive power back to
grouped agents.
"""

import jax
import jax.numpy as jnp
import chex
import copy
from flax import struct
from functools import partial
from typing import Any, NamedTuple, TypeAlias

from ..data.profile_data import (
    AGENT_DATA_GROUP,
    CONTROLLABLE_DEVICE_TYPES as PROFILE_CONTROLLABLE_DEVICE_TYPES,
    NON_CONTROLLABLE_DEVICE_TYPES as PROFILE_NON_CONTROLLABLE_DEVICE_TYPES,
    SUPPORTED_DEVICE_TYPES as PROFILE_SUPPORTED_DEVICE_TYPES,
    flatten_config_devices,
)
from ..data.providers import BaseEpisodeProvider
from ..jaxmarl_util.spaces import Box
from .env_blocks import (
    BlockBattery,
    BlockGen,
    BlockHeatPump,
    BlockNetwork,
    BlockNonControllableDemand,
    BlockNonControllableSolar,
)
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
    """Global system state.

    Physical device state, demand, solar, and outdoor temperature are float32
    with shape ``(D,)``. Import and export prices are float32 with shape
    ``(A,)``. Network summaries and penalty coefficients are scalar float32.
    """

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
    voltage_penalty_coeff: float = 0.0


EpisodeStep: TypeAlias = dict[str, dict[str, chex.Array]]


class ExogenousStep(NamedTuple):
    """Current exogenous data in device order ``(D,)`` and agent order ``(A,)``."""

    demand: jnp.ndarray
    solar: jnp.ndarray
    p_imp: jnp.ndarray
    p_exp: jnp.ndarray
    outdoor_temp: jnp.ndarray


class StepBuffers(NamedTuple):
    """Per-device step workspace accumulated before agent-level aggregation."""

    net_load_contribs: jnp.ndarray  # float32 (D,)
    local_raw_cost: jnp.ndarray  # float32 (D,)
    normalised_violations: jnp.ndarray  # float32 (D, 5)


class AgentStepMetrics(NamedTuple):
    """Agent-level float32 vectors, each with shape ``(A,)``."""

    net_load: jnp.ndarray
    raw_cost: jnp.ndarray
    normalised_soc_vio: jnp.ndarray
    normalised_end_soc_vio: jnp.ndarray
    normalised_temp_vio: jnp.ndarray
    normalised_end_temp_vio: jnp.ndarray
    normalised_ramp_vio: jnp.ndarray


class ControllableStep(NamedTuple):
    """Results from the three controllable device-type batches."""

    next_soc: jnp.ndarray  # float32 (D,)
    next_indoor_temp: jnp.ndarray  # float32 (D,)
    next_gen_p: jnp.ndarray  # float32 (D,)
    buffers: StepBuffers
    battery_result: Any | None
    heat_pump_result: Any | None
    generator_result: Any | None


class RawViolationBuffers(NamedTuple):
    """Agent-level raw violations used to populate infos['original']."""

    soc_step: jnp.ndarray  # float32 (A,)
    soc_end: jnp.ndarray  # float32 (A,)
    temp_step: jnp.ndarray  # float32 (A,)
    temp_end: jnp.ndarray  # float32 (A,)
    ramp: jnp.ndarray  # float32 (A,)


@register_env("DistNet-v0")
class DistNetEnv(SAGEflexBase):
    """
    Grouped-agent environment for distribution-network control.

    Public customization surface:

    - ``agent_configs``: choose which devices each agent owns.
    - ``network_name`` / ``EnvParams``: choose feeder physics and limits.
    - ``episode_provider``: supply compact agent and device profile data.
    - ``get_obs``: change the observation design while keeping the same step
      protocol.

    Internal execution model:

    - The public grouped-agent config is flattened into concrete devices once.
    - Step-time execution runs typed device batches in a fixed order.
    - Results are aggregated back to grouped-agent observations and infos.
    """

    SUPPORTED_DEVICE_TYPES: set[str] = set(PROFILE_SUPPORTED_DEVICE_TYPES)
    CONTROLLABLE_DEVICE_TYPES: set[str] = set(
        PROFILE_CONTROLLABLE_DEVICE_TYPES
    )

    # --- Configuration and grouped-agent wiring helpers ---------------------

    @staticmethod
    def _validate_provider_structure(
        episode_provider: BaseEpisodeProvider,
        agent_configs: list[dict[str, Any]],
    ) -> None:
        """Require provider targets and passive peaks to match agent configs."""
        agent_names = tuple(
            str(agent_config["agent_name"]) for agent_config in agent_configs
        )
        flat_devices = flatten_config_devices(agent_configs)
        expected_device_signature = tuple(
            (
                str(device["agent_name"]),
                str(device["device_name"]),
                str(device["device_type"]),
                float(device["profile_scale"]),
            )
            for device in flat_devices
        )
        if episode_provider.agent_signature != agent_names:
            raise ValueError(
                "EpisodeProvider agent structure does not match agent_configs: "
                f"provider={episode_provider.agent_signature}, "
                f"config={agent_names}."
            )
        if episode_provider.device_signature != expected_device_signature:
            raise ValueError(
                "EpisodeProvider device structure does not match agent_configs: "
                f"provider={episode_provider.device_signature}, "
                f"config={expected_device_signature}."
            )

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
        # Store the action-bearing device indices owned by each agent.
        agent_controllable_device_indices: list[tuple[int, ...]] = []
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
            agent_name = str(agent_cfg.get("agent_name", "")).strip()
            if not agent_name:
                raise ValueError(
                    f"agent_configs[{agent_idx}] must define a non-empty agent_name."
                )
            if agent_name in used_agent_names:
                raise ValueError(f"Duplicate agent_name detected: {agent_name!r}.")
            used_agent_names.add(agent_name)
            agent_names.append(agent_name)

            if "devices" not in agent_cfg:
                raise ValueError(
                    f"agent_configs[{agent_idx}] must use the canonical `devices` list format."
                )
            raw_device_entries = agent_cfg["devices"]
            if not isinstance(raw_device_entries, list) or not raw_device_entries:
                raise ValueError(
                    f"agent_configs[{agent_idx}].devices must be a non-empty list."
                )

            # agent_cfg is user-specified config, which may have imcomplete fields. The following maintains a config that is complete by filling with defaults.
            agent_cfg_complete_i: dict[str, Any] = {
                "agent_name": agent_name,
                "devices": [],
            }
            # Record the flattened concrete device indices owned by this agent.
            device_indices: list[int] = []
            # Record the subset that consumes policy actions.
            controllable_device_indices: list[int] = []
            # Record ordered device types for later plotting and metadata.
            device_types_for_agent: list[str] = []
            # Record ordered device names for later plotting and metadata.
            device_names_for_agent: list[str] = []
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

                device_name = str(device_cfg.get("device_name", "")).strip()
                if not device_name:
                    raise ValueError(
                        f"agent_configs[{agent_idx}] device entry {local_device_idx} must define a non-empty device_name."
                    )
                if device_name in device_names_for_agent:
                    raise ValueError(
                        f"agent_configs[{agent_idx}] has duplicate device_name "
                        f"{device_name!r}."
                    )

                # Record the concrete device type explicitly for SAGEflexBase parsing.
                device_cfg["type"] = device_type
                # Keep a readable local name for plotting and debugging.
                device_cfg["device_name"] = device_name
                if device_type in self.CONTROLLABLE_DEVICE_TYPES:
                    device_cfg["action_type"] = device_cfg.get(
                        "action_type",
                        action_type,
                    )
                    device_cfg["action_nbins"] = device_cfg.get(
                        "action_nbins",
                        action_nbins,
                    )
                    user_action_dim = int(device_cfg.get("action_dim", 1))
                    if user_action_dim != 1:
                        raise ValueError(
                            f"agent_configs[{agent_idx}] device entry "
                            f"{local_device_idx} requested action_dim="
                            f"{user_action_dim}, but DistNetEnv requires scalar "
                            "device power outputs."
                        )
                    device_cfg["action_dim"] = 1
                    controllable_device_indices.append(len(device_configs))
                else:
                    action_fields = {
                        "action_type",
                        "action_nbins",
                        "action_dim",
                    } & set(device_cfg)
                    if action_fields:
                        raise ValueError(
                            f"agent_configs[{agent_idx}] passive {device_type!r} "
                            f"device must not define action fields: "
                            f"{sorted(action_fields)}."
                        )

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
            if not controllable_device_indices:
                raise ValueError(
                    f"agent_configs[{agent_idx}] must contain at least one "
                    "controllable battery, heat_pump, or gen device."
                )
            agent_controllable_device_indices.append(
                tuple(controllable_device_indices)
            )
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
            tuple(agent_controllable_device_indices),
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

    def _build_agent_obs(
        self,
        controllable_obs_vecs: chex.Array,
    ) -> tuple[chex.Array, ...]:
        """Group float32 ``(C, F)`` rows into one flat observation per agent."""
        agent_obs: list[chex.Array] = []
        start = 0
        for action_dim in self.agent_action_dims:
            end = start + action_dim
            agent_obs.append(jnp.reshape(controllable_obs_vecs[start:end], (-1,)))
            start = end
        return tuple(agent_obs)

    def _agent_actions_to_device_actions(
        self, actions: dict[str, chex.Array]
    ) -> chex.Array:
        """Map grouped actions to float32 ``(D, 1)`` with one scatter."""
        grouped_actions = []
        for agent_idx, agent_name in enumerate(self.agents):
            grouped_actions.append(
                jnp.asarray(actions[agent_name], dtype=jnp.float32).reshape(
                    (self.agent_action_dims[agent_idx],)
                )
            )
        controllable_actions = jnp.concatenate(grouped_actions, axis=0)
        return jnp.zeros(
            (self.num_devices, 1),
            dtype=jnp.float32,
        ).at[self.controllable_indices, 0].set(controllable_actions)

    def _compute_actual_power_from_actions(
        self,
        state: State,
        actions: dict[str, chex.Array],
    ) -> tuple[chex.Array, chex.Array]:
        # Input shapes:
        # state.soc, state.indoor_temp, state.gen_p_prev, state.outdoor_temp,
        # state.demand, state.solar: float32 (D,)
        # state.p_imp, state.p_exp: float32 (A,)
        # actions[agent_name]: float32 (C_agent,)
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

    def _run_non_controllable_blocks(self, state: State) -> StepBuffers:
        """Run demand and solar blocks and initialize the device-step buffers."""
        net_load_contribs = (
            BlockNonControllableDemand.step(state)
            + BlockNonControllableSolar.step(state)
        )
        return StepBuffers(
            net_load_contribs=net_load_contribs,
            local_raw_cost=jnp.zeros(self.num_devices, dtype=jnp.float32),
            # Columns: SoC step/end, temperature step/end, generator ramp.
            normalised_violations=jnp.zeros(
                (self.num_devices, 5),
                dtype=jnp.float32,
            ),
        )

    def _aggregate_agent_step(
        self,
        state: State,
        buffers: StepBuffers,
    ) -> AgentStepMetrics:
        """Aggregate all per-device step metrics with one scatter-add."""
        device_metrics = jnp.concatenate(
            [
                buffers.net_load_contribs[:, None],
                buffers.local_raw_cost[:, None],
                buffers.normalised_violations,
            ],
            axis=1,
        )
        agent_metrics = self._sum_devices_to_agents(device_metrics)
        agent_net_load = agent_metrics[:, 0]
        agent_energy_cost = (
            jax.nn.relu(agent_net_load) * state.p_imp
            - jax.nn.relu(-agent_net_load) * state.p_exp
        ) * self.dt
        return AgentStepMetrics(
            net_load=agent_net_load.astype(jnp.float32),
            raw_cost=(agent_metrics[:, 1] + agent_energy_cost).astype(jnp.float32),
            normalised_soc_vio=agent_metrics[:, 2],
            normalised_end_soc_vio=agent_metrics[:, 3],
            normalised_temp_vio=agent_metrics[:, 4],
            normalised_end_temp_vio=agent_metrics[:, 5],
            normalised_ramp_vio=agent_metrics[:, 6],
        )

    def _run_typed_block(
        self,
        batched_block,
        block_cls,
        device_idx: chex.Array,
        next_state_array: jnp.ndarray,
        state: State,
        raw_action_batch: jnp.ndarray,
        buffers: StepBuffers,
    ) -> tuple[jnp.ndarray, StepBuffers, Any | None]:
        if batched_block is None:
            return next_state_array, buffers, None

        v_step = jax.vmap(block_cls.step, in_axes=(0, None, None, 0))
        result = v_step(batched_block, state, raw_action_batch, device_idx)
        next_state_array, buffers = self._apply_block_result(
            device_idx=device_idx,
            block_cls=block_cls,
            result=result,
            next_state_array=next_state_array,
            buffers=buffers,
        )
        return next_state_array, buffers, result

    def _run_controllable_blocks(
        self,
        state: State,
        raw_action_batch: jnp.ndarray,
        buffers: StepBuffers,
    ) -> ControllableStep:
        """Run battery, heat-pump, and generator batches in protocol order."""
        next_soc, buffers, battery_result = self._run_typed_block(
            batched_block=self.batched_batteries,
            block_cls=BlockBattery,
            device_idx=self.bat_indices,
            next_state_array=state.soc,
            state=state,
            raw_action_batch=raw_action_batch,
            buffers=buffers,
        )
        next_indoor_temp, buffers, heat_pump_result = self._run_typed_block(
            batched_block=self.batched_heat_pumps,
            block_cls=BlockHeatPump,
            device_idx=self.hp_indices,
            next_state_array=state.indoor_temp,
            state=state,
            raw_action_batch=raw_action_batch,
            buffers=buffers,
        )
        next_gen_p, buffers, generator_result = self._run_typed_block(
            batched_block=self.batched_gens,
            block_cls=BlockGen,
            device_idx=self.gen_indices,
            next_state_array=state.gen_p_prev,
            state=state,
            raw_action_batch=raw_action_batch,
            buffers=buffers,
        )
        return ControllableStep(
            next_soc=next_soc,
            next_indoor_temp=next_indoor_temp,
            next_gen_p=next_gen_p,
            buffers=buffers,
            battery_result=battery_result,
            heat_pump_result=heat_pump_result,
            generator_result=generator_result,
        )

    def _aggregate_raw_violations(
        self,
        bat_idx: chex.Array,
        bat_result: Any | None,
        hp_idx: chex.Array,
        hp_result: Any | None,
        gen_idx: chex.Array,
        gen_result: Any | None,
    ) -> RawViolationBuffers:
        # Columns: SoC step/end, temperature step/end, generator ramp.
        device_raw = jnp.zeros((self.num_devices, 5), dtype=jnp.float32)
        if bat_result is not None:
            soc_step = jnp.ravel(
                jnp.asarray(bat_result.raw_soc_vio, dtype=jnp.float32)
            )
            soc_end = jnp.ravel(
                jnp.asarray(bat_result.raw_end_soc_vio, dtype=jnp.float32)
            )
            zero = jnp.zeros_like(soc_step)
            battery_raw = jnp.stack(
                [soc_step, soc_end, zero, zero, zero],
                axis=1,
            )
            device_raw = device_raw.at[bat_idx].set(battery_raw)

        if hp_result is not None:
            temp_step = jnp.ravel(
                jnp.asarray(hp_result.raw_temp_vio, dtype=jnp.float32)
            )
            temp_end = jnp.ravel(
                jnp.asarray(hp_result.raw_end_temp_vio, dtype=jnp.float32)
            )
            zero = jnp.zeros_like(temp_step)
            heat_pump_raw = jnp.stack(
                [zero, zero, temp_step, temp_end, zero],
                axis=1,
            )
            device_raw = device_raw.at[hp_idx].set(heat_pump_raw)

        if gen_result is not None:
            ramp = jnp.ravel(
                jnp.asarray(gen_result.raw_ramp_vio, dtype=jnp.float32)
            )
            zero = jnp.zeros_like(ramp)
            generator_raw = jnp.stack(
                [zero, zero, zero, zero, ramp],
                axis=1,
            )
            device_raw = device_raw.at[gen_idx].set(generator_raw)

        agent_raw = self._sum_devices_to_agents(device_raw)
        return RawViolationBuffers(
            soc_step=agent_raw[:, 0],
            soc_end=agent_raw[:, 1],
            temp_step=agent_raw[:, 2],
            temp_end=agent_raw[:, 3],
            ramp=agent_raw[:, 4],
        )

    def _apply_block_result(
        self,
        device_idx: chex.Array,
        block_cls,
        result,
        next_state_array: jnp.ndarray,
        buffers: StepBuffers,
    ) -> tuple[jnp.ndarray, StepBuffers]:
        next_state_array = next_state_array.at[device_idx].set(result.next_phys_state)
        zero = jnp.zeros_like(
            jnp.ravel(jnp.asarray(result.raw_cost, dtype=jnp.float32))
        )
        if block_cls is BlockBattery:
            violation_rows = jnp.stack(
                [
                    jnp.ravel(
                        jnp.asarray(result.normalised_soc_vio, dtype=jnp.float32)
                    ),
                    jnp.ravel(
                        jnp.asarray(
                            result.normalised_end_soc_vio,
                            dtype=jnp.float32,
                        )
                    ),
                    zero,
                    zero,
                    zero,
                ],
                axis=1,
            )
        elif block_cls is BlockHeatPump:
            violation_rows = jnp.stack(
                [
                    zero,
                    zero,
                    jnp.ravel(
                        jnp.asarray(result.normalised_temp_vio, dtype=jnp.float32)
                    ),
                    jnp.ravel(
                        jnp.asarray(
                            result.normalised_end_temp_vio,
                            dtype=jnp.float32,
                        )
                    ),
                    zero,
                ],
                axis=1,
            )
        elif block_cls is BlockGen:
            violation_rows = jnp.stack(
                [
                    zero,
                    zero,
                    zero,
                    zero,
                    jnp.ravel(
                        jnp.asarray(result.normalised_ramp_vio, dtype=jnp.float32)
                    ),
                ],
                axis=1,
            )
        else:
            raise TypeError(f"Unsupported controllable block class: {block_cls}")

        updated_buffers = StepBuffers(
            net_load_contribs=buffers.net_load_contribs.at[device_idx].set(
                jnp.ravel(
                    jnp.asarray(result.net_load_contrib, dtype=jnp.float32)
                )
            ),
            local_raw_cost=buffers.local_raw_cost.at[device_idx].set(
                jnp.ravel(jnp.asarray(result.raw_cost, dtype=jnp.float32))
            ),
            normalised_violations=buffers.normalised_violations.at[
                device_idx
            ].set(violation_rows),
        )
        return next_state_array, updated_buffers

    def __init__(
        self,
        agent_configs: list[dict[str, Any]] | None = None,
        hours: int = 24,
        dt: float = 0.25,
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
        - ``mode`` to choose the provider's train or test split
        """
        # Input shapes:
        # agent_configs: list with length num_agents; each item is a per-agent config dict
        # hours, dt: scalar floats
        # network_seed, action_nbins: scalar ints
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
            agent_controllable_device_indices,
            agent_device_types,
            agent_device_names,
            device_to_agent,
        ) = self._process_agent_configs(agent_configs, action_type, action_nbins)
        num_devices = len(device_configs)
        num_controllable_devices = sum(
            len(indices) for indices in agent_controllable_device_indices
        )
        if episode_provider is None:
            raise ValueError(
                "DistNetEnv requires an episode_provider built from the same "
                "agent_configs."
            )
        self._validate_provider_structure(
            episode_provider,
            agent_configs_complete,
        )

        # --- 2) Resolve network scaling and preserve the public mapping -------
        env_params = self._resolve_capacity_scaler(
            env_params=env_params,
            network_name=network_name,
            num_devices=num_controllable_devices,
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
        self.agent_controllable_device_indices = tuple(
            agent_controllable_device_indices
        )
        self.agent_controllable_device_indices_jax = tuple(
            jnp.asarray(device_indices, dtype=jnp.int32)
            for device_indices in self.agent_controllable_device_indices
        )
        # Store the ordered device-type labels owned by each agent.
        self.agent_device_types = tuple(agent_device_types)
        # Store the ordered human-readable device names owned by each agent.
        self.agent_device_names = tuple(agent_device_names)
        # Store the reverse device -> agent map.
        self.device_to_agent = device_to_agent
        self.num_agents = num_control_agents
        self.agents = list(agent_names)
        # Cache the fixed number of action-bearing devices controlled by each agent.
        self.agent_action_dims = tuple(
            len(device_indices)
            for device_indices in self.agent_controllable_device_indices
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
        type_to_code = {
            "battery": 0,
            "heat_pump": 1,
            "gen": 2,
            "demand": 3,
            "solar": 4,
        }
        self.device_type_codes = jnp.asarray(
            [type_to_code[a_type] for a_type in self.device_types_list],
            dtype=jnp.int32,
        )

        # --- 5) Publish the grouped-agent interface seen by algorithms --------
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
            for device_indices in self.agent_controllable_device_indices_jax
        )
        # Policy signatures describe only devices that consume actions.
        self.agent_types_list = [
            "+".join(
                device_type
                for device_type in device_types
                if device_type in self.CONTROLLABLE_DEVICE_TYPES
            )
            for device_types in self.agent_device_types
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
        self.n_demand = int(self.demand_indices.shape[0])
        self.n_solar = int(self.solar_indices.shape[0])
        self.mean_power_scale = jnp.maximum(
            self.max_power_list[self.controllable_indices].mean(),
            jnp.asarray(1e-6, dtype=jnp.float32),
        )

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

    def _init_data_profiles(self):
        """Initialize normalization stats; compact episode steps are passed explicitly."""
        episode_split = "train" if self.mode == "train" else "test"
        self.split_episode_count = self.episode_provider.get_split_episode_count(
            episode_split
        )
        # Evaluation uses the transform fitted on training episodes. Computing
        # extrema from held-out episodes would leak test-distribution information.
        norm_stats = self.episode_provider.get_normalization_stats("train")

        self.import_price_min = self._require_agent_vector(
            norm_stats["import_price_min"], "import_price_min"
        )
        self.import_price_max = self._require_agent_vector(
            norm_stats["import_price_max"], "import_price_max"
        )
        self.export_price_min = self._require_agent_vector(
            norm_stats["export_price_min"], "export_price_min"
        )
        self.export_price_max = self._require_agent_vector(
            norm_stats["export_price_max"], "export_price_max"
        )
        self.net_demand_min = self._require_agent_vector(
            norm_stats["net_demand_min"], "net_demand_min"
        )
        self.net_demand_max = self._require_agent_vector(
            norm_stats["net_demand_max"], "net_demand_max"
        )
        self.outdoor_temp_min = self._require_device_vector(
            norm_stats["outdoor_temp_min"], "outdoor_temp_min"
        )
        self.outdoor_temp_max = self._require_device_vector(
            norm_stats["outdoor_temp_max"], "outdoor_temp_max"
        )

    def _require_device_vector(
        self, values: chex.Array, value_name: str
    ) -> chex.Array:
        """Validate one float32 normalization vector with shape ``(D,)``."""
        vector = jnp.asarray(values, dtype=jnp.float32)
        expected_shape = (self.num_devices,)
        if vector.shape != expected_shape:
            raise ValueError(
                f"Normalization value {value_name!r} has shape {vector.shape}, "
                f"expected {expected_shape}."
            )
        return vector

    def _require_agent_vector(
        self, values: chex.Array, value_name: str
    ) -> chex.Array:
        """Validate one float32 normalization vector with shape ``(A,)``."""
        vector = jnp.asarray(values, dtype=jnp.float32)
        expected_shape = (self.num_agents,)
        if vector.shape != expected_shape:
            raise ValueError(
                f"Normalization value {value_name!r} has shape {vector.shape}, "
                f"expected {expected_shape}."
            )
        return vector

    def _device_signal_from_episode_step(
        self,
        episode_step: EpisodeStep,
        device_type: str,
        signal_name: str,
    ) -> jnp.ndarray:
        """Expand one compact profile group to a sparse float32 ``(D,)`` vector."""
        layout = self.episode_provider.device_layouts.get(device_type)
        if layout is None:
            return jnp.zeros((self.num_devices,), dtype=jnp.float32)

        device_indices = jnp.asarray(layout["device_indices"], dtype=jnp.int32)
        source_indices = jnp.asarray(layout["source_indices"], dtype=jnp.int32)
        num_sources = len(layout["source_ids"])
        source_values = jnp.asarray(
            episode_step[device_type][signal_name],
            dtype=jnp.float32,
        )
        if source_values.shape != (num_sources,):
            raise ValueError(
                f"{device_type}.{signal_name} has shape {source_values.shape}, "
                f"expected {(num_sources,)}."
            )
        device_values = source_values[source_indices]
        if device_type in PROFILE_NON_CONTROLLABLE_DEVICE_TYPES:
            profile_scales = jnp.asarray(
                layout["profile_scales"],
                dtype=jnp.float32,
            )
            device_values = device_values * profile_scales
        return jnp.zeros((self.num_devices,), dtype=jnp.float32).at[
            device_indices
        ].set(device_values)

    def _global_exogenous_from_episode_step(
        self,
        episode_step: EpisodeStep,
    ) -> ExogenousStep:
        """Expand compact device signals to ``(D,)`` and tariffs to ``(A,)``."""
        agent_layout = self.episode_provider.agent_layout
        source_indices = jnp.asarray(
            agent_layout["source_indices"],
            dtype=jnp.int32,
        )
        num_agent_sources = len(agent_layout["source_ids"])
        agent_step = episode_step[AGENT_DATA_GROUP]

        import_price_sources = jnp.asarray(
            agent_step["import_price"],
            dtype=jnp.float32,
        )
        export_price_sources = jnp.asarray(
            agent_step["export_price"],
            dtype=jnp.float32,
        )
        expected_agent_shape = (num_agent_sources,)
        if (
            import_price_sources.shape != expected_agent_shape
            or export_price_sources.shape != expected_agent_shape
        ):
            raise ValueError(
                "agent tariff source arrays must both have shape "
                f"{expected_agent_shape}; received {import_price_sources.shape} "
                f"and {export_price_sources.shape}."
            )

        return ExogenousStep(
            demand=self._device_signal_from_episode_step(
                episode_step,
                "demand",
                "demand",
            ),
            solar=self._device_signal_from_episode_step(
                episode_step,
                "solar",
                "solar",
            ),
            p_imp=import_price_sources[source_indices],
            p_exp=export_price_sources[source_indices],
            outdoor_temp=self._device_signal_from_episode_step(
                episode_step,
                "heat_pump",
                "outdoor_temp",
            ),
        )

    def _build_state(
        self,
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
    ) -> State:
        # Input shapes:
        # t, step_count: scalar ints
        # soc, indoor_temp, gen_p, outdoor_temp, demand, solar: float32 (D,)
        # p_imp, p_exp: float32 (A,)
        # sub_power, voltage summaries, line_load: scalar float32
        dtype = jnp.float32
        return State(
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
        episode_step: EpisodeStep,
        init_state_arrays: tuple[chex.Array, chex.Array, chex.Array] | None = None,
    ) -> tuple[dict[str, chex.Array], State]:
        # Input shapes:
        # key: PRNGKey with shape (2,)
        # episode_step[device_type][signal]: float32 (P,)
        # init_state_arrays: None or three float32 arrays, each (D,)
        _, init_state_key = jax.random.split(key)
        if init_state_arrays is None:
            init_state_arrays = self._default_init_state_arrays(key=init_state_key)

        exogenous = self._global_exogenous_from_episode_step(episode_step)

        # Build the full concrete-device state used internally by the environment.
        state = self._build_state(
            t=0,
            step_count=0,
            soc=init_state_arrays[0],
            indoor_temp=init_state_arrays[1],
            gen_p=init_state_arrays[2],
            outdoor_temp=exogenous.outdoor_temp,
            sub_power=0.0,
            v_min_A=1.0,
            v_max_A=1.0,
            v_min_B=1.0,
            v_max_B=1.0,
            v_min_C=1.0,
            v_max_C=1.0,
            line_load=0.0,
            demand=exogenous.demand,
            solar=exogenous.solar,
            p_imp=exogenous.p_imp,
            p_exp=exogenous.p_exp,
        )

        # Voltage observations are computed per concrete device and then mapped back
        # to the grouped agent interface in get_obs(...).
        obs = self.get_obs(
            state, voltage_obs=jnp.ones(self.num_devices, dtype=jnp.float32)
        )
        return obs, state

    @partial(jax.jit, static_argnums=(0,))
    def step(
        self,
        key: chex.PRNGKey,
        state: State,
        actions: dict[str, chex.Array],
        next_episode_step: EpisodeStep,
    ) -> tuple[dict[str, chex.Array], State, dict, dict[str, bool], dict[str, Any]]:
        """Execute one fixed-episode transition without automatic reset."""
        return self.step_env(key, state, actions, next_episode_step)

    @partial(jax.jit, static_argnums=(0,))
    def step_env(
        self,
        key: chex.PRNGKey,
        state: State,
        actions: dict[str, chex.Array],
        next_episode_step: EpisodeStep,
    ) -> tuple[dict[str, chex.Array], State, dict, dict[str, bool], dict[str, Any]]:
        """
        Execute one grouped-agent environment step.

        Protocol order is fixed on purpose:
        non-controllable blocks -> battery batch -> heat-pump batch ->
        generator batch -> network block.
        Users who want different device physics usually customize the blocks;
        users who want a different observation or reward view usually customize
        ``get_obs`` or the final ``infos`` assembly below.
        """
        # Input shapes:
        # key: PRNGKey with shape (2,)
        # state.soc, state.indoor_temp, state.gen_p_prev, state.outdoor_temp,
        # state.demand, state.solar: float32 (D,)
        # state.p_imp, state.p_exp: float32 (A,)
        # actions[agent_name]: float32 (C_agent,)
        # next_episode_step[device_type][signal]: float32 (P,)
        del key
        # ==== this block corresponds to the "Protocol Scheduler user-defined execution order" step in software_structure.md
        # The current prototype keeps a fixed protocol:
        # non-controllable block batch -> controllable batches:
        # battery block batch -> heat-pump block batch -> generator block batch
        # -> network block.
        buffers = self._run_non_controllable_blocks(state)

        # Convert grouped agent actions into one flat action per concrete device.
        raw_action_batch = self._agent_actions_to_device_actions(actions)
        device_step = self._run_controllable_blocks(
            state,
            raw_action_batch,
            buffers,
        )
        buffers = device_step.buffers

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

        agent_metrics = self._aggregate_agent_step(state, buffers)
        agent_raw_cost = agent_metrics.raw_cost
        agent_normalised_soc_vio = agent_metrics.normalised_soc_vio
        agent_normalised_end_soc_vio = agent_metrics.normalised_end_soc_vio
        agent_normalised_temp_vio = agent_metrics.normalised_temp_vio
        agent_normalised_end_temp_vio = agent_metrics.normalised_end_temp_vio
        agent_normalised_ramp_vio = agent_metrics.normalised_ramp_vio

        raw_vios = self._aggregate_raw_violations(
            bat_idx=self.bat_indices,
            bat_result=device_step.battery_result,
            hp_idx=self.hp_indices,
            hp_result=device_step.heat_pump_result,
            gen_idx=self.gen_indices,
            gen_result=device_step.generator_result,
        )
        agent_raw_soc_vio = raw_vios.soc_step
        agent_raw_end_soc_vio = raw_vios.soc_end
        agent_raw_temp_vio = raw_vios.temp_step
        agent_raw_end_temp_vio = raw_vios.temp_end
        agent_raw_ramp_vio = raw_vios.ramp

        # Restrict the voltage summary to valid non-zero network phases.
        v_valid = v_mag[self.network.non_zero_idx]
        # Slice phase-A voltages while masking the other phases with NaN.
        v_A = jnp.where(self.network.non_zero_idx % 3 == 0, v_valid, jnp.nan)
        # Slice phase-B voltages while masking the other phases with NaN.
        v_B = jnp.where(self.network.non_zero_idx % 3 == 1, v_valid, jnp.nan)
        # Slice phase-C voltages while masking the other phases with NaN.
        v_C = jnp.where(self.network.non_zero_idx % 3 == 2, v_valid, jnp.nan)

        # Expand only the next compact step; episode time series stay outside State.
        next_exogenous = self._global_exogenous_from_episode_step(next_episode_step)

        # Build the next full environment state after all blocks have executed.
        next_state = self._build_state(
            t=state.t + 1,
            step_count=state.step_count + 1,
            soc=device_step.next_soc,
            indoor_temp=device_step.next_indoor_temp,
            gen_p=device_step.next_gen_p,
            outdoor_temp=next_exogenous.outdoor_temp,
            sub_power=substation_power,
            v_min_A=jnp.nanmin(v_A),
            v_max_A=jnp.nanmax(v_A),
            v_min_B=jnp.nanmin(v_B),
            v_max_B=jnp.nanmax(v_B),
            v_min_C=jnp.nanmin(v_C),
            v_max_C=jnp.nanmax(v_C),
            line_load=line_load,
            demand=next_exogenous.demand,
            solar=next_exogenous.solar,
            p_imp=next_exogenous.p_imp,
            p_exp=next_exogenous.p_exp,
        )

        # Terminate the episode once the time index reaches the configured horizon.
        done = next_state.t >= self.episode_length
        # Broadcast the same done flag to all agents for the MARL API.
        dones = {a: done for a in self.agents}
        dones["__all__"] = done

        # Protect normalization scalars against empty typed fleets and zero mean power.
        # ==== this block corresponds to the "Map results back to agents" step in software_structure.md
        infos = {
            "normalised": {
                "agent_costs": (agent_raw_cost / self.mean_power_scale * 200).astype(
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
             state.demand, state.solar: float32 (D,)
           - state.p_imp, state.p_exp: float32 (A,)
           - voltage_obs: float32 (D,)
        Normalizes:
           - Bat SoC -> SoC / Capacity
           - HP Temp -> (T_in - setpoint) / deadband
           - Gen P   -> P_prev / P_max
        Features per controllable device:
           [t_norm, resource_norm, net_demand_norm, p_imp, p_exp,
            outdoor_temp, urgency, v_local_norm]
        """
        t_safe = jnp.minimum(state.t, self.episode_length - 1)
        remaining_steps = (
            jnp.maximum(
                jnp.asarray(1.0, dtype=jnp.float32),
                jnp.asarray(self.episode_length - t_safe, dtype=jnp.float32),
            )
            / self.episode_length
        )

        # Policy features are built directly on the controllable axis ``(C,)``.
        norm_resource = jnp.zeros(
            self.num_controllable_devices,
            dtype=jnp.float32,
        )
        urgency = jnp.zeros(
            self.num_controllable_devices,
            dtype=jnp.float32,
        )
        caps = self.capacity_list + 1e-5
        pmaxs = self.max_power_list + 1e-5
        agent_net_demand = self._sum_devices_to_agents(
            state.demand - state.solar
        )

        if self.batched_batteries is not None:
            b_idx = self.bat_indices
            bat_targets = jnp.asarray(
                self.batched_batteries.end_soc_target, dtype=jnp.float32
            )
            norm_resource = norm_resource.at[self.bat_control_positions].set(
                state.soc[b_idx] / caps[b_idx]
            )
            urgency = urgency.at[self.bat_control_positions].set(
                (bat_targets - state.soc[b_idx])
                / remaining_steps
                / (caps[b_idx] / 2)
            )

        if self.batched_heat_pumps is not None:
            h_idx = self.hp_indices
            hp_targets = jnp.asarray(
                self.batched_heat_pumps.end_temp_target, dtype=jnp.float32
            )
            temp_dev = (state.indoor_temp[h_idx] - self.hp_setpoint_list[h_idx]) / (
                self.hp_deadband_list[h_idx] + 1e-5
            )
            norm_resource = norm_resource.at[self.hp_control_positions].set(
                temp_dev
            )
            urgency = urgency.at[self.hp_control_positions].set(
                (hp_targets - state.indoor_temp[h_idx])
                / remaining_steps
                / (self.hp_deadband_list[h_idx] + 1e-5)
            )

        if self.batched_gens is not None:
            g_idx = self.gen_indices
            norm_resource = norm_resource.at[self.gen_control_positions].set(
                state.gen_p_prev[g_idx] / pmaxs[g_idx]
            )

        agent_net_demand_norm = (agent_net_demand - self.net_demand_min) / (
            self.net_demand_max - self.net_demand_min + 1e-5
        )
        agent_p_imp_norm = (state.p_imp - self.import_price_min) / (
            self.import_price_max - self.import_price_min + 1e-5
        )
        agent_p_exp_norm = (state.p_exp - self.export_price_min) / (
            self.export_price_max - self.export_price_min + 1e-5
        )
        control_indices = self.controllable_indices
        control_owners = self.device_to_agent[control_indices]
        net_demand_norm = agent_net_demand_norm[control_owners]
        curr_p_imp_norm = agent_p_imp_norm[control_owners]
        curr_p_exp_norm = agent_p_exp_norm[control_owners]
        curr_outdoor_temp_norm = (
            state.outdoor_temp[control_indices]
            - self.outdoor_temp_min[control_indices]
        ) / (
            self.outdoor_temp_max[control_indices]
            - self.outdoor_temp_min[control_indices]
            + 1e-5
        )

        t_norm = jnp.full(
            (self.num_controllable_devices,),
            jnp.asarray(t_safe, dtype=jnp.float32)
            / jnp.asarray(self.episode_length, dtype=jnp.float32),
            dtype=jnp.float32,
        )

        voltage_half_band = jnp.maximum(
            jnp.asarray(
                (self.env_params.v_max - self.env_params.v_min) / 2.0,
                dtype=jnp.float32,
            ),
            jnp.asarray(1e-6, dtype=jnp.float32),
        )
        v_local_norm = (
            jnp.asarray(voltage_obs, dtype=jnp.float32)[control_indices] - 1.0
        ) / voltage_half_band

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
        agent_obs = self._build_agent_obs(obs_vecs)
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
                {
                    "type": "demand",
                    "device_name": "demand_main",
                    "peak_power_kW": 4.0,
                },
                {
                    "type": "solar",
                    "device_name": "solar_main",
                    "peak_power_kW": 3.0,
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
                {
                    "type": "demand",
                    "device_name": "demand_main",
                    "peak_power_kW": 4.0,
                },
                {
                    "type": "solar",
                    "device_name": "solar_main",
                    "peak_power_kW": 3.0,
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
                },
                {
                    "type": "gen",
                    "device_name": "gen_roof",
                    "p_max": 4.8,
                    "p_min": 0.96,
                    "ramp_up": 0.5,
                    "ramp_down": 0.5,
                },
                {
                    "type": "demand",
                    "device_name": "demand_main",
                    "peak_power_kW": 4.0,
                },
                {
                    "type": "solar",
                    "device_name": "solar_main",
                    "peak_power_kW": 3.0,
                },
            ],
        },
    ]
