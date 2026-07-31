"""Shared grouped-agent and typed-device execution for SAGEflex environments."""

from __future__ import annotations

from functools import partial
import math
from typing import Any, NamedTuple, TypeAlias

import chex
from flax import struct
import jax
import jax.numpy as jnp

from ..data.profile_data import AGENT_DATA_GROUP, flatten_config_devices
from ..data.providers import BaseEpisodeProvider
from ..jaxmarl_util.multi_agent_env import MultiAgentEnv
from ..jaxmarl_util.spaces import Box
from .device_catalog import ConstraintSpec, DeviceSpec
from .environment_definition import (
    AccountingOutput,
    CoreTransition,
    DEFAULT_ENVIRONMENT_DEFINITION,
    EnvironmentDefinition,
    NetworkStateUpdate,
    NetworkStep,
    TelemetryField,
    TransitionContext,
)
from .layout import AgentDeviceLayout, AgentDeviceMapping, DeviceBatchPlan


EpisodeStep: TypeAlias = dict[str, dict[str, chex.Array]]
BlockLeafSignature: TypeAlias = tuple[tuple[int, ...], str]
BlockBatchSignature: TypeAlias = tuple[Any, tuple[BlockLeafSignature, ...]]
STANDARD_PHYSICAL_STATE_FIELDS = ("soc", "indoor_temp", "gen_p_prev")


@struct.dataclass
class EnvParams:
    """Base environment parameters."""


@struct.dataclass
class State:
    """Minimum state interface used by typed device blocks."""

    t: int
    step_count: int
    soc: chex.Array  # float32 (D,)
    indoor_temp: chex.Array  # float32 (D,)
    gen_p_prev: chex.Array  # float32 (D,)
    outdoor_temp: chex.Array  # float32 (D,)
    demand: chex.Array  # float32 (D,)
    solar: chex.Array  # float32 (D,)
    p_imp: chex.Array  # float32 (A,)
    p_exp: chex.Array  # float32 (A,)
    episode_length: int
    user_state: Any


class ExogenousStep(NamedTuple):
    """Current exogenous values in device order ``(D,)`` and agent order ``(A,)``."""

    demand: jnp.ndarray
    solar: jnp.ndarray
    p_imp: jnp.ndarray
    p_exp: jnp.ndarray
    outdoor_temp: jnp.ndarray


class StepBuffers(NamedTuple):
    """Per-device float32 workspace accumulated before agent aggregation."""

    net_load_contribs: jnp.ndarray  # float32 (D,)
    actual_power: jnp.ndarray  # float32 (D,), zero for passive devices
    local_raw_cost: jnp.ndarray  # float32 (D,)
    raw_constraints: jnp.ndarray  # float32 (D, K)
    normalised_constraints: jnp.ndarray  # float32 (D, K)
    # Missing device/constraint pairs use -inf until owner-wise max reduction.
    raw_constraint_margins: jnp.ndarray  # float32 (D, K)
    normalised_constraint_margins: jnp.ndarray  # float32 (D, K)


class AgentStepMetrics(NamedTuple):
    """Agent-level float32 step metrics."""

    net_load: jnp.ndarray  # float32 (A,)
    raw_cost: jnp.ndarray  # float32 (A,)
    raw_constraints: jnp.ndarray  # float32 (A, K)
    normalised_constraints: jnp.ndarray  # float32 (A, K)
    raw_constraint_margins: jnp.ndarray  # float32 (A, K), absent entries are zero
    normalised_constraint_margins: jnp.ndarray  # float32 (A, K), absent entries are zero
    constraint_applicability: jnp.ndarray  # bool (A, K)


class DeviceStep(NamedTuple):
    """Updated typed physical-state arrays plus per-device accounting buffers."""

    state_updates: dict[str, jnp.ndarray]  # each float32 (D,)
    buffers: StepBuffers


class SAGEflexBase(MultiAgentEnv):
    """Common static layout, typed batching, profiles, reset, and observations."""

    def __init__(
        self,
        *,
        agent_configs: list[dict[str, Any]],
        hours: int = 24,
        dt: float = 0.25,
        mode: str = "train",
        network_seed: int = 42,
        network_name: str = "ieee13",
        env_params: EnvParams = EnvParams(),
        action_type: str = "continuous",
        episode_provider: BaseEpisodeProvider,
        environment_definition: EnvironmentDefinition = (
            DEFAULT_ENVIRONMENT_DEFINITION
        ),
    ):
        self.environment_definition = environment_definition
        self.env_params = env_params
        self.dt = float(dt)
        self.mode = str(mode)
        self.hours = float(hours)
        self.episode_length = int(round(hours / dt))
        self.network_seed = int(network_seed)
        self.network_name = str(network_name)
        self.action_type = str(action_type)
        self.episode_provider = episode_provider

        if self.episode_length <= 0:
            raise ValueError("hours / dt must define a positive episode length.")
        self._configure_device_catalog()

        self.num_devices = len(agent_configs)
        if int(episode_provider.num_devices) != self.num_devices:
            raise ValueError(
                f"EpisodeProvider has {episode_provider.num_devices} devices, "
                f"but the environment config has {self.num_devices}."
            )
        if int(episode_provider.episode_length) != self.episode_length:
            raise ValueError(
                f"EpisodeProvider episode_length={episode_provider.episode_length} "
                f"does not match the environment horizon {self.episode_length}."
            )

        self.init_devices(agent_configs, self.action_type)
        self._init_data_profiles()
        self.init_network()

    # ------------------------------------------------------------------
    # Explicit catalog and grouped-agent layout
    # ------------------------------------------------------------------

    def _configure_device_catalog(self) -> None:
        """Validate the explicit protocol and derive immutable lookup metadata."""
        device_specs = self.environment_definition.device_specs
        if not isinstance(device_specs, tuple):
            raise TypeError(
                "EnvironmentDefinition.device_specs must be an explicit tuple."
            )
        if not device_specs:
            raise ValueError(
                "EnvironmentDefinition.device_specs must contain at least one type."
            )

        type_names = tuple(spec.type_name for spec in device_specs)
        if len(set(type_names)) != len(type_names):
            raise ValueError(
                "EnvironmentDefinition.device_specs contains duplicate types: "
                f"{type_names}."
            )
        type_codes = tuple(spec.type_code for spec in device_specs)
        if len(set(type_codes)) != len(type_codes):
            raise ValueError(
                "EnvironmentDefinition.device_specs contains duplicate type codes: "
                f"{type_codes}."
            )
        for spec in device_specs:
            if not math.isfinite(spec.q_over_p):
                raise ValueError(
                    f"Device {spec.type_name!r} q_over_p must be finite."
                )

        constraint_by_name: dict[str, ConstraintSpec] = {}
        constraint_name_by_raw_name: dict[str, str] = {}
        for spec in device_specs:
            if spec.controllable and spec.state_field is None:
                raise ValueError(
                    f"Controllable device {spec.type_name!r} must define state_field."
                )
            if (
                spec.controllable
                and spec.state_field not in STANDARD_PHYSICAL_STATE_FIELDS
            ):
                raise ValueError(
                    f"Controllable device {spec.type_name!r} uses unsupported "
                    f"state_field {spec.state_field!r}; standard transitions "
                    f"support {STANDARD_PHYSICAL_STATE_FIELDS}. Put additional "
                    "experiment state in user_state; a new first-class physical "
                    "field requires a new State/environment shell and transition."
                )
            for constraint in spec.constraints:
                previous = constraint_by_name.get(constraint.name)
                if previous is not None and (
                    previous.raw_name != constraint.raw_name
                    or previous.terminal != constraint.terminal
                ):
                    raise ValueError(
                        f"Constraint {constraint.name!r} has inconsistent metadata."
                    )
                previous_name = constraint_name_by_raw_name.get(
                    constraint.raw_name
                )
                if previous_name is not None and previous_name != constraint.name:
                    raise ValueError(
                        f"Constraints {previous_name!r} and {constraint.name!r} "
                        f"share raw_name {constraint.raw_name!r}."
                    )
                constraint_by_name[constraint.name] = constraint
                constraint_name_by_raw_name[constraint.raw_name] = constraint.name

        self.device_specs = device_specs
        self.device_specs_by_type = {
            spec.type_name: spec for spec in self.device_specs
        }
        self.supported_device_types = tuple(self.device_specs_by_type)
        self.controllable_device_types = tuple(
            spec.type_name for spec in self.device_specs if spec.controllable
        )
        self.non_controllable_device_types = tuple(
            spec.type_name for spec in self.device_specs if not spec.controllable
        )
        self.physical_state_fields = STANDARD_PHYSICAL_STATE_FIELDS
        self.agent_constraint_specs = tuple(constraint_by_name.values())
        self.constraint_index = {
            constraint.name: idx
            for idx, constraint in enumerate(self.agent_constraint_specs)
        }
        self.num_agent_constraints = len(self.agent_constraint_specs)

    def _validate_constraint_interface(self) -> None:
        """Require unambiguous agent/global constraint names and raw units."""
        global_names = tuple(self.global_constraint_names)
        if any(not isinstance(name, str) or not name for name in global_names):
            raise ValueError(
                "global_constraint_names must contain non-empty strings."
            )
        if len(set(global_names)) != len(global_names):
            raise ValueError("global_constraint_names must be unique.")

        original_names = self.global_constraint_original_names
        if not isinstance(original_names, dict):
            raise TypeError("global_constraint_original_names must be a dict.")
        if set(original_names) != set(global_names):
            raise ValueError(
                "global_constraint_original_names keys must match "
                "global_constraint_names exactly."
            )
        global_raw_names = tuple(original_names[name] for name in global_names)
        if any(
            not isinstance(name, str) or not name for name in global_raw_names
        ):
            raise ValueError(
                "global_constraint_original_names values must be non-empty strings."
            )
        if len(set(global_raw_names)) != len(global_raw_names):
            raise ValueError("Global raw constraint names must be unique.")

        agent_names = set(self.agent_constraint_names)
        overlapping_names = agent_names & set(global_names)
        if overlapping_names:
            raise ValueError(
                "Agent and global constraint names must be disjoint; overlap: "
                f"{tuple(sorted(overlapping_names))}."
            )
        agent_raw_names = {
            constraint.raw_name for constraint in self.agent_constraint_specs
        }
        overlapping_raw_names = agent_raw_names & set(global_raw_names)
        if overlapping_raw_names:
            raise ValueError(
                "Agent and global raw constraint names must be disjoint; "
                f"overlap: {tuple(sorted(overlapping_raw_names))}."
            )

    @staticmethod
    def _process_agent_configs(
        agent_configs: list[dict[str, Any]],
        action_type: str,
        action_nbins: int,
        device_specs: tuple[DeviceSpec, ...],
    ) -> AgentDeviceLayout:
        """Validate grouped config and produce one explicit static layout."""
        specs_by_type = {spec.type_name: spec for spec in device_specs}
        if len(specs_by_type) != len(device_specs):
            raise ValueError(
                "EnvironmentDefinition.device_specs type names must be unique."
            )

        complete_agent_configs: list[dict[str, Any]] = []
        device_configs: list[dict[str, Any]] = []
        agent_names: list[str] = []
        requested_net_indices: list[int | None] = []
        agent_device_types: list[tuple[str, ...]] = []
        agent_device_names: list[tuple[str, ...]] = []
        device_to_agent: list[int] = []
        controllable_device_indices: list[int] = []
        used_agent_names: set[str] = set()

        for agent_idx, agent_config in enumerate(agent_configs):
            if not isinstance(agent_config, dict):
                raise TypeError(f"agent_configs[{agent_idx}] must be a dict.")
            agent_name = str(agent_config.get("agent_name", "")).strip()
            if not agent_name:
                raise ValueError(
                    f"agent_configs[{agent_idx}] must define a non-empty agent_name."
                )
            if agent_name in used_agent_names:
                raise ValueError(f"Duplicate agent_name detected: {agent_name!r}.")
            used_agent_names.add(agent_name)
            agent_names.append(agent_name)

            raw_devices = agent_config.get("devices")
            if not isinstance(raw_devices, list) or not raw_devices:
                raise ValueError(
                    f"agent_configs[{agent_idx}].devices must be a non-empty list."
                )

            complete_devices: list[dict[str, Any]] = []
            has_controllable_device = False
            owned_types: list[str] = []
            owned_names: list[str] = []
            for local_idx, raw_device_config in enumerate(raw_devices):
                if not isinstance(raw_device_config, dict):
                    raise TypeError(
                        f"agent_configs[{agent_idx}].devices[{local_idx}] must be a dict."
                    )
                device_config = dict(raw_device_config)
                device_type = str(device_config.get("type", "")).strip()
                spec = specs_by_type.get(device_type)
                if spec is None:
                    raise ValueError(
                        f"agent_configs[{agent_idx}].devices[{local_idx}] has "
                        f"unsupported type {device_type!r}; expected one of "
                        f"{tuple(specs_by_type)}."
                    )

                device_name = str(device_config.get("device_name", "")).strip()
                if not device_name:
                    raise ValueError(
                        f"agent_configs[{agent_idx}].devices[{local_idx}] must "
                        "define a non-empty device_name."
                    )
                if device_name in owned_names:
                    raise ValueError(
                        f"agent_configs[{agent_idx}] has duplicate device_name "
                        f"{device_name!r}."
                    )

                device_config["type"] = device_type
                device_config["device_name"] = device_name
                device_idx = len(device_configs)
                if spec.controllable:
                    device_config["action_type"] = device_config.get(
                        "action_type", action_type
                    )
                    device_config["action_nbins"] = device_config.get(
                        "action_nbins", action_nbins
                    )
                    action_dim = int(device_config.get("action_dim", 1))
                    if action_dim != 1:
                        raise ValueError(
                            f"agent_configs[{agent_idx}].devices[{local_idx}] "
                            f"requested action_dim={action_dim}; SAGEflex currently "
                            "requires one scalar action per controllable device."
                    )
                    device_config["action_dim"] = 1
                    controllable_device_indices.append(device_idx)
                    has_controllable_device = True
                else:
                    action_fields = {
                        "action_type",
                        "action_nbins",
                        "action_dim",
                    } & set(device_config)
                    if action_fields:
                        raise ValueError(
                            f"agent_configs[{agent_idx}] passive {device_type!r} "
                            f"device must not define action fields: "
                            f"{sorted(action_fields)}."
                        )

                complete_devices.append(dict(device_config))
                device_configs.append(device_config)
                owned_types.append(device_type)
                owned_names.append(device_name)
                device_to_agent.append(agent_idx)
                requested = device_config.get("net_index")
                requested_net_indices.append(
                    None if requested is None else int(requested)
                )

            if not has_controllable_device:
                raise ValueError(
                    f"agent_configs[{agent_idx}] must contain at least one "
                    "controllable device."
                )
            complete_agent_configs.append(
                {"agent_name": agent_name, "devices": complete_devices}
            )
            agent_device_types.append(tuple(owned_types))
            agent_device_names.append(tuple(owned_names))

        mapping = AgentDeviceMapping(
            agent_names=tuple(agent_names),
            device_to_agent=tuple(device_to_agent),
            controllable_device_indices=tuple(controllable_device_indices),
        )
        return AgentDeviceLayout(
            agent_configs=complete_agent_configs,
            device_configs=device_configs,
            mapping=mapping,
            requested_device_net_indices=tuple(requested_net_indices),
            agent_device_types=tuple(agent_device_types),
            agent_device_names=tuple(agent_device_names),
        )

    @staticmethod
    def _validate_provider_structure(
        episode_provider: BaseEpisodeProvider,
        agent_configs: list[dict[str, Any]],
    ) -> None:
        """Require provider targets and passive scales to match the config."""
        agent_signature = tuple(
            str(agent_config["agent_name"]) for agent_config in agent_configs
        )
        device_signature = tuple(
            (
                str(device["agent_name"]),
                str(device["device_name"]),
                str(device["device_type"]),
                float(device["profile_scale"]),
            )
            for device in flatten_config_devices(agent_configs)
        )
        if episode_provider.agent_signature != agent_signature:
            raise ValueError(
                "EpisodeProvider agent structure does not match agent_configs: "
                f"provider={episode_provider.agent_signature}, "
                f"config={agent_signature}."
            )
        if episode_provider.device_signature != device_signature:
            raise ValueError(
                "EpisodeProvider device structure does not match agent_configs: "
                f"provider={episode_provider.device_signature}, "
                f"config={device_signature}."
            )

    def _install_agent_device_layout(self, layout: AgentDeviceLayout) -> None:
        """Publish the static layout needed before device and network creation."""
        self.agent_configs_complete = layout.agent_configs
        self.agent_configs = self.agent_configs_complete
        self.device_configs = layout.device_configs
        self.requested_device_net_indices = layout.requested_device_net_indices
        self.agent_device_types = layout.agent_device_types
        self.agent_device_names = layout.agent_device_names
        self.mapping = layout.mapping
        self.num_agents = self.mapping.num_agents
        self.agents = list(self.mapping.agent_names)
        self.device_to_agent = self.mapping.device_to_agent
        self.controllable_indices = self.mapping.controllable_device_indices
        self.controllable_indices_list = tuple(
            int(index)
            for index in self.mapping.controllable_device_indices.tolist()
        )
        self.agent_device_indices_jax = self.mapping.agent_device_indices
        self.agent_controllable_device_indices_jax = (
            self.mapping.agent_controllable_device_indices
        )
        self.agent_device_indices = tuple(
            tuple(int(index) for index in indices.tolist())
            for indices in self.mapping.agent_device_indices
        )
        self.agent_controllable_device_indices = tuple(
            tuple(int(index) for index in indices.tolist())
            for indices in self.mapping.agent_controllable_device_indices
        )
        self.agent_action_dims = tuple(
            int(positions.shape[0])
            for positions in self.mapping.agent_controllable_positions
        )

    def _publish_grouped_interface(
        self,
        device_net_indices: chex.Array,
    ) -> None:
        """Publish common algorithm, plotting, and constraint metadata."""
        self.device_net_indices = jnp.asarray(device_net_indices, dtype=jnp.int32)
        if self.device_net_indices.shape != (self.num_devices,):
            raise ValueError(
                "device_net_indices must have shape "
                f"{(self.num_devices,)}, got {self.device_net_indices.shape}."
            )

        self.device_type_codes = jnp.asarray(
            [
                self.device_specs_by_type[device_type].type_code
                for device_type in self.device_types_list
            ],
            dtype=jnp.int32,
        )
        self.device_q_over_p = jnp.asarray(
            [
                self.device_specs_by_type[device_type].q_over_p
                for device_type in self.device_types_list
            ],
            dtype=jnp.float32,
        )
        self.action_spaces = self.environment_definition.action_spaces(self)
        if set(self.action_spaces) != set(self.agents):
            raise ValueError(
                "Action spaces must have exactly the configured agent keys; "
                f"received {tuple(self.action_spaces)}."
            )
        for agent, space in self.action_spaces.items():
            if not hasattr(space, "shape"):
                raise TypeError(
                    f"Action space for {agent!r} must expose a static shape."
                )
        self.agent_net_indices = tuple(
            self.device_net_indices[indices]
            for indices in self.agent_device_indices_jax
        )
        self.agent_type_codes = tuple(
            self.device_type_codes[indices]
            for indices in self.agent_controllable_device_indices_jax
        )
        self.agent_types_list = [
            "+".join(
                device_type
                for device_type in device_types
                if self.device_specs_by_type[device_type].controllable
            )
            for device_types in self.agent_device_types
        ]
        self.device_owner_names = [
            self.agents[int(self.device_to_agent[device_idx])]
            for device_idx in range(self.num_devices)
        ]
        self.device_local_names = [
            str(config["device_name"]) for config in self.device_configs
        ]
        self.device_display_names = [
            f"{self.device_owner_names[device_idx]} | "
            f"{self.device_local_names[device_idx]}"
            for device_idx in range(self.num_devices)
        ]
        self.mean_power_scale = jnp.maximum(
            self.max_power_list[self.controllable_indices].mean(),
            jnp.asarray(1e-6, dtype=jnp.float32),
        )

        self.agent_constraint_names = [
            constraint.name for constraint in self.agent_constraint_specs
        ]
        # Static bool (A, K): ownership/type layout fixes applicability for the
        # lifetime of a compiled environment.
        agent_constraint_applicability = jnp.zeros(
            (self.num_agents, self.num_agent_constraints),
            dtype=jnp.bool_,
        )
        for device_idx, device_type in enumerate(self.device_types_list):
            owner = int(self.device_to_agent[device_idx])
            for constraint in self.device_specs_by_type[device_type].constraints:
                agent_constraint_applicability = (
                    agent_constraint_applicability.at[
                        owner,
                        self.constraint_index[constraint.name],
                    ].set(True)
                )
        self.agent_constraint_applicability = agent_constraint_applicability
        self.agent_constraint_denoms = {
            constraint.name: max(
                1,
                sum(
                    self.device_type_counts[spec.type_name]
                    for spec in self.device_specs
                    if any(
                        binding.name == constraint.name
                        for binding in spec.constraints
                    )
                ),
            )
            for constraint in self.agent_constraint_specs
        }
        for agent_idx, device_indices in enumerate(self.agent_device_indices):
            for local_idx, device_idx in enumerate(device_indices):
                self.agent_configs[agent_idx]["devices"][local_idx][
                    "net_index"
                ] = int(self.device_net_indices[device_idx])

    # ------------------------------------------------------------------
    # Catalog-driven block construction and exact-size batch plans
    # ------------------------------------------------------------------

    def init_devices(
        self,
        device_configs: list[dict[str, Any]],
        action_type: str,
    ) -> None:
        """Build devices and freeze exact-size typed execution plans."""
        capacity_scaler = float(getattr(self.env_params, "capacity_scaler", 1.0))
        device_instances: list[Any] = []
        instances_by_type: dict[str, list[tuple[int, Any]]] = {
            spec.type_name: [] for spec in self.device_specs
        }
        device_types: list[str] = []
        controllable_indices: list[int] = []
        metadata: list[tuple[float, float, float, float]] = []

        for device_idx, config in enumerate(device_configs):
            device_type = str(config["type"])
            spec = self.device_specs_by_type[device_type]
            block = spec.block_cls.from_config(
                config,
                dt=self.dt,
                episode_length=self.episode_length,
                capacity_scaler=capacity_scaler,
                default_action_type=action_type,
            )
            device_instances.append(block)
            instances_by_type[device_type].append((device_idx, block))
            device_types.append(device_type)
            if spec.controllable:
                controllable_indices.append(device_idx)
            metadata.append(
                tuple(float(value) for value in block.metadata_values())
            )

        discovered_controllable_indices = tuple(controllable_indices)
        if discovered_controllable_indices != self.controllable_indices_list:
            raise ValueError(
                "Device blocks produced controllable device order "
                f"{discovered_controllable_indices}, but AgentDeviceMapping "
                f"requires {self.controllable_indices_list}."
            )
        self.all_device_instances = tuple(device_instances)
        self.device_types_list = device_types
        self.num_controllable_devices = self.mapping.num_controllable_devices

        metadata_array = jnp.asarray(metadata, dtype=jnp.float32)
        self.max_power_list = metadata_array[:, 0]
        self.capacity_list = metadata_array[:, 1]
        self.hp_setpoint_list = metadata_array[:, 2]
        self.hp_deadband_list = metadata_array[:, 3]
        self.device_indices_by_type = {
            spec.type_name: jnp.asarray(
                [device_idx for device_idx, _ in instances_by_type[spec.type_name]],
                dtype=jnp.int32,
            )
            for spec in self.device_specs
        }
        self.device_type_counts = {
            device_type: int(indices.shape[0])
            for device_type, indices in self.device_indices_by_type.items()
        }

        plans: list[DeviceBatchPlan] = []
        for spec in self.device_specs:
            typed_instances = instances_by_type[spec.type_name]
            if not typed_instances:
                continue
            if not spec.controllable:
                indices = jnp.asarray(
                    [device_idx for device_idx, _ in typed_instances],
                    dtype=jnp.int32,
                )
                plans.append(
                    DeviceBatchPlan(
                        spec=spec,
                        batched_blocks=tuple(
                            block for _, block in typed_instances
                        ),
                        device_indices=indices,
                        control_positions=jnp.empty((0,), dtype=jnp.int32),
                    )
                )
                continue

            # Flax static fields are PyTreeDef metadata. Split variants instead
            # of padding or rejecting valid heterogeneous execution settings.
            variant_groups: list[
                tuple[BlockBatchSignature, list[tuple[int, Any]]]
            ] = []
            for item in typed_instances:
                signature = self._controllable_block_signature(spec, item[1])
                for existing_signature, group in variant_groups:
                    if signature == existing_signature:
                        group.append(item)
                        break
                else:
                    variant_groups.append((signature, [item]))

            for _, group in variant_groups:
                indices = jnp.asarray(
                    [device_idx for device_idx, _ in group], dtype=jnp.int32
                )
                positions = jnp.asarray(
                    self.mapping.device_to_controllable_position[indices],
                    dtype=jnp.int32,
                )
                blocks = [block for _, block in group]
                batched_blocks = jax.tree_util.tree_map(
                    lambda *values: jnp.stack(values),
                    *blocks,
                )
                plans.append(
                    DeviceBatchPlan(
                        spec=spec,
                        batched_blocks=batched_blocks,
                        device_indices=indices,
                        control_positions=positions,
                    )
                )

        self.passive_device_batch_plans = tuple(
            plan for plan in plans if not plan.spec.controllable
        )
        self.controllable_device_batch_plans = tuple(
            plan for plan in plans if plan.spec.controllable
        )
        # Execution has two explicit phases. Catalog order is preserved within
        # each phase even when a custom passive type is appended after a
        # controllable type in the selected environment definition.
        self.device_batch_plans = (
            *self.passive_device_batch_plans,
            *self.controllable_device_batch_plans,
        )
        self.device_plans_by_type = {
            spec.type_name: tuple(
                plan
                for plan in self.device_batch_plans
                if plan.spec.type_name == spec.type_name
            )
            for spec in self.device_specs
        }
        self._cache_initial_state_metadata()

    @staticmethod
    def _controllable_block_signature(
        spec: DeviceSpec,
        block: Any,
    ) -> BlockBatchSignature:
        """Return the exact PyTree and dynamic-leaf contract for batching."""
        leaves, tree_def = jax.tree_util.tree_flatten(block)
        if jax.tree_util.treedef_is_leaf(tree_def):
            raise TypeError(
                f"Controllable block {spec.type_name!r} must be a registered "
                "JAX PyTree, for example a flax.struct.dataclass."
            )

        leaf_signature: list[BlockLeafSignature] = []
        for leaf_index, leaf in enumerate(leaves):
            try:
                value = jnp.asarray(leaf)
            except (TypeError, ValueError) as exc:
                raise TypeError(
                    f"Controllable block {spec.type_name!r} dynamic leaf "
                    f"{leaf_index} must be array-like."
                ) from exc
            leaf_signature.append((tuple(value.shape), str(value.dtype)))
        return tree_def, tuple(leaf_signature)

    def _cache_initial_state_metadata(self) -> None:
        """Build float32 ``(D,)`` initial values and bounds from block hooks."""
        initial = {
            field: jnp.zeros((self.num_devices,), dtype=jnp.float32)
            for field in self.physical_state_fields
        }
        lower = {field: values for field, values in initial.items()}
        upper = {field: values for field, values in initial.items()}
        perturb_scale = {field: values for field, values in initial.items()}

        for plan in self.controllable_device_batch_plans:
            field = plan.spec.state_field
            if field is None:
                raise ValueError(
                    f"Controllable device {plan.spec.type_name!r} has no state field."
                )
            values = jax.vmap(
                plan.spec.block_cls.initial_state_bounds, in_axes=(0,)
            )(plan.batched_blocks)
            initial[field] = initial[field].at[plan.device_indices].set(values[0])
            lower[field] = lower[field].at[plan.device_indices].set(values[1])
            upper[field] = upper[field].at[plan.device_indices].set(values[2])
            perturb_scale[field] = perturb_scale[field].at[
                plan.device_indices
            ].set(values[3])

        self.initial_state_values = initial
        self.state_lower_bounds = lower
        self.state_upper_bounds = upper
        self.state_perturb_scales = perturb_scale

    def init_network(self) -> None:
        network_cls = getattr(self, "network_cls", None)
        if network_cls is None:
            raise ValueError("network_cls must be set before init_network().")
        self.network = network_cls.create(**getattr(self, "network_kwargs", {}))

    def _step_network(
        self,
        state: State,
        device_step: DeviceStep,
        agent_metrics: AgentStepMetrics,
    ) -> NetworkStep:
        """Run one environment-specific network model."""
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Shared typed execution and grouped accounting
    # ------------------------------------------------------------------

    def standard_action_spaces(self) -> dict[str, Box]:
        """Return one flat action vector per logical agent."""
        return {
            agent: Box(-1, 1, (self.agent_action_dims[agent_idx],))
            for agent_idx, agent in enumerate(self.agents)
        }

    def action_space(self, agent: str) -> Any:
        return self.action_spaces[agent]

    def _build_agent_obs(
        self,
        controllable_obs: chex.Array,
    ) -> tuple[chex.Array, ...]:
        """Group float32 ``(C, F)`` rows into one flat vector per agent."""
        observations: list[chex.Array] = []
        start = 0
        for action_dim in self.agent_action_dims:
            end = start + action_dim
            observations.append(jnp.reshape(controllable_obs[start:end], (-1,)))
            start = end
        return tuple(observations)

    def standard_map_actions(
        self,
        actions: dict[str, chex.Array],
    ) -> jnp.ndarray:
        """Map grouped scalar actions to float32 ``(D, 1)`` with one scatter."""
        grouped_actions = [
            jnp.asarray(actions[agent], dtype=jnp.float32).reshape(
                (self.agent_action_dims[agent_idx],)
            )
            for agent_idx, agent in enumerate(self.agents)
        ]
        controllable_actions = jnp.concatenate(grouped_actions, axis=0)[:, None]
        return self.mapping.controllable_actions_to_device_buffer(
            controllable_actions
        )

    def _agent_actions_to_device_actions(
        self,
        actions: dict[str, chex.Array],
    ) -> jnp.ndarray:
        """Apply and validate the statically selected action mapping."""
        if set(actions) != set(self.agents):
            raise ValueError(
                "Actions must have exactly the configured agent keys; "
                f"received {tuple(actions)}."
            )
        device_actions = self.environment_definition.map_actions(self, actions)
        expected_shape = (self.num_devices, 1)
        if device_actions.shape != expected_shape or device_actions.dtype != jnp.float32:
            raise ValueError(
                "EnvironmentDefinition.map_actions must return float32 with shape "
                f"{expected_shape}; received {device_actions.dtype} "
                f"{device_actions.shape}."
            )
        return device_actions

    def _run_non_controllable_blocks(self, state: State) -> StepBuffers:
        """Run every passive plan and initialize float32 ``(D, ...)`` buffers."""
        net_load = jnp.zeros((self.num_devices,), dtype=jnp.float32)
        if self.passive_device_batch_plans:
            passive_indices = jnp.concatenate(
                [plan.device_indices for plan in self.passive_device_batch_plans]
            )
            passive_values = jnp.concatenate(
                [
                    plan.spec.block_cls.step_batch(
                        plan.batched_blocks,
                        state,
                        plan.device_indices,
                    )
                    for plan in self.passive_device_batch_plans
                ]
            )
            net_load = net_load.at[passive_indices].set(passive_values)

        constraint_shape = (self.num_devices, self.num_agent_constraints)
        missing_margin = jnp.full(
            constraint_shape,
            -jnp.inf,
            dtype=jnp.float32,
        )
        return StepBuffers(
            net_load_contribs=net_load,
            actual_power=jnp.zeros((self.num_devices,), dtype=jnp.float32),
            local_raw_cost=jnp.zeros((self.num_devices,), dtype=jnp.float32),
            raw_constraints=jnp.zeros(constraint_shape, dtype=jnp.float32),
            normalised_constraints=jnp.zeros(
                constraint_shape, dtype=jnp.float32
            ),
            raw_constraint_margins=missing_margin,
            normalised_constraint_margins=missing_margin,
        )

    def _constraint_rows(
        self,
        spec: DeviceSpec,
        result: Any,
        batch_size: int,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Pack violations and signed margins into float32 ``(N_batch, K)``."""
        fields = {constraint.name: constraint for constraint in spec.constraints}
        zero = jnp.zeros((batch_size,), dtype=jnp.float32)
        missing = jnp.full((batch_size,), -jnp.inf, dtype=jnp.float32)
        raw_columns: list[jnp.ndarray] = []
        normalised_columns: list[jnp.ndarray] = []
        raw_margin_columns: list[jnp.ndarray] = []
        normalised_margin_columns: list[jnp.ndarray] = []
        for constraint in self.agent_constraint_specs:
            binding = fields.get(constraint.name)
            if binding is None:
                raw_columns.append(zero)
                normalised_columns.append(zero)
                raw_margin_columns.append(missing)
                normalised_margin_columns.append(missing)
            else:
                raw_margin = jnp.ravel(
                    jnp.asarray(
                        getattr(result, binding.raw_margin_result_field),
                        dtype=jnp.float32,
                    )
                )
                normalised_margin = jnp.ravel(
                    jnp.asarray(
                        getattr(
                            result,
                            binding.normalised_margin_result_field,
                        ),
                        dtype=jnp.float32,
                    )
                )
                # Violation is defined once, before owner aggregation, so slack
                # from another device can never cancel an active violation.
                raw_columns.append(jax.nn.relu(raw_margin))
                normalised_columns.append(jax.nn.relu(normalised_margin))
                raw_margin_columns.append(raw_margin)
                normalised_margin_columns.append(normalised_margin)
        if not raw_columns:
            empty = jnp.empty((batch_size, 0), dtype=jnp.float32)
            return empty, empty, empty, empty
        return (
            jnp.stack(raw_columns, axis=1),
            jnp.stack(normalised_columns, axis=1),
            jnp.stack(raw_margin_columns, axis=1),
            jnp.stack(normalised_margin_columns, axis=1),
        )

    def _run_controllable_blocks(
        self,
        state: State,
        raw_action_batch: jnp.ndarray,
        buffers: StepBuffers,
    ) -> DeviceStep:
        """Run static typed batches; every block reads the same current state."""
        state_updates = {
            field: jnp.asarray(getattr(state, field), dtype=jnp.float32)
            for field in self.physical_state_fields
        }
        result_indices: list[jnp.ndarray] = []
        net_loads: list[jnp.ndarray] = []
        raw_costs: list[jnp.ndarray] = []
        actual_power: list[jnp.ndarray] = []
        raw_constraints: list[jnp.ndarray] = []
        normalised_constraints: list[jnp.ndarray] = []
        raw_constraint_margins: list[jnp.ndarray] = []
        normalised_constraint_margins: list[jnp.ndarray] = []

        for plan in self.controllable_device_batch_plans:
            result = jax.vmap(
                plan.spec.block_cls.step, in_axes=(0, None, None, 0)
            )(
                plan.batched_blocks,
                state,
                raw_action_batch,
                plan.device_indices,
            )
            state_field = plan.spec.state_field
            if state_field is None:
                raise ValueError(
                    f"Controllable device {plan.spec.type_name!r} has no state field."
                )
            # Accumulate variant writes into the existing next-state array while
            # keeping all physics reads on the original synchronous state.
            state_updates[state_field] = state_updates[state_field].at[
                plan.device_indices
            ].set(jnp.ravel(jnp.asarray(result.next_phys_state, dtype=jnp.float32)))
            (
                raw_rows,
                normalised_rows,
                raw_margin_rows,
                normalised_margin_rows,
            ) = self._constraint_rows(
                plan.spec,
                result,
                int(plan.device_indices.shape[0]),
            )
            result_indices.append(plan.device_indices)
            net_loads.append(
                jnp.ravel(
                    jnp.asarray(result.net_load_contrib, dtype=jnp.float32)
                )
            )
            raw_costs.append(
                jnp.ravel(jnp.asarray(result.raw_cost, dtype=jnp.float32))
            )
            actual_power.append(
                jnp.ravel(jnp.asarray(result.actual_power, dtype=jnp.float32))
            )
            raw_constraints.append(raw_rows)
            normalised_constraints.append(normalised_rows)
            raw_constraint_margins.append(raw_margin_rows)
            normalised_constraint_margins.append(normalised_margin_rows)

        indices = jnp.concatenate(result_indices)
        return DeviceStep(
            state_updates=state_updates,
            buffers=StepBuffers(
                net_load_contribs=buffers.net_load_contribs.at[indices].set(
                    jnp.concatenate(net_loads)
                ),
                actual_power=buffers.actual_power.at[indices].set(
                    jnp.concatenate(actual_power)
                ),
                local_raw_cost=buffers.local_raw_cost.at[indices].set(
                    jnp.concatenate(raw_costs)
                ),
                raw_constraints=buffers.raw_constraints.at[indices].set(
                    jnp.concatenate(raw_constraints, axis=0)
                ),
                normalised_constraints=buffers.normalised_constraints.at[
                    indices
                ].set(jnp.concatenate(normalised_constraints, axis=0)),
                raw_constraint_margins=buffers.raw_constraint_margins.at[
                    indices
                ].set(jnp.concatenate(raw_constraint_margins, axis=0)),
                normalised_constraint_margins=(
                    buffers.normalised_constraint_margins.at[indices].set(
                        jnp.concatenate(
                            normalised_constraint_margins,
                            axis=0,
                        )
                    )
                ),
            ),
        )

    def _step_devices(
        self,
        state: State,
        actions: dict[str, chex.Array],
    ) -> DeviceStep:
        """Execute passive then controllable batches in catalog protocol order."""
        buffers = self._run_non_controllable_blocks(state)
        raw_actions = self._agent_actions_to_device_actions(actions)
        return self._run_controllable_blocks(state, raw_actions, buffers)

    def _aggregate_agent_step(
        self,
        state: State,
        buffers: StepBuffers,
    ) -> AgentStepMetrics:
        """Aggregate load, local cost, and all constraints with one scatter-add."""
        device_metrics = jnp.concatenate(
            [
                buffers.net_load_contribs[:, None],
                buffers.local_raw_cost[:, None],
                buffers.raw_constraints,
                buffers.normalised_constraints,
            ],
            axis=1,
        )
        agent_metrics = self.mapping.sum_device_values_to_agents(device_metrics)
        constraint_start = 2
        normalised_start = constraint_start + self.num_agent_constraints
        agent_net_load = agent_metrics[:, 0]
        energy_cost = (
            jax.nn.relu(agent_net_load) * state.p_imp
            - jax.nn.relu(-agent_net_load) * state.p_exp
        ) * self.dt
        # A constraint owned by several devices uses the worst signed margin.
        # Inapplicable pairs remain -inf internally, then become finite zero in
        # the public API and are distinguished by the boolean mask.
        margin_shape = (self.num_agents, self.num_agent_constraints)
        missing_margins = jnp.full(
            margin_shape,
            -jnp.inf,
            dtype=jnp.float32,
        )
        raw_margins = missing_margins.at[self.device_to_agent].max(
            buffers.raw_constraint_margins
        )
        normalised_margins = missing_margins.at[self.device_to_agent].max(
            buffers.normalised_constraint_margins
        )
        applicability = self.agent_constraint_applicability
        return AgentStepMetrics(
            net_load=agent_net_load.astype(jnp.float32),
            raw_cost=(agent_metrics[:, 1] + energy_cost).astype(jnp.float32),
            raw_constraints=agent_metrics[
                :, constraint_start:normalised_start
            ].astype(jnp.float32),
            normalised_constraints=agent_metrics[
                :, normalised_start:
            ].astype(jnp.float32),
            raw_constraint_margins=jnp.where(
                applicability,
                raw_margins,
                0.0,
            ).astype(jnp.float32),
            normalised_constraint_margins=jnp.where(
                applicability,
                normalised_margins,
                0.0,
            ).astype(jnp.float32),
            constraint_applicability=applicability,
        )

    def _agent_constraint_infos(
        self,
        metrics: AgentStepMetrics,
    ) -> tuple[dict[str, jnp.ndarray], dict[str, jnp.ndarray]]:
        """Build trainer keys directly from the static constraint catalog."""
        normalised = {
            constraint.name: metrics.normalised_constraints[:, constraint_idx]
            for constraint_idx, constraint in enumerate(
                self.agent_constraint_specs
            )
        }
        original = {
            constraint.raw_name: metrics.raw_constraints[:, constraint_idx]
            for constraint_idx, constraint in enumerate(
                self.agent_constraint_specs
            )
        }
        return normalised, original

    def _agent_margin_infos(
        self,
        metrics: AgentStepMetrics,
    ) -> tuple[
        dict[str, jnp.ndarray],
        dict[str, jnp.ndarray],
        dict[str, jnp.ndarray],
    ]:
        """Expose owner-wise margins and their static applicability mask."""
        normalised = {
            constraint.name: metrics.normalised_constraint_margins[
                :, constraint_idx
            ]
            for constraint_idx, constraint in enumerate(
                self.agent_constraint_specs
            )
        }
        original = {
            constraint.raw_name: metrics.raw_constraint_margins[
                :, constraint_idx
            ]
            for constraint_idx, constraint in enumerate(
                self.agent_constraint_specs
            )
        }
        applicability = {
            constraint.name: metrics.constraint_applicability[:, constraint_idx]
            for constraint_idx, constraint in enumerate(
                self.agent_constraint_specs
            )
        }
        return normalised, original, applicability

    # ------------------------------------------------------------------
    # Composable transition, accounting, termination, and telemetry
    # ------------------------------------------------------------------

    @staticmethod
    def _tree_signature(tree: Any, name: str) -> tuple[Any, tuple[tuple, ...]]:
        """Return the exact PyTree, shape, and dtype signature used by JAX scans."""
        leaves, tree_def = jax.tree_util.tree_flatten(tree)
        signature: list[tuple[tuple[int, ...], str]] = []
        for leaf_idx, leaf in enumerate(leaves):
            try:
                value = jnp.asarray(leaf)
            except (TypeError, ValueError) as exc:
                raise TypeError(
                    f"{name} leaf {leaf_idx} must be a JAX-compatible array."
                ) from exc
            signature.append((tuple(value.shape), str(value.dtype)))
        return tree_def, tuple(signature)

    def _validate_user_state_update(
        self,
        previous_user_state: Any,
        next_user_state: Any,
    ) -> None:
        """Require user state to remain an exact-shape, exact-dtype JAX PyTree."""
        previous_signature = self._tree_signature(
            previous_user_state, "previous user_state"
        )
        next_signature = self._tree_signature(next_user_state, "next user_state")
        if previous_signature != next_signature:
            raise ValueError(
                "EnvironmentDefinition.update_user_state changed the user_state "
                "PyTree, shape, or dtype. JAX scan carry structure must be fixed; "
                f"previous={previous_signature}, next={next_signature}."
            )

    @staticmethod
    def _require_float32_shape(
        value: chex.Array,
        name: str,
        shape: tuple[int, ...],
    ) -> None:
        array = jnp.asarray(value)
        if array.dtype != jnp.float32 or array.shape != shape:
            raise ValueError(
                f"{name} must have dtype float32 and shape {shape}; received "
                f"{array.dtype} {array.shape}."
            )

    @staticmethod
    def _require_bool_shape(
        value: chex.Array,
        name: str,
        shape: tuple[int, ...],
    ) -> None:
        array = jnp.asarray(value)
        if array.dtype != jnp.bool_ or array.shape != shape:
            raise ValueError(
                f"{name} must have dtype bool and shape {shape}; received "
                f"{array.dtype} {array.shape}."
            )

    def _validate_accounting(self, accounting: AccountingOutput) -> None:
        """Validate the fixed trainer-facing cost and constraint schema."""
        if not isinstance(accounting, AccountingOutput):
            raise TypeError(
                "EnvironmentDefinition.accounting must return AccountingOutput."
            )
        agent_shape = (self.num_agents,)
        self._require_float32_shape(accounting.rewards, "rewards", agent_shape)
        self._require_float32_shape(
            accounting.normalised_agent_costs,
            "normalised_agent_costs",
            agent_shape,
        )
        self._require_float32_shape(
            accounting.raw_agent_costs, "raw_agent_costs", agent_shape
        )

        expected_agent_keys = set(self.agent_constraint_names)
        expected_raw_agent_keys = {
            constraint.raw_name for constraint in self.agent_constraint_specs
        }
        if set(accounting.normalised_agent_constraints) != expected_agent_keys:
            raise ValueError(
                "normalised_agent_constraints must match "
                f"{tuple(self.agent_constraint_names)} exactly."
            )
        if set(accounting.raw_agent_constraints) != expected_raw_agent_keys:
            raise ValueError(
                "raw_agent_constraints must match "
                f"{tuple(sorted(expected_raw_agent_keys))} exactly."
            )
        for name, value in accounting.normalised_agent_constraints.items():
            self._require_float32_shape(value, name, agent_shape)
        for name, value in accounting.raw_agent_constraints.items():
            self._require_float32_shape(value, name, agent_shape)

        expected_global_keys = set(self.global_constraint_names)
        expected_raw_global_keys = set(
            self.global_constraint_original_names.values()
        )
        if set(accounting.normalised_global_constraints) != expected_global_keys:
            raise ValueError(
                "normalised_global_constraints must match "
                f"{tuple(self.global_constraint_names)} exactly."
            )
        if set(accounting.raw_global_constraints) != expected_raw_global_keys:
            raise ValueError(
                "raw_global_constraints must match "
                f"{tuple(sorted(expected_raw_global_keys))} exactly."
            )
        self._require_float32_shape(
            accounting.normalised_global_cost_extra,
            "normalised_global_cost_extra",
            (),
        )
        self._require_float32_shape(
            accounting.raw_global_cost_extra, "raw_global_cost_extra", ()
        )
        for name, value in accounting.normalised_global_constraints.items():
            self._require_float32_shape(value, name, ())
        for name, value in accounting.raw_global_constraints.items():
            self._require_float32_shape(value, name, ())

    def _validate_network_step(self, network_step: NetworkStep) -> None:
        """Validate the network shell's fixed state and constraint boundary."""
        if not isinstance(network_step, NetworkStep):
            raise TypeError("_step_network() must return NetworkStep.")
        for field_name in NetworkStateUpdate._fields:
            self._require_float32_shape(
                getattr(network_step.state_update, field_name),
                f"network state {field_name}",
                (),
            )
        self._require_float32_shape(
            network_step.voltage_observation,
            "network voltage_observation",
            (self.num_devices,),
        )
        if set(network_step.normalised_constraints) != set(
            self.global_constraint_names
        ):
            raise ValueError(
                "Network normalised constraints must match "
                f"{tuple(self.global_constraint_names)} exactly."
            )
        expected_raw_names = set(self.global_constraint_original_names.values())
        if set(network_step.raw_constraints) != expected_raw_names:
            raise ValueError(
                "Network raw constraints must match "
                f"{tuple(sorted(expected_raw_names))} exactly."
            )
        if set(network_step.normalised_constraint_margins) != set(
            self.global_constraint_names
        ):
            raise ValueError(
                "Network normalised constraint margins must match "
                f"{tuple(self.global_constraint_names)} exactly."
            )
        if set(network_step.raw_constraint_margins) != expected_raw_names:
            raise ValueError(
                "Network raw constraint margins must match "
                f"{tuple(sorted(expected_raw_names))} exactly."
            )
        if set(network_step.constraint_applicability) != set(
            self.global_constraint_names
        ):
            raise ValueError(
                "Network constraint applicability must match "
                f"{tuple(self.global_constraint_names)} exactly."
            )
        for name, value in network_step.normalised_constraints.items():
            self._require_float32_shape(value, name, ())
        for name, value in network_step.raw_constraints.items():
            self._require_float32_shape(value, name, ())
        for name, value in network_step.normalised_constraint_margins.items():
            self._require_float32_shape(value, name, ())
        for name, value in network_step.raw_constraint_margins.items():
            self._require_float32_shape(value, name, ())
        for name, value in network_step.constraint_applicability.items():
            self._require_bool_shape(value, name, ())

    def _validate_observations(
        self,
        observations: dict[str, chex.Array],
    ) -> None:
        """Validate the policy-facing observation boundary before compilation."""
        if set(observations) != set(self.agents):
            raise ValueError(
                "Observations must have exactly the configured agent keys; "
                f"received {tuple(observations)}."
            )
        for agent, observation in observations.items():
            value = jnp.asarray(observation)
            if value.dtype != jnp.float32 or value.ndim != 1:
                raise ValueError(
                    f"Observation for {agent!r} must be a rank-one float32 "
                    f"array; received {value.dtype} {value.shape}."
                )

    def _validate_transition(
        self,
        previous_state: State,
        transition: CoreTransition,
    ) -> None:
        """Validate the stable boundary required by JIT, scan, and trainers."""
        if not isinstance(transition, CoreTransition):
            raise TypeError(
                "EnvironmentDefinition.transition must return CoreTransition."
            )
        previous_state_signature = self._tree_signature(
            previous_state, "previous state"
        )
        next_state_signature = self._tree_signature(
            transition.next_state, "next state"
        )
        if previous_state_signature != next_state_signature:
            raise ValueError(
                "EnvironmentDefinition.transition changed the State PyTree, "
                "shape, or dtype."
            )
        self._validate_observations(transition.observations)

        if set(transition.rewards) != set(self.agents):
            raise ValueError(
                "Rewards must have exactly the configured agent keys."
            )
        for agent, reward in transition.rewards.items():
            self._require_float32_shape(reward, f"reward[{agent!r}]", ())

        expected_done_keys = {*self.agents, "__all__"}
        if set(transition.dones) != expected_done_keys:
            raise ValueError(
                "Dones must have every agent key and '__all__' exactly."
            )
        for name, done in transition.dones.items():
            value = jnp.asarray(done)
            if value.dtype != jnp.bool_ or value.shape != ():
                raise ValueError(f"done[{name!r}] must be a scalar bool.")

        if set(transition.infos) != {"normalised", "original", "margins"}:
            raise ValueError(
                "Transition infos must contain exactly 'normalised', "
                "'original', and 'margins'; evaluation telemetry belongs in "
                "step_with_telemetry()."
            )
        normalised = transition.infos["normalised"]
        original = transition.infos["original"]
        expected_section_keys = {
            "agent_costs",
            "agent_constraints",
            "global_cost_extra",
            "global_constraints",
        }
        expected_original_keys = {
            "agent_costs_GBP",
            "agent_constraints",
            "global_cost_extra_GBP",
            "global_constraints",
        }
        if (
            set(normalised) != expected_section_keys
            or set(original) != expected_original_keys
        ):
            raise ValueError(
                "Transition infos do not match the fixed accounting schema."
            )
        public_accounting = AccountingOutput(
            rewards=jnp.stack(
                [transition.rewards[agent] for agent in self.agents]
            ),
            normalised_agent_costs=normalised["agent_costs"],
            raw_agent_costs=original["agent_costs_GBP"],
            normalised_agent_constraints=normalised["agent_constraints"],
            raw_agent_constraints=original["agent_constraints"],
            normalised_global_cost_extra=normalised["global_cost_extra"],
            raw_global_cost_extra=original["global_cost_extra_GBP"],
            normalised_global_constraints=normalised["global_constraints"],
            raw_global_constraints=original["global_constraints"],
        )
        self._validate_accounting(public_accounting)
        self._validate_margin_infos(transition.infos["margins"])

    def _validate_margin_infos(self, margins: dict[str, Any]) -> None:
        """Validate the fixed signed-margin schema exposed to learners."""
        if set(margins) != {"normalised", "original", "applicability"}:
            raise ValueError(
                "margins must contain exactly 'normalised', 'original', and "
                "'applicability'."
            )
        for section_name in ("normalised", "original", "applicability"):
            section = margins[section_name]
            if set(section) != {"agent_constraints", "global_constraints"}:
                raise ValueError(
                    f"margins[{section_name!r}] must contain exactly "
                    "'agent_constraints' and 'global_constraints'."
                )

        normalised = margins["normalised"]
        original = margins["original"]
        applicability = margins["applicability"]
        expected_agent_names = set(self.agent_constraint_names)
        expected_raw_agent_names = {
            constraint.raw_name for constraint in self.agent_constraint_specs
        }
        expected_global_names = set(self.global_constraint_names)
        expected_raw_global_names = set(
            self.global_constraint_original_names.values()
        )
        if set(normalised["agent_constraints"]) != expected_agent_names:
            raise ValueError("Normalised agent margin keys do not match the catalog.")
        if set(original["agent_constraints"]) != expected_raw_agent_names:
            raise ValueError("Raw agent margin keys do not match the catalog.")
        if set(applicability["agent_constraints"]) != expected_agent_names:
            raise ValueError(
                "Agent margin applicability keys do not match the catalog."
            )
        if set(normalised["global_constraints"]) != expected_global_names:
            raise ValueError("Normalised global margin keys do not match the network.")
        if set(original["global_constraints"]) != expected_raw_global_names:
            raise ValueError("Raw global margin keys do not match the network.")
        if set(applicability["global_constraints"]) != expected_global_names:
            raise ValueError(
                "Global margin applicability keys do not match the network."
            )

        agent_shape = (self.num_agents,)
        for section_name in ("normalised", "original"):
            section = margins[section_name]
            for name, value in section["agent_constraints"].items():
                self._require_float32_shape(value, name, agent_shape)
            for name, value in section["global_constraints"].items():
                self._require_float32_shape(value, name, ())
        for name, value in applicability["agent_constraints"].items():
            self._require_bool_shape(value, name, agent_shape)
        for name, value in applicability["global_constraints"].items():
            self._require_bool_shape(value, name, ())

    def standard_accounting(
        self,
        previous_state: State,
        actions: dict[str, chex.Array],
        device_step: DeviceStep,
        agent_metrics: AgentStepMetrics,
        network_step: NetworkStep,
        next_state: State,
    ) -> AccountingOutput:
        """Preserve the built-in objective while making reward authoritative."""
        del previous_state, actions, device_step, next_state
        normalised_agent_constraints, raw_agent_constraints = (
            self._agent_constraint_infos(agent_metrics)
        )
        normalised_agent_costs = (
            agent_metrics.raw_cost / self.mean_power_scale * 200
        ).astype(jnp.float32)
        return AccountingOutput(
            rewards=(-normalised_agent_costs / 1000.0).astype(jnp.float32),
            normalised_agent_costs=normalised_agent_costs,
            raw_agent_costs=agent_metrics.raw_cost.astype(jnp.float32),
            normalised_agent_constraints=normalised_agent_constraints,
            raw_agent_constraints=raw_agent_constraints,
            normalised_global_cost_extra=jnp.asarray(0.0, dtype=jnp.float32),
            raw_global_cost_extra=jnp.asarray(0.0, dtype=jnp.float32),
            normalised_global_constraints=network_step.normalised_constraints,
            raw_global_constraints=network_step.raw_constraints,
        )

    def standard_termination(
        self,
        previous_state: State,
        next_state: State,
        accounting: AccountingOutput,
    ) -> chex.Array:
        """Terminate all logical agents at the fixed episode horizon."""
        del previous_state, accounting
        return next_state.t >= self.episode_length

    def _build_next_state(
        self,
        state: State,
        device_step: DeviceStep,
        network_step: NetworkStep,
        next_exogenous: ExogenousStep,
    ) -> State:
        """Build the common next state before updating the custom user subtree."""
        update = network_step.state_update
        state_updates = device_step.state_updates
        return self._build_state(
            t=state.t + 1,
            step_count=state.step_count + 1,
            soc=state_updates["soc"],
            indoor_temp=state_updates["indoor_temp"],
            gen_p=state_updates["gen_p_prev"],
            outdoor_temp=next_exogenous.outdoor_temp,
            sub_power=update.substation_power,
            v_min_A=update.v_min_A,
            v_max_A=update.v_max_A,
            v_min_B=update.v_min_B,
            v_max_B=update.v_max_B,
            v_min_C=update.v_min_C,
            v_max_C=update.v_max_C,
            line_load=update.max_line_loading,
            demand=next_exogenous.demand,
            solar=next_exogenous.solar,
            p_imp=next_exogenous.p_imp,
            p_exp=next_exogenous.p_exp,
            user_state=state.user_state,
        )

    def _build_infos(
        self,
        accounting: AccountingOutput,
        agent_metrics: AgentStepMetrics,
        network_step: NetworkStep,
    ) -> dict[str, Any]:
        """Keep optimisation signals compact and separate from telemetry."""
        (
            normalised_agent_margins,
            raw_agent_margins,
            agent_applicability,
        ) = self._agent_margin_infos(agent_metrics)
        return {
            "normalised": {
                "agent_costs": accounting.normalised_agent_costs,
                "agent_constraints": accounting.normalised_agent_constraints,
                "global_cost_extra": accounting.normalised_global_cost_extra,
                "global_constraints": accounting.normalised_global_constraints,
            },
            "original": {
                "agent_costs_GBP": accounting.raw_agent_costs,
                "agent_constraints": accounting.raw_agent_constraints,
                "global_cost_extra_GBP": accounting.raw_global_cost_extra,
                "global_constraints": accounting.raw_global_constraints,
            },
            "margins": {
                "normalised": {
                    "agent_constraints": normalised_agent_margins,
                    "global_constraints": (
                        network_step.normalised_constraint_margins
                    ),
                },
                "original": {
                    "agent_constraints": raw_agent_margins,
                    "global_constraints": network_step.raw_constraint_margins,
                },
                "applicability": {
                    "agent_constraints": agent_applicability,
                    "global_constraints": network_step.constraint_applicability,
                },
            },
        }

    def standard_transition(
        self,
        key: chex.PRNGKey,
        state: State,
        actions: dict[str, chex.Array],
        next_episode_step: EpisodeStep,
    ) -> CoreTransition:
        """Run the fixed device -> network -> user-component pipeline once."""
        device_step = self._step_devices(state, actions)
        agent_metrics = self._aggregate_agent_step(state, device_step.buffers)
        network_step = self._step_network(state, device_step, agent_metrics)
        self._validate_network_step(network_step)
        next_exogenous = self._global_exogenous_from_episode_step(next_episode_step)
        provisional_next_state = self._build_next_state(
            state, device_step, network_step, next_exogenous
        )
        next_user_state = self.environment_definition.update_user_state(
            self,
            key,
            state,
            actions,
            provisional_next_state,
        )
        self._validate_user_state_update(state.user_state, next_user_state)
        next_state = provisional_next_state.replace(user_state=next_user_state)
        accounting = self.environment_definition.accounting(
            self,
            state,
            actions,
            device_step,
            agent_metrics,
            network_step,
            next_state,
        )
        self._validate_accounting(accounting)
        done = jnp.asarray(
            self.environment_definition.termination(
                self, state, next_state, accounting
            )
        )
        if done.dtype != jnp.bool_ or done.shape != ():
            raise ValueError(
                "EnvironmentDefinition.termination must return a scalar bool."
            )

        observations = self.get_obs(next_state, network_step.voltage_observation)
        rewards = {
            agent: accounting.rewards[agent_idx]
            for agent_idx, agent in enumerate(self.agents)
        }
        dones = {agent: done for agent in self.agents}
        dones["__all__"] = done
        return CoreTransition(
            observations=observations,
            next_state=next_state,
            rewards=rewards,
            dones=dones,
            infos=self._build_infos(accounting, agent_metrics, network_step),
            telemetry_context=TransitionContext(
                key=key,
                previous_state=state,
                actions=actions,
                device_step=device_step,
                agent_metrics=agent_metrics,
                network_step=network_step,
                next_exogenous=next_exogenous,
            ),
        )

    @partial(jax.jit, static_argnums=(0,))
    def step_env(
        self,
        key: chex.PRNGKey,
        state: State,
        actions: dict[str, chex.Array],
        next_episode_step: EpisodeStep,
    ) -> tuple[dict, State, dict, dict, dict]:
        """Execute the selected static transition without telemetry payloads."""
        transition = self.environment_definition.transition(
            self, key, state, actions, next_episode_step
        )
        self._validate_transition(state, transition)
        return (
            transition.observations,
            transition.next_state,
            transition.rewards,
            transition.dones,
            transition.infos,
        )

    @partial(jax.jit, static_argnums=(0,))
    def step_with_telemetry(
        self,
        key: chex.PRNGKey,
        state: State,
        actions: dict[str, chex.Array],
        next_episode_step: EpisodeStep,
    ) -> tuple[dict, State, dict, dict, dict, dict]:
        """Execute one transition and materialise its declared telemetry once."""
        transition = self.environment_definition.transition(
            self, key, state, actions, next_episode_step
        )
        self._validate_transition(state, transition)
        telemetry = self.environment_definition.telemetry(self, transition)
        self._validate_telemetry(telemetry)
        return (
            transition.observations,
            transition.next_state,
            transition.rewards,
            transition.dones,
            transition.infos,
            telemetry,
        )

    def standard_telemetry_schema(self) -> tuple[TelemetryField, ...]:
        """Describe evaluation-only leaves; symbolic axes resolve at construction."""
        fields = (
            TelemetryField("device_action_power_kW", ("device",), "kW"),
            TelemetryField("agent_action_power_kW", ("agent",), "kW"),
            TelemetryField("device_net_load_kW", ("device",), "kW"),
            TelemetryField("agent_net_load_kW", ("agent",), "kW"),
            TelemetryField("soc_kWh", ("device",), "kWh"),
            TelemetryField("indoor_temp_degC", ("device",), "degC"),
            TelemetryField("generator_power_kW", ("device",), "kW"),
            TelemetryField("demand_kW", ("device",), "kW"),
            TelemetryField("solar_kW", ("device",), "kW"),
            TelemetryField("import_price_GBP_per_kWh", ("agent",), "GBP/kWh"),
            TelemetryField("export_price_GBP_per_kWh", ("agent",), "GBP/kWh"),
            TelemetryField("reward", ("agent",), "normalised"),
            TelemetryField("agent_cost_GBP", ("agent",), "GBP"),
            TelemetryField("substation_power_kW", (), "kW"),
            TelemetryField("v_min_A_pu", (), "pu"),
            TelemetryField("v_max_A_pu", (), "pu"),
            TelemetryField("v_min_B_pu", (), "pu"),
            TelemetryField("v_max_B_pu", (), "pu"),
            TelemetryField("v_min_C_pu", (), "pu"),
            TelemetryField("v_max_C_pu", (), "pu"),
        )
        return fields + self._network_telemetry_schema()

    def _network_telemetry_schema(self) -> tuple[TelemetryField, ...]:
        """Return network-specific diagnostics beyond the common state summary."""
        return ()

    def standard_telemetry(
        self,
        transition: CoreTransition,
    ) -> dict[str, chex.Array]:
        """Build evaluation telemetry from the already-computed transition."""
        context = transition.telemetry_context
        if not isinstance(context, TransitionContext):
            raise TypeError(
                "standard_telemetry requires the standard TransitionContext; "
                "a custom transition must also define its telemetry builder."
            )
        next_state = transition.next_state
        buffers = context.device_step.buffers
        telemetry = {
            "device_action_power_kW": buffers.actual_power,
            "agent_action_power_kW": self.mapping.sum_device_values_to_agents(
                buffers.actual_power
            ),
            "device_net_load_kW": buffers.net_load_contribs,
            "agent_net_load_kW": context.agent_metrics.net_load,
            "soc_kWh": next_state.soc,
            "indoor_temp_degC": next_state.indoor_temp,
            "generator_power_kW": next_state.gen_p_prev,
            "demand_kW": context.previous_state.demand,
            "solar_kW": context.previous_state.solar,
            "import_price_GBP_per_kWh": context.previous_state.p_imp,
            "export_price_GBP_per_kWh": context.previous_state.p_exp,
            "reward": jnp.stack(
                [transition.rewards[agent] for agent in self.agents]
            ),
            "agent_cost_GBP": transition.infos["original"]["agent_costs_GBP"],
            "substation_power_kW": next_state.substation_power,
            "v_min_A_pu": next_state.v_min_A,
            "v_max_A_pu": next_state.v_max_A,
            "v_min_B_pu": next_state.v_min_B,
            "v_max_B_pu": next_state.v_max_B,
            "v_min_C_pu": next_state.v_min_C,
            "v_max_C_pu": next_state.v_max_C,
        }
        return {**telemetry, **context.network_step.telemetry}

    def _validate_telemetry(self, telemetry: dict[str, chex.Array]) -> None:
        """Require telemetry to match its declared static key/shape/dtype schema."""
        schema = self.environment_definition.telemetry_schema(self)
        expected_names = tuple(field.name for field in schema)
        if len(set(expected_names)) != len(expected_names):
            raise ValueError("Telemetry schema field names must be unique.")
        if set(telemetry) != set(expected_names):
            raise ValueError(
                "Telemetry keys must match the declared schema exactly; expected "
                f"{expected_names}, received {tuple(telemetry)}."
            )
        axis_sizes = {
            "agent": self.num_agents,
            "device": self.num_devices,
            "controllable_device": self.num_controllable_devices,
        }
        for field in schema:
            unknown_axes = {
                axis
                for axis in field.shape
                if isinstance(axis, str) and axis not in axis_sizes
            }
            if unknown_axes:
                raise ValueError(
                    f"Telemetry {field.name!r} uses unknown axes "
                    f"{tuple(sorted(unknown_axes))}."
                )
            expected_shape = tuple(
                axis_sizes[axis] if isinstance(axis, str) else axis
                for axis in field.shape
            )
            value = jnp.asarray(telemetry[field.name])
            if value.dtype != jnp.dtype(field.dtype) or value.shape != expected_shape:
                raise ValueError(
                    f"Telemetry {field.name!r} must have dtype {field.dtype} and "
                    f"shape {expected_shape}; received {value.dtype} {value.shape}."
                )

    # ------------------------------------------------------------------
    # Compact profiles, initial state, reset, and observations
    # ------------------------------------------------------------------

    def _init_data_profiles(self) -> None:
        """Initialize train-fitted normalization vectors."""
        episode_split = "train" if self.mode == "train" else "test"
        self.split_episode_count = self.episode_provider.get_split_episode_count(
            episode_split
        )
        statistics = self.episode_provider.get_normalization_stats("train")
        self.import_price_min = self._require_vector(
            statistics["import_price_min"], "import_price_min", self.num_agents
        )
        self.import_price_max = self._require_vector(
            statistics["import_price_max"], "import_price_max", self.num_agents
        )
        self.export_price_min = self._require_vector(
            statistics["export_price_min"], "export_price_min", self.num_agents
        )
        self.export_price_max = self._require_vector(
            statistics["export_price_max"], "export_price_max", self.num_agents
        )
        self.net_demand_min = self._require_vector(
            statistics["net_demand_min"], "net_demand_min", self.num_agents
        )
        self.net_demand_max = self._require_vector(
            statistics["net_demand_max"], "net_demand_max", self.num_agents
        )
        self.outdoor_temp_min = self._require_vector(
            statistics["outdoor_temp_min"], "outdoor_temp_min", self.num_devices
        )
        self.outdoor_temp_max = self._require_vector(
            statistics["outdoor_temp_max"], "outdoor_temp_max", self.num_devices
        )

    @staticmethod
    def _require_vector(
        values: chex.Array,
        value_name: str,
        size: int,
    ) -> jnp.ndarray:
        vector = jnp.asarray(values, dtype=jnp.float32)
        expected_shape = (size,)
        if vector.shape != expected_shape:
            raise ValueError(
                f"Normalization value {value_name!r} has shape {vector.shape}; "
                f"expected {expected_shape}."
            )
        return vector

    def _device_signal_from_episode_step(
        self,
        episode_step: EpisodeStep,
        device_type: str,
        signal_name: str,
    ) -> jnp.ndarray:
        """Expand one compact group into sparse float32 device order ``(D,)``."""
        layout = self.episode_provider.device_layouts.get(device_type)
        if layout is None:
            return jnp.zeros((self.num_devices,), dtype=jnp.float32)
        device_indices = jnp.asarray(layout["device_indices"], dtype=jnp.int32)
        source_indices = jnp.asarray(layout["source_indices"], dtype=jnp.int32)
        source_values = jnp.asarray(
            episode_step[device_type][signal_name], dtype=jnp.float32
        )
        expected_shape = (len(layout["source_ids"]),)
        if source_values.shape != expected_shape:
            raise ValueError(
                f"{device_type}.{signal_name} has shape {source_values.shape}; "
                f"expected {expected_shape}."
            )
        profile_scales = jnp.asarray(
            layout["profile_scales"], dtype=jnp.float32
        )
        device_values = source_values[source_indices] * profile_scales
        return jnp.zeros((self.num_devices,), dtype=jnp.float32).at[
            device_indices
        ].set(device_values)

    def _global_exogenous_from_episode_step(
        self,
        episode_step: EpisodeStep,
    ) -> ExogenousStep:
        """Expand current compact signals to device and agent order."""
        agent_layout = self.episode_provider.agent_layout
        source_indices = jnp.asarray(
            agent_layout["source_indices"], dtype=jnp.int32
        )
        num_sources = len(agent_layout["source_ids"])
        agent_step = episode_step[AGENT_DATA_GROUP]
        import_sources = jnp.asarray(
            agent_step["import_price"], dtype=jnp.float32
        )
        export_sources = jnp.asarray(
            agent_step["export_price"], dtype=jnp.float32
        )
        expected_shape = (num_sources,)
        if (
            import_sources.shape != expected_shape
            or export_sources.shape != expected_shape
        ):
            raise ValueError(
                "agent tariff source arrays must both have shape "
                f"{expected_shape}; received {import_sources.shape} and "
                f"{export_sources.shape}."
            )
        return ExogenousStep(
            demand=self._device_signal_from_episode_step(
                episode_step, "demand", "demand"
            ),
            solar=self._device_signal_from_episode_step(
                episode_step, "solar", "solar"
            ),
            p_imp=import_sources[source_indices],
            p_exp=export_sources[source_indices],
            outdoor_temp=self._device_signal_from_episode_step(
                episode_step, "heat_pump", "outdoor_temp"
            ),
        )

    def _default_init_state_arrays(
        self,
        perturb: bool = True,
        key: chex.PRNGKey | None = None,
    ) -> tuple[jnp.ndarray, ...]:
        """Return one float32 ``(D,)`` initial array per physical state field."""
        if key is None:
            key = jax.random.PRNGKey(self.network_seed)
        keys = jax.random.split(key, len(self.physical_state_fields))
        values: list[jnp.ndarray] = []
        for field, field_key in zip(self.physical_state_fields, keys):
            initial = self.initial_state_values[field]
            if perturb:
                random_offset = jax.random.uniform(
                    field_key,
                    shape=(self.num_devices,),
                    minval=-0.5,
                    maxval=0.8,
                    dtype=jnp.float32,
                )
                initial = initial + (
                    random_offset
                    * (self.state_upper_bounds[field] - self.state_lower_bounds[field])
                    * self.state_perturb_scales[field]
                )
                initial = jnp.clip(
                    initial,
                    self.state_lower_bounds[field],
                    self.state_upper_bounds[field],
                )
            values.append(jnp.asarray(initial, dtype=jnp.float32))
        return tuple(values)

    @partial(jax.jit, static_argnums=(0,))
    def reset(
        self,
        key: chex.PRNGKey,
        episode_step: EpisodeStep,
        init_state_arrays: tuple[chex.Array, ...] | None = None,
    ) -> tuple[dict[str, chex.Array], Any]:
        """Build one initial state from compact current-step profiles."""
        user_state_key, init_state_key = jax.random.split(key)
        if init_state_arrays is None:
            init_state_arrays = self._default_init_state_arrays(key=init_state_key)
        if len(init_state_arrays) != len(self.physical_state_fields):
            raise ValueError(
                f"init_state_arrays must contain {len(self.physical_state_fields)} "
                f"arrays in field order {self.physical_state_fields}."
            )
        physical_state = dict(zip(self.physical_state_fields, init_state_arrays))
        exogenous = self._global_exogenous_from_episode_step(episode_step)
        state = self._build_state(
            t=0,
            step_count=0,
            soc=physical_state["soc"],
            indoor_temp=physical_state["indoor_temp"],
            gen_p=physical_state["gen_p_prev"],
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
            user_state=(),
        )
        user_state = self.environment_definition.init_user_state(
            self, user_state_key, state
        )
        self._tree_signature(user_state, "initial user_state")
        state = state.replace(user_state=user_state)
        voltage = jnp.ones((self.num_devices,), dtype=jnp.float32)
        return self.get_obs(state, voltage), state

    @partial(jax.jit, static_argnums=(0,))
    def step(
        self,
        key: chex.PRNGKey,
        state: Any,
        actions: dict[str, chex.Array],
        next_episode_step: EpisodeStep,
    ):
        """Execute one fixed-episode transition without automatic reset."""
        return self.step_env(key, state, actions, next_episode_step)

    def get_obs(
        self,
        state: State,
        voltage_obs: chex.Array,
    ) -> dict[str, chex.Array]:
        """Apply and validate the statically selected observation model."""
        observations = self.environment_definition.observation(
            self, state, voltage_obs
        )
        self._validate_observations(observations)
        return observations

    def standard_observation(
        self,
        state: State,
        voltage_obs: chex.Array,
    ) -> dict[str, chex.Array]:
        """Build eight float32 features per controllable device."""
        t_safe = jnp.minimum(state.t, self.episode_length - 1)
        remaining_steps = (
            jnp.maximum(
                jnp.asarray(1.0, dtype=jnp.float32),
                jnp.asarray(self.episode_length - t_safe, dtype=jnp.float32),
            )
            / self.episode_length
        )

        observation_positions: list[jnp.ndarray] = []
        typed_observations: list[jnp.ndarray] = []
        for plan in self.controllable_device_batch_plans:
            resource, urgency = jax.vmap(
                plan.spec.block_cls.observe,
                in_axes=(0, None, 0, None),
            )(
                plan.batched_blocks,
                state,
                plan.device_indices,
                remaining_steps,
            )
            observation_positions.append(plan.control_positions)
            typed_observations.append(
                jnp.stack(
                    [
                        jnp.ravel(jnp.asarray(resource, dtype=jnp.float32)),
                        jnp.ravel(jnp.asarray(urgency, dtype=jnp.float32)),
                    ],
                    axis=1,
                )
            )
        resource_and_urgency = jnp.zeros(
            (self.num_controllable_devices, 2), dtype=jnp.float32
        ).at[jnp.concatenate(observation_positions)].set(
            jnp.concatenate(typed_observations, axis=0)
        )

        agent_net_demand = self.mapping.sum_device_values_to_agents(
            state.demand - state.solar
        )
        agent_net_demand_norm = (
            agent_net_demand - self.net_demand_min
        ) / (self.net_demand_max - self.net_demand_min + 1e-5)
        agent_import_norm = (state.p_imp - self.import_price_min) / (
            self.import_price_max - self.import_price_min + 1e-5
        )
        agent_export_norm = (state.p_exp - self.export_price_min) / (
            self.export_price_max - self.export_price_min + 1e-5
        )
        control_indices = self.controllable_indices
        control_owners = self.mapping.controllable_to_agent
        outdoor_temp_norm = (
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
        voltage_norm = (
            jnp.asarray(voltage_obs, dtype=jnp.float32)[control_indices] - 1.0
        ) / voltage_half_band

        observations = jnp.stack(
            [
                t_norm,
                resource_and_urgency[:, 0],
                agent_net_demand_norm[control_owners],
                agent_import_norm[control_owners],
                agent_export_norm[control_owners],
                outdoor_temp_norm,
                resource_and_urgency[:, 1],
                voltage_norm,
            ],
            axis=1,
        ).astype(jnp.float32)
        grouped = self._build_agent_obs(observations)
        return {agent: grouped[idx] for idx, agent in enumerate(self.agents)}
