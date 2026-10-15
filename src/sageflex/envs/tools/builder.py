"""Host-side construction and validation for SAGEflex environments.

This module resolves Python configuration into immutable, exact-size runtime
metadata. It performs no environment transitions; repeated JAX execution lives
in :mod:`sageflex.envs.tools.env_base`.
"""

from __future__ import annotations

import math
from typing import Any

import chex
import jax
import jax.numpy as jnp
import numpy as np

from ...data.profile_manifest import require_matching_profile_interval
from ...data.profile_source import flatten_config_devices
from ...data.profile_schema import require_non_empty_string
from ...data.providers import BaseEpisodeProvider
from ...jaxmarl_util.spaces import Box, Discrete, MultiDiscrete, Space
from ...utils.time import resolve_regular_horizon
from ..device_catalog import (
    AgentSpec,
    ConstraintSpec,
    DeviceSpec,
    build_profile_requirements,
)
from ..env_blocks import ConstraintNumericBounds, DeviceNumericBounds
from .layout import AgentDeviceLayout, AgentDeviceMapping, DeviceBatchPlan
from ..networks.api import NetworkBlock, NetworkNumericBounds
from .network_validation import (
    require_non_negative_integer,
    require_positive_integer,
)
from .numerics import (
    float32_ceiling as _float32_ceiling,
    float32_division_upper_bound as _float32_division_upper_bound,
    float32_reduction_upper_bound as _float32_reduction_bound,
)
from ..types import (
    ArraySpec,
    BlockBatchSignature,
    BlockLeafSignature,
    DeviceActionSignature,
)


STANDARD_PHYSICAL_STATE_FIELDS = ("soc", "indoor_temp", "previous_generator_power")


def _normalisation_denominator(
    minimum: chex.Array,
    maximum: chex.Array,
    name: str,
) -> np.ndarray:
    """Build the exact finite float32 denominator used by observations."""
    minimum_f32 = np.asarray(minimum, dtype=np.float32)
    maximum_f32 = np.asarray(maximum, dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        value_range = np.subtract(
            maximum_f32,
            minimum_f32,
            dtype=np.float32,
        )
        denominator = np.add(
            value_range,
            np.float32(1.0e-5),
            dtype=np.float32,
        )
    if np.any(~np.isfinite(denominator)) or np.any(
        denominator < np.finfo(np.float32).tiny
    ):
        raise ValueError(
            f"Normalization denominator for {name} must remain a normal "
            "positive float32 value."
        )
    return denominator


def _validate_normalised_interval(
    input_abs_bound: np.ndarray,
    minimum: chex.Array,
    denominator: chex.Array,
    name: str,
) -> None:
    """Require both endpoints of a bounded signal to normalize finitely."""
    bound = np.asarray(input_abs_bound)
    minimum_f32 = np.asarray(minimum)
    denominator_f32 = np.asarray(denominator)
    if (
        bound.dtype != np.float32
        or minimum_f32.dtype != np.float32
        or denominator_f32.dtype != np.float32
        or bound.shape != minimum_f32.shape
        or bound.shape != denominator_f32.shape
        or np.any(~np.isfinite(bound))
        or np.any(bound < 0.0)
    ):
        raise TypeError(f"{name} normalization bounds must be exact float32 vectors.")
    with np.errstate(over="ignore", invalid="ignore"):
        lower_numerator = np.subtract(
            -bound,
            minimum_f32,
            dtype=np.float32,
        )
        upper_numerator = np.subtract(
            bound,
            minimum_f32,
            dtype=np.float32,
        )
    if np.any(~np.isfinite(lower_numerator)) or np.any(
        ~np.isfinite(upper_numerator)
    ):
        raise ValueError(
            f"Reachable {name} observation normalization must remain finite "
            "in float32."
        )
    for index, (bound_value, minimum_value, denominator_value) in enumerate(
        zip(bound, minimum_f32, denominator_f32, strict=True)
    ):
        numerator_bound = _float32_reduction_bound(
            np.asarray(
                [abs(bound_value), abs(minimum_value)],
                dtype=np.float32,
            ),
            f"Maximum {name} normalization numerator at row {index}",
        )
        try:
            _float32_division_upper_bound(
                float(numerator_bound),
                float(denominator_value),
                f"Reachable {name} observation normalization",
            )
        except ValueError as exc:
            raise ValueError(
                f"Reachable {name} observation normalization must remain "
                "finite in float32."
            ) from exc


def _owner_reduction_bounds(
    values: np.ndarray,
    owners: np.ndarray,
    num_agents: int,
    name: str,
) -> np.ndarray:
    """Return float32 ``(A,)`` arbitrary-order sum bounds by owner row."""
    return np.asarray(
        [
            _float32_reduction_bound(
                values[owners == agent_index],
                f"{name} for agent {agent_index}",
            )
            for agent_index in range(num_agents)
        ],
        dtype=np.float32,
    )


class EnvironmentBuilder:
    """Resolve one validated Python experiment into static runtime metadata."""

    @staticmethod
    def _validate_data_split(data_split: object) -> str:
        """Require the exact split semantics used by direct and factory builds."""
        if type(data_split) is not str or data_split not in {"train", "test"}:
            raise ValueError("data_split must be exactly 'train' or 'test'.")
        return data_split

    @staticmethod
    def _validate_horizon(
        hours: object,
        dt: object,
    ) -> tuple[float, float, int]:
        """Require a positive horizon containing an exact integer step count."""
        return resolve_regular_horizon(hours, dt)

    def _resolve_environment_parameters(self, environment_parameters: Any, network_name: str) -> Any:
        """Resolve construction parameters needed before device batching."""
        del network_name
        return environment_parameters

    def __init__(
        self,
        agent_configs: list[dict[str, Any]] | None = None,
        hours: int = 24,
        dt: float = 0.25,
        data_split: str = "train",
        network_seed: int = 42,
        network_name: str = "ieee13",
        environment_parameters: Any = None,
        action_type: str = "continuous",
        discrete_action_bins: int = 5,
        episode_provider: BaseEpisodeProvider | None = None,
        network: NetworkBlock | None = None,
    ):
        if agent_configs is None:
            raise ValueError(
                f"{type(self).__name__} requires explicit `agent_configs`. Use "
                "a Python config file such as conf/hems/ippo.py."
            )
        if episode_provider is None:
            raise ValueError(
                f"{type(self).__name__} requires an episode_provider built from "
                "the same agent_configs."
            )
        if environment_parameters is None:
            raise ValueError(
                f"{type(self).__name__} requires explicit `environment_parameters`."
            )

        hours, dt, episode_length = self._validate_horizon(hours, dt)
        network_seed = require_non_negative_integer(network_seed, "network_seed")
        network_name = require_non_empty_string(network_name, "network_name")
        action_type = require_non_empty_string(action_type, "action_type")
        data_split = self._validate_data_split(data_split)
        device_specs = self.device_specs
        agent_spec = self.agent_spec
        if device_specs is None or agent_spec is None:
            raise TypeError(
                f"{type(self).__name__} must declare class-level agent_spec "
                "and device_specs. GridEnv provides the built-in catalogue."
            )
        self.device_specs = device_specs
        self.agent_spec = agent_spec
        layout = self._build_agent_device_layout(
            agent_configs,
            action_type,
            discrete_action_bins,
            device_specs,
        )
        self._validate_provider_structure(
            episode_provider,
            layout.agent_configs,
            device_specs,
            agent_spec,
        )
        self.profile_seed = network_seed
        self._install_agent_device_layout(layout)

        self.environment_parameters = self._resolve_environment_parameters(environment_parameters, network_name)
        self.dt = dt
        self.data_split = data_split
        self.hours = hours
        self.episode_length = episode_length
        # float32 scalar. Precompute once so every observation avoids CUDA's
        # approximate division and shares the same horizon normalization.
        self.inverse_episode_length = jnp.asarray(
            np.float32(1.0) / np.float32(episode_length),
            dtype=jnp.float32,
        )
        self.network_seed = network_seed
        self.network_name = network_name
        self.action_type = action_type
        self.episode_provider = episode_provider
        self._protocol_specs: tuple[
            dict[str, ArraySpec],
            Any,
            Any,
        ] | None = None

        self._configure_device_catalog()

        self.num_devices = len(self.device_configs)
        provider_num_devices = require_positive_integer(
            episode_provider.num_devices,
            "EpisodeProvider.num_devices",
        )
        if provider_num_devices != self.num_devices:
            raise ValueError(
                f"EpisodeProvider has {episode_provider.num_devices} devices, "
                f"but the environment config has {self.num_devices}."
            )
        provider_episode_length = require_positive_integer(
            episode_provider.episode_length,
            "EpisodeProvider.episode_length",
        )
        if provider_episode_length != self.episode_length:
            raise ValueError(
                f"EpisodeProvider episode_length={episode_provider.episode_length} "
                f"does not match the environment horizon {self.episode_length}."
            )
        provider_interval_seconds = episode_provider.interval_seconds
        if provider_interval_seconds is not None:
            require_matching_profile_interval(provider_interval_seconds, self.dt)

        self._initialize_devices(self.device_configs, self.action_type)
        self._initialize_profile_statistics()
        self.build_network(
            network_name=network_name,
            network_seed=network_seed,
            hours=hours,
            dt=dt,
            environment_parameters=self.environment_parameters,
            network=network,
        )
        if not hasattr(self, "network"):
            raise RuntimeError(
                "build_network() must install one network with "
                "set_network()."
            )
        self._validate_constraint_interface()
        self._publish_grouped_interface(self._network_device_indices())

    # Catalog and grouped-agent layout are resolved once on the host.
    def _configure_device_catalog(self) -> None:
        """Validate the explicit protocol and derive immutable lookup metadata."""
        device_specs = self.device_specs
        if not isinstance(device_specs, tuple):
            raise TypeError(
                "device_specs must be an explicit tuple."
            )
        if not device_specs:
            raise ValueError(
                "device_specs must contain at least one type."
            )

        type_names = tuple(spec.type_name for spec in device_specs)
        if len(set(type_names)) != len(type_names):
            raise ValueError(
                "device_specs contains duplicate types: "
                f"{type_names}."
            )
        type_codes = tuple(spec.type_code for spec in device_specs)
        if len(set(type_codes)) != len(type_codes):
            raise ValueError(
                "device_specs contains duplicate type codes: "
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
            if not spec.controllable and spec.state_field is not None:
                raise ValueError(
                    f"Passive device {spec.type_name!r} cannot define state_field."
                )
            if not spec.controllable and spec.constraints:
                raise ValueError(
                    f"Passive device {spec.type_name!r} cannot define constraints."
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
            constraint.name: constraint_index
            for constraint_index, constraint in enumerate(self.agent_constraint_specs)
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

        raw_names = self.global_constraint_raw_names
        if not isinstance(raw_names, dict):
            raise TypeError("global_constraint_raw_names must be a dict.")
        if set(raw_names) != set(global_names):
            raise ValueError(
                "global_constraint_raw_names keys must match "
                "global_constraint_names exactly."
            )
        global_raw_names = tuple(raw_names[name] for name in global_names)
        if any(
            not isinstance(name, str) or not name for name in global_raw_names
        ):
            raise ValueError(
                "global_constraint_raw_names values must be non-empty strings."
            )
        if len(set(global_raw_names)) != len(global_raw_names):
            raise ValueError("Global raw constraint names must be unique.")

        agent_names = {
            constraint.name for constraint in self.agent_constraint_specs
        }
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
    def _build_agent_device_layout(
        agent_configs: list[dict[str, Any]],
        action_type: str,
        discrete_action_bins: int,
        device_specs: tuple[DeviceSpec, ...],
    ) -> AgentDeviceLayout:
        """Validate grouped config and produce one explicit static layout."""
        if action_type not in {"continuous", "discrete"}:
            raise ValueError(
                "action_type must be exactly 'continuous' or 'discrete', "
                f"got {action_type!r}."
            )
        if type(discrete_action_bins) is not int or discrete_action_bins < 2:
            raise ValueError(
                "discrete_action_bins must be an integer greater than or equal to 2."
            )

        specs_by_type = {spec.type_name: spec for spec in device_specs}
        if len(specs_by_type) != len(device_specs):
            raise ValueError(
                "device_specs type names must be unique."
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

        for agent_index, agent_config in enumerate(agent_configs):
            if not isinstance(agent_config, dict):
                raise TypeError(f"agent_configs[{agent_index}] must be a dict.")
            missing_agent_keys = {"agent_name", "devices"} - set(agent_config)
            if missing_agent_keys:
                raise ValueError(
                    f"agent_configs[{agent_index}] is missing required keys: "
                    f"{sorted(missing_agent_keys)}."
                )
            unknown_agent_keys = set(agent_config) - {"agent_name", "devices"}
            if unknown_agent_keys:
                raise ValueError(
                    f"agent_configs[{agent_index}] has unknown keys: "
                    f"{sorted(unknown_agent_keys)}."
                )
            agent_name = require_non_empty_string(
                agent_config.get("agent_name"),
                f"agent_configs[{agent_index}].agent_name",
            )
            if agent_name in used_agent_names:
                raise ValueError(f"Duplicate agent_name detected: {agent_name!r}.")
            used_agent_names.add(agent_name)
            agent_names.append(agent_name)

            raw_devices = agent_config.get("devices")
            if not isinstance(raw_devices, list) or not raw_devices:
                raise ValueError(
                    f"agent_configs[{agent_index}].devices must be a non-empty list."
                )

            complete_devices: list[dict[str, Any]] = []
            has_controllable_device = False
            owned_types: list[str] = []
            owned_names: list[str] = []
            for device_position, raw_device_config in enumerate(raw_devices):
                if not isinstance(raw_device_config, dict):
                    raise TypeError(
                        f"agent_configs[{agent_index}].devices[{device_position}] "
                        "must be a dict."
                    )
                device_config = dict(raw_device_config)
                context = (
                    f"agent_configs[{agent_index}].devices[{device_position}]"
                )
                device_type = require_non_empty_string(
                    device_config.get("type"), f"{context}.type"
                )
                spec = specs_by_type.get(device_type)
                if spec is None:
                    raise ValueError(
                        f"agent_configs[{agent_index}].devices[{device_position}] has "
                        f"unsupported type {device_type!r}; expected one of "
                        f"{tuple(specs_by_type)}."
                    )

                device_name = require_non_empty_string(
                    device_config.get("device_name"),
                    f"{context}.device_name",
                )
                if device_name in owned_names:
                    raise ValueError(
                        f"agent_configs[{agent_index}] has duplicate device_name "
                        f"{device_name!r}."
                    )

                device_config["type"] = device_type
                device_config["device_name"] = device_name
                device_index = len(device_configs)
                if spec.controllable:
                    device_action_type = device_config.get(
                        "action_type", action_type
                    )
                    if device_action_type != action_type:
                        raise ValueError(
                            f"agent_configs[{agent_index}].devices[{device_position}] "
                            f"action_type={device_action_type!r} must match the "
                            f"environment action_type={action_type!r}."
                        )
                    device_discrete_action_bins = device_config.get(
                        "discrete_action_bins", discrete_action_bins
                    )
                    if (
                        type(device_discrete_action_bins) is not int
                        or device_discrete_action_bins < 2
                    ):
                        raise ValueError(
                            f"agent_configs[{agent_index}].devices[{device_position}] "
                            "discrete_action_bins must be an integer greater than or "
                            "equal to 2."
                        )
                    if device_discrete_action_bins != discrete_action_bins:
                        raise ValueError(
                            f"agent_configs[{agent_index}].devices[{device_position}] "
                            f"discrete_action_bins={device_discrete_action_bins} must match the "
                            f"environment discrete_action_bins={discrete_action_bins}."
                        )
                    device_config["action_type"] = action_type
                    device_config["discrete_action_bins"] = discrete_action_bins
                    action_dim = device_config.get("action_dim", 1)
                    if (
                        type(action_dim) is not int
                        or action_dim <= 0
                        or action_dim > np.iinfo(np.int32).max
                    ):
                        raise ValueError(
                            f"agent_configs[{agent_index}].devices[{device_position}] "
                            "action_dim must be a positive integer that fits "
                            f"in int32; received {action_dim!r}."
                        )
                    device_config["action_dim"] = action_dim
                    controllable_device_indices.append(device_index)
                    has_controllable_device = True
                else:
                    action_fields = {
                        "action_type",
                        "discrete_action_bins",
                        "action_dim",
                    } & set(device_config)
                    if action_fields:
                        raise ValueError(
                            f"agent_configs[{agent_index}] passive {device_type!r} "
                            f"device must not define action fields: "
                            f"{sorted(action_fields)}."
                        )

                complete_devices.append(dict(device_config))
                device_configs.append(device_config)
                owned_types.append(device_type)
                owned_names.append(device_name)
                device_to_agent.append(agent_index)
                requested = device_config.get("net_index")
                requested_net_indices.append(
                    None
                    if requested is None
                    else require_non_negative_integer(
                        requested,
                        (
                            f"agent_configs[{agent_index}].devices[{device_position}]"
                            ".net_index"
                        ),
                    )
                )

            if not has_controllable_device:
                raise ValueError(
                    f"agent_configs[{agent_index}] must contain at least one "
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
        device_specs: tuple[DeviceSpec, ...],
        agent_spec: AgentSpec,
    ) -> None:
        """Require provider targets and passive scales to match the config."""
        agent_signature = tuple(
            agent_config["agent_name"] for agent_config in agent_configs
        )
        profile_requirements = build_profile_requirements(
            agent_configs,
            device_specs,
            agent_spec,
        )
        provider_requirements = tuple(
            group.requirement
            for group in episode_provider.profile_plan.groups
            if group.requirement.target_kind != "network"
        )
        if provider_requirements != profile_requirements:
            raise ValueError(
                "EpisodeProvider profile requirements do not match the "
                "environment agent/device specifications."
            )
        scale_by_device = {
            target.target_index: target.scale
            for requirement in profile_requirements
            if requirement.target_kind == "device"
            for target in requirement.targets
        }
        flat_devices = flatten_config_devices(agent_configs)
        device_signature = tuple(
            (
                device["agent_name"],
                device["device_name"],
                device["device_type"],
                float(
                    scale_by_device[device_index]
                    if device_index in scale_by_device
                    else 1.0
                ),
            )
            for device_index, device in enumerate(flat_devices)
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
        self.num_controllable_devices = self.mapping.num_controllable_devices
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
        self.agent_controllable_device_counts = tuple(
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
        self.action_spaces = self.define_action_spaces()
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
            self.agents[int(self.device_to_agent[device_index])]
            for device_index in range(self.num_devices)
        ]
        self.device_local_names = [
            config["device_name"] for config in self.device_configs
        ]
        self.device_display_names = [
            f"{self.device_owner_names[device_index]} | "
            f"{self.device_local_names[device_index]}"
            for device_index in range(self.num_devices)
        ]
        self.agent_constraint_names = [
            constraint.name for constraint in self.agent_constraint_specs
        ]
        # Static bool (A, K): ownership/type layout fixes applicability for the
        # lifetime of a compiled environment.
        agent_constraint_applicability = jnp.zeros(
            (self.num_agents, self.num_agent_constraints),
            dtype=jnp.bool_,
        )
        for device_index, device_type in enumerate(self.device_types_list):
            owner = int(self.device_to_agent[device_index])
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
        for agent_index, device_indices in enumerate(self.agent_device_indices):
            for device_position, device_index in enumerate(device_indices):
                self.agent_configs[agent_index]["devices"][device_position][
                    "net_index"
                ] = int(self.device_net_indices[device_index])

    def _profile_target_rows(
        self,
        spec: DeviceSpec,
        device_indices: list[int],
    ) -> jnp.ndarray:
        """Map one typed batch to its exact rows in ``State.profile_values``."""
        schema = spec.profile_schema
        if schema is None:
            return jnp.empty((0,), dtype=jnp.int32)
        profile_group = self.episode_provider.profile_plan.group(schema.group)
        row_by_device_index = {
            int(device_index): target_row
            for target_row, device_index in enumerate(profile_group.target_indices)
        }
        try:
            rows = [row_by_device_index[index] for index in device_indices]
        except KeyError as exc:
            raise ValueError(
                f"Profile group {schema.group!r} does not target configured "
                f"device index {int(exc.args[0])}."
            ) from exc
        return jnp.asarray(rows, dtype=jnp.int32)

    @staticmethod
    def _device_action_schema(
        spec: DeviceSpec,
        block: Any,
        config: dict[str, Any],
        action_type: str,
    ) -> tuple[Space, DeviceActionSignature]:
        """Validate one block's fixed action vector before JIT tracing."""
        device_name = config["device_name"]
        action_dim = config["action_dim"]
        discrete_action_bins = config["discrete_action_bins"]
        try:
            space = block.get_action_space()
        except AttributeError as exc:
            raise TypeError(
                f"Controllable device {device_name!r} ({spec.type_name}) must "
                "define get_action_space()."
            ) from exc

        if action_type == "continuous":
            if (
                not isinstance(space, Box)
                or space.shape != (action_dim,)
                or jnp.dtype(space.dtype) != jnp.float32
                or space.low != -1.0
                or space.high != 1.0
            ):
                raise TypeError(
                    f"Controllable device {device_name!r} ({spec.type_name}) "
                    "must expose a float32 Box[-1, 1] with shape "
                    f"{(action_dim,)}."
                )
            return space, ("continuous", action_dim, ())

        if isinstance(space, Discrete) and action_dim == 1:
            if int(space.n) != discrete_action_bins or jnp.dtype(space.dtype) != jnp.int32:
                raise TypeError(
                    f"Controllable device {device_name!r} ({spec.type_name}) "
                    f"must expose Discrete({discrete_action_bins}) with int32 dtype."
                )
            return space, ("discrete", 1, (discrete_action_bins,))

        if isinstance(space, MultiDiscrete) and space.shape == (action_dim,):
            category_counts = tuple(
                int(value) for value in np.asarray(space.num_categories)
            )
            if (
                jnp.dtype(space.dtype) == jnp.int32
                and category_counts == (discrete_action_bins,) * action_dim
            ):
                return space, ("discrete", action_dim, category_counts)

        raise TypeError(
            f"Controllable device {device_name!r} ({spec.type_name}) must "
            f"expose {action_dim} int32 categorical components, each with "
            f"{discrete_action_bins} bins."
        )

    # Device blocks are grouped into exact-size static JAX batches.
    def _initialize_devices(
        self,
        device_configs: list[dict[str, Any]],
        action_type: str,
    ) -> None:
        """Build devices and freeze exact-size typed execution plans."""
        capacity_scale = float(getattr(self.environment_parameters, "capacity_scale", 1.0))
        device_instances: list[Any] = []
        instances_by_type: dict[str, list[tuple[int, Any]]] = {
            spec.type_name: [] for spec in self.device_specs
        }
        device_types: list[str] = []
        controllable_indices: list[int] = []
        metadata: list[tuple[float, float, float, float]] = []
        device_local_cost_bounds: list[float] = []
        net_load_power_bounds: list[float] = []
        raw_constraint_bounds: list[np.ndarray] = []
        normalised_constraint_bounds: list[np.ndarray] = []
        controllable_action_spaces: list[Space] = []
        action_signature_by_device: dict[int, DeviceActionSignature] = {}

        for device_index, config in enumerate(device_configs):
            device_type = config["type"]
            spec = self.device_specs_by_type[device_type]
            block = spec.block_class.from_config(
                config,
                dt=self.dt,
                episode_length=self.episode_length,
                capacity_scale=capacity_scale,
                default_action_type=action_type,
            )
            device_instances.append(block)
            instances_by_type[device_type].append((device_index, block))
            device_types.append(device_type)
            if spec.controllable:
                controllable_indices.append(device_index)
                action_space, action_signature = self._device_action_schema(
                    spec,
                    block,
                    config,
                    action_type,
                )
                controllable_action_spaces.append(action_space)
                action_signature_by_device[device_index] = action_signature
            metadata.append(self._validated_device_metadata(block, device_type))
            numeric_bounds = block.numeric_bounds()
            if not isinstance(numeric_bounds, DeviceNumericBounds):
                raise TypeError(
                    f"{device_type}.numeric_bounds() must return "
                    "DeviceNumericBounds."
                )
            validated_bounds: list[float] = []
            for field_name in (
                "net_load_abs_kW",
                "local_cost_abs",
            ):
                value = np.asarray(getattr(numeric_bounds, field_name))
                if (
                    value.shape != ()
                    or value.dtype != np.float32
                ):
                    raise TypeError(
                        f"{device_type}.numeric_bounds().{field_name} must "
                        "be a float32 scalar."
                    )
                scalar = float(value)
                if (
                    not math.isfinite(scalar)
                    or scalar < 0.0
                    or scalar > np.finfo(np.float32).max
                ):
                    raise ValueError(
                        f"{device_type}.numeric_bounds().{field_name} must "
                        "be non-negative and finite in float32."
                    )
                validated_bounds.append(scalar)
            net_load_power_bounds.append(validated_bounds[0])
            device_local_cost_bounds.append(validated_bounds[1])

            expected_constraint_names = tuple(
                constraint.name for constraint in spec.constraints
            )
            if not isinstance(numeric_bounds.constraints, tuple) or any(
                not isinstance(bound, ConstraintNumericBounds)
                for bound in numeric_bounds.constraints
            ):
                raise TypeError(
                    f"{device_type}.numeric_bounds().constraints must be a "
                    "tuple of ConstraintNumericBounds values."
                )
            received_constraint_names = tuple(
                bound.name for bound in numeric_bounds.constraints
            )
            if received_constraint_names != expected_constraint_names:
                raise ValueError(
                    f"{device_type}.numeric_bounds().constraints must match "
                    f"DeviceSpec order {expected_constraint_names}; received "
                    f"{received_constraint_names}."
                )
            raw_row = np.zeros(
                (self.num_agent_constraints,), dtype=np.float32
            )
            normalised_row = np.zeros(
                (self.num_agent_constraints,), dtype=np.float32
            )
            for bound in numeric_bounds.constraints:
                for field_name, row in (
                    ("raw_violation_max", raw_row),
                    ("normalised_violation_max", normalised_row),
                ):
                    value = np.asarray(getattr(bound, field_name))
                    if value.shape != () or value.dtype != np.float32:
                        raise TypeError(
                            f"{device_type}.numeric_bounds().constraints"
                            f"[{bound.name!r}].{field_name} must be a float32 "
                            "scalar."
                        )
                    scalar = float(value)
                    if not math.isfinite(scalar) or scalar < 0.0:
                        raise ValueError(
                            f"{device_type}.numeric_bounds().constraints"
                            f"[{bound.name!r}].{field_name} must be finite and "
                            "non-negative."
                        )
                    row[self.constraint_index[bound.name]] = value
            raw_constraint_bounds.append(raw_row)
            normalised_constraint_bounds.append(normalised_row)

        discovered_controllable_indices = tuple(controllable_indices)
        if discovered_controllable_indices != self.controllable_indices_list:
            raise ValueError(
                "Device blocks produced controllable device order "
                f"{discovered_controllable_indices}, but AgentDeviceMapping "
                f"requires {self.controllable_indices_list}."
            )
        self.all_device_instances = tuple(device_instances)
        self.controllable_action_spaces = tuple(controllable_action_spaces)
        self.controllable_action_dims = tuple(
            action_signature_by_device[device_index][1]
            for device_index in self.controllable_indices_list
        )
        self.agent_action_dims = tuple(
            sum(
                self.controllable_action_dims[int(position)]
                for position in positions.tolist()
            )
            for positions in self.mapping.agent_controllable_positions
        )
        action_offsets_wide = np.concatenate(
            (
                np.asarray([0], dtype=np.int64),
                np.cumsum(
                    np.asarray(self.controllable_action_dims, dtype=np.int64),
                    dtype=np.int64,
                ),
            )
        )
        if action_offsets_wide[-1] > np.iinfo(np.int32).max:
            raise ValueError(
                "The total number of controllable action components must fit "
                "in int32."
            )
        action_offsets = action_offsets_wide.astype(np.int32)
        self.controllable_action_offsets = tuple(
            int(value) for value in action_offsets
        )
        self.num_action_components = int(action_offsets[-1])
        component_owners = np.repeat(
            np.asarray(self.mapping.controllable_to_agent, dtype=np.int32),
            np.asarray(self.controllable_action_dims, dtype=np.int32),
        )
        self.action_component_to_agent = jnp.asarray(
            component_owners,
            dtype=jnp.int32,
        )
        self.device_types_list = device_types
        self.device_local_cost_bounds = np.asarray(
            device_local_cost_bounds, dtype=np.float32
        )
        self.net_load_power_bounds = np.asarray(
            net_load_power_bounds, dtype=np.float32
        )
        self.device_raw_constraint_bounds = np.stack(
            raw_constraint_bounds, axis=0
        ).astype(np.float32, copy=False)
        self.device_normalised_constraint_bounds = np.stack(
            normalised_constraint_bounds, axis=0
        ).astype(np.float32, copy=False)
        self.device_q_over_p_bounds = np.asarray(
            [
                self.device_specs_by_type[device_type].q_over_p
                for device_type in device_types
            ],
            dtype=np.float32,
        )
        metadata_array = jnp.asarray(metadata, dtype=jnp.float32)
        self.max_power_list = metadata_array[:, 0]
        self.capacity_list = metadata_array[:, 1]
        self.hp_setpoint_list = metadata_array[:, 2]
        self.hp_deadband_list = metadata_array[:, 3]
        controllable_max_power = np.asarray(
            [
                metadata[device_index][0]
                for device_index in self.controllable_indices_list
            ],
            dtype=np.float64,
        )
        mean_power_scale = max(float(np.mean(controllable_max_power)), 1.0e-6)
        if (
            not math.isfinite(mean_power_scale)
            or mean_power_scale < np.finfo(np.float32).tiny
            or mean_power_scale > np.finfo(np.float32).max
        ):
            raise ValueError(
                "Mean controllable-device power must remain a normal finite "
                "float32 value."
            )
        self.mean_power_scale = jnp.asarray(
            mean_power_scale, dtype=jnp.float32
        )
        self.device_indices_by_type = {
            spec.type_name: jnp.asarray(
                [device_index for device_index, _ in instances_by_type[spec.type_name]],
                dtype=jnp.int32,
            )
            for spec in self.device_specs
        }
        self.device_type_counts = {
            device_type: int(indices.shape[0])
            for device_type, indices in self.device_indices_by_type.items()
        }

        self._build_device_batch_plans(instances_by_type, action_signature_by_device)
        self._cache_initial_state_metadata()

    @staticmethod
    def _validated_device_metadata(
        block: Any, device_type: str,
    ) -> tuple[float, ...]:
        """Read the block's four metadata scalars and check float32 finiteness."""
        block_metadata = block.metadata_values()
        if not isinstance(block_metadata, tuple) or len(block_metadata) != 4:
            raise ValueError(
                f"{device_type}.metadata_values() must return exactly four "
                "numeric scalars."
            )
        metadata_values: list[float] = []
        for value in block_metadata:
            array = jnp.asarray(value)
            if array.shape != () or array.dtype == jnp.bool_:
                raise ValueError(
                    f"{device_type}.metadata_values() must return exactly "
                    "four numeric scalars."
                )
            scalar = float(jnp.asarray(array, dtype=jnp.float32))
            if not math.isfinite(scalar):
                raise ValueError(
                    f"{device_type}.metadata_values() must remain finite "
                    "in float32."
                )
            metadata_values.append(scalar)
        return tuple(metadata_values)

    def _build_device_batch_plans(
        self,
        instances_by_type: dict[str, list[tuple[int, Any]]],
        action_signature_by_device: dict[int, DeviceActionSignature],
    ) -> None:
        """Group compatible blocks without padding physical state or actions."""
        plans: list[DeviceBatchPlan] = []
        for spec in self.device_specs:
            typed_instances = instances_by_type[spec.type_name]
            if not typed_instances:
                continue
            if not spec.controllable:
                typed_device_indices = [
                    device_index for device_index, _ in typed_instances
                ]
                indices = jnp.asarray(typed_device_indices, dtype=jnp.int32)
                plans.append(
                    DeviceBatchPlan(
                        spec=spec,
                        batched_blocks=tuple(
                            block for _, block in typed_instances
                        ),
                        device_indices=indices,
                        control_positions=jnp.empty((0,), dtype=jnp.int32),
                        action_positions=jnp.empty(
                            (len(typed_device_indices), 0),
                            dtype=jnp.int32,
                        ),
                        profile_target_rows=self._profile_target_rows(
                            spec,
                            typed_device_indices,
                        ),
                    )
                )
                continue

            # Flax static fields are PyTreeDef metadata. Split variants instead
            # of padding or rejecting valid heterogeneous execution settings.
            variant_groups: list[
                tuple[BlockBatchSignature, list[tuple[int, Any]]]
            ] = []
            for typed_device in typed_instances:
                signature = self._controllable_block_signature(
                    spec,
                    typed_device[1],
                    action_signature_by_device[typed_device[0]],
                )
                for existing_signature, group in variant_groups:
                    if signature == existing_signature:
                        group.append(typed_device)
                        break
                else:
                    variant_groups.append((signature, [typed_device]))

            for _, group in variant_groups:
                typed_device_indices = [device_index for device_index, _ in group]
                indices = jnp.asarray(typed_device_indices, dtype=jnp.int32)
                positions = jnp.asarray(
                    self.mapping.device_to_controllable_position[indices],
                    dtype=jnp.int32,
                )
                action_dim = action_signature_by_device[
                    typed_device_indices[0]
                ][1]
                action_positions = jnp.asarray(
                    np.stack(
                        [
                            np.arange(
                                self.controllable_action_offsets[
                                    int(position)
                                ],
                                self.controllable_action_offsets[
                                    int(position)
                                ]
                                + action_dim,
                                dtype=np.int32,
                            )
                            for position in np.asarray(positions)
                        ],
                        axis=0,
                    ),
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
                        action_positions=action_positions,
                        profile_target_rows=self._profile_target_rows(
                            spec,
                            typed_device_indices,
                        ),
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
        # controllable type in the selected environment logic.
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

    @staticmethod
    def _controllable_block_signature(
        spec: DeviceSpec,
        block: Any,
        action_signature: DeviceActionSignature,
    ) -> BlockBatchSignature:
        """Return the exact PyTree and dynamic-leaf contract for batching."""
        leaves, tree_def = jax.tree_util.tree_flatten(block)
        if jax.tree_util.treedef_is_leaf(tree_def):
            raise TypeError(
                f"Controllable block {spec.type_name!r} must be a registered "
                "JAX PyTree, for example a flax.struct.dataclass."
            )
        if not leaves:
            raise TypeError(
                f"Controllable block {spec.type_name!r} must contain at least "
                "one dynamic array leaf for batched execution."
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
        return tree_def, tuple(leaf_signature), action_signature

    def _cache_initial_state_metadata(self) -> None:
        """Build float32 ``(D,)`` initial values and bounds from block hooks."""
        initial = {
            field: jnp.zeros((self.num_devices,), dtype=jnp.float32)
            for field in self.physical_state_fields
        }
        lower = {field: values for field, values in initial.items()}
        upper = {field: values for field, values in initial.items()}
        perturbation_span = {field: values for field, values in initial.items()}

        for plan in self.controllable_device_batch_plans:
            field = plan.spec.state_field
            if field is None:
                raise ValueError(
                    f"Controllable device {plan.spec.type_name!r} has no state field."
                )
            values = jax.vmap(
                plan.spec.block_class.initial_state_bounds, in_axes=(0,)
            )(plan.batched_blocks)
            batch_size = int(plan.device_indices.shape[0])
            if not isinstance(values, tuple) or len(values) != 4:
                raise ValueError(
                    f"{plan.spec.type_name}.initial_state_bounds() must return "
                    "four float32 scalars per device."
                )
            names = ("initial", "lower", "upper", "perturb_scale")
            for name, value in zip(names, values):
                self._require_float32_batch(
                    value,
                    f"{plan.spec.type_name}.initial_state_bounds {name}",
                    batch_size,
                )
                if not bool(jnp.all(jnp.isfinite(value))):
                    raise ValueError(
                        f"{plan.spec.type_name}.initial_state_bounds {name} "
                        "must be finite."
                    )
            if not bool(jnp.all(values[1] <= values[0])) or not bool(
                jnp.all(values[0] <= values[2])
            ):
                raise ValueError(
                    f"{plan.spec.type_name}.initial_state_bounds must satisfy "
                    "lower <= initial <= upper."
                )
            if not bool(jnp.all(values[3] >= 0.0)):
                raise ValueError(
                    f"{plan.spec.type_name}.initial_state_bounds perturb_scale "
                    "must be non-negative."
                )
            initial_host = np.asarray(values[0], dtype=np.float32)
            lower_host = np.asarray(values[1], dtype=np.float32)
            upper_host = np.asarray(values[2], dtype=np.float32)
            scale_host = np.asarray(values[3], dtype=np.float32)
            with np.errstate(over="ignore", invalid="ignore"):
                state_span = np.subtract(
                    upper_host,
                    lower_host,
                    dtype=np.float32,
                )
                scaled_span = np.multiply(
                    state_span,
                    scale_host,
                    dtype=np.float32,
                )
                minimum_candidate = np.subtract(
                    initial_host,
                    np.float32(0.5) * scaled_span,
                    dtype=np.float32,
                )
                maximum_candidate = np.add(
                    initial_host,
                    np.float32(0.8) * scaled_span,
                    dtype=np.float32,
                )
            if not all(
                np.all(np.isfinite(candidate))
                for candidate in (
                    state_span,
                    scaled_span,
                    minimum_candidate,
                    maximum_candidate,
                )
            ):
                raise ValueError(
                    f"{plan.spec.type_name}.initial_state_bounds perturbation "
                    "arithmetic must remain finite in float32."
                )
            initial[field] = initial[field].at[plan.device_indices].set(values[0])
            lower[field] = lower[field].at[plan.device_indices].set(values[1])
            upper[field] = upper[field].at[plan.device_indices].set(values[2])
            perturbation_span[field] = perturbation_span[field].at[
                plan.device_indices
            ].set(jnp.asarray(scaled_span, dtype=jnp.float32))

        self.initial_state_values = initial
        self.state_lower_bounds = lower
        self.state_upper_bounds = upper
        # Each value is float32 (D,) and already includes ``(upper-lower)``.
        self.state_perturbation_spans = perturbation_span

    # A concrete RL problem sets its selected physics before any JIT trace.
    def set_network(self, network: NetworkBlock) -> None:
        """Set and validate the network built by ``build_network``."""
        network_requirements = getattr(network, "profile_requirements", None)
        if not isinstance(network_requirements, tuple):
            raise TypeError(
                "NetworkBlock.profile_requirements must be an explicit tuple."
            )
        provider_requirements = tuple(
            group.requirement
            for group in self.episode_provider.profile_plan.groups
            if group.requirement.target_kind == "network"
        )
        if provider_requirements != network_requirements:
            raise ValueError(
                "EpisodeProvider network profile requirements do not match "
                "the installed NetworkBlock."
            )
        self.network = network
        self._validate_network_numeric_bounds()

    def _validate_network_numeric_bounds(self) -> None:
        """Reject configurations outside the network's finite input domain."""
        if not hasattr(self.network, "injection_component_abs_limit"):
            raise TypeError(
                "NetworkBlock must define injection_component_abs_limit as "
                "a positive float32 scalar."
            )
        limit = np.asarray(self.network.injection_component_abs_limit)
        if (
            limit.shape != ()
            or limit.dtype != np.float32
            or not np.isfinite(limit)
            or limit <= 0.0
        ):
            raise TypeError(
                "NetworkBlock.injection_component_abs_limit must be a "
                "positive finite float32 scalar."
            )
        invalid = np.flatnonzero(
            (self.agent_net_load_abs_bounds > limit)
            | (self.agent_q_abs_bounds > limit)
        )
        if invalid.size:
            names = tuple(self.agents[int(index)] for index in invalid)
            raise ValueError(
                "Maximum meter P/Q injection exceeds the network block's "
                f"finite input limit for agents={names}."
            )
        if (
            self.network_net_load_abs_bound > limit
            or self.network_q_abs_bound > limit
        ):
            raise ValueError(
                "Maximum aggregate P/Q injection exceeds the network "
                "network's finite input limit."
            )
        if not hasattr(self.network, "numeric_bounds"):
            raise TypeError(
                "NetworkBlock must implement numeric_bounds() for successful "
                "substation P/Q outputs."
            )
        bounds = self.network.numeric_bounds(
            np.float32(self.network_net_load_abs_bound),
            np.float32(self.network_q_abs_bound),
        )
        if not isinstance(bounds, NetworkNumericBounds):
            raise TypeError(
                "NetworkBlock.numeric_bounds() must return "
                "NetworkNumericBounds."
            )
        for name, value in (
            ("substation_p_abs_kW", bounds.substation_p_abs_kW),
            ("substation_q_abs_kVAr", bounds.substation_q_abs_kVAr),
            ("voltage_abs_pu", bounds.voltage_abs_pu),
            ("line_current_abs_A", bounds.line_current_abs_A),
            ("line_flow_abs_MVA", bounds.line_flow_abs_MVA),
        ):
            array = np.asarray(value)
            if (
                array.shape != ()
                or array.dtype != np.float32
                or not np.isfinite(array)
                or array < 0.0
            ):
                raise TypeError(
                    f"NetworkNumericBounds.{name} must be an exact finite "
                    "non-negative np.float32 scalar."
                )
        self.network_numeric_bounds = bounds

    # Training-split statistics and finite numeric bounds become static fields.
    def _initialize_profile_statistics(self) -> None:
        """Load training statistics, normalize observations, then check bounds."""
        self._load_training_profile_statistics()
        self._initialize_observation_normalisation()
        self._validate_runtime_numeric_bounds()

    def _load_training_profile_statistics(self) -> None:
        """Use training data for normalization, including test environments."""
        episode_split = "train" if self.data_split == "train" else "test"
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
            statistics["outdoor_temp_min"],
            "outdoor_temp_min",
            self.device_type_counts.get("heat_pump", 0),
        )
        self.outdoor_temp_max = self._require_vector(
            statistics["outdoor_temp_max"],
            "outdoor_temp_max",
            self.device_type_counts.get("heat_pump", 0),
        )

    def _initialize_observation_normalisation(self) -> None:
        """Create finite float32 denominators from the training ranges."""
        denominators: dict[str, np.ndarray] = {}
        for minimum, maximum, name in (
            (self.import_price_min, self.import_price_max, "import_price"),
            (self.export_price_min, self.export_price_max, "export_price"),
            (self.net_demand_min, self.net_demand_max, "net_demand"),
            (self.outdoor_temp_min, self.outdoor_temp_max, "outdoor_temp"),
        ):
            if bool(jnp.any(minimum > maximum)):
                raise ValueError(
                    f"Normalization minima must not exceed maxima for {name}."
                )
            denominators[name] = _normalisation_denominator(
                minimum,
                maximum,
                name,
            )
        self.import_price_normalisation = jnp.asarray(
            denominators["import_price"], dtype=jnp.float32
        )
        self.export_price_normalisation = jnp.asarray(
            denominators["export_price"], dtype=jnp.float32
        )
        self.net_demand_normalisation = jnp.asarray(
            denominators["net_demand"], dtype=jnp.float32
        )
        self.outdoor_temp_normalisation = jnp.asarray(
            denominators["outdoor_temp"], dtype=jnp.float32
        )

    def _validate_runtime_numeric_bounds(self) -> None:
        """Check reachable observations, power, constraints, costs and rewards."""
        passive_maximum = self._require_vector(
            self.episode_provider.passive_net_max_abs_by_agent,
            "passive_net_max_abs_by_agent",
            self.num_agents,
        )
        tariff_maximum = self._require_vector(
            self.episode_provider.tariff_max_abs_by_agent,
            "tariff_max_abs_by_agent",
            self.num_agents,
        )
        passive_maximum_np = np.asarray(passive_maximum, dtype=np.float32)
        tariff_maximum_np = np.asarray(tariff_maximum, dtype=np.float32)
        for values, name in (
            (passive_maximum_np, "passive_net_max_abs_by_agent"),
            (tariff_maximum_np, "tariff_max_abs_by_agent"),
        ):
            if np.any(values < 0.0):
                raise ValueError(f"{name} must be non-negative.")

        owners = np.asarray(self.device_to_agent, dtype=np.int32)
        # Runtime uses one device-to-owner scatter. Bound every passive and
        # controllable row separately so cancellation cannot hide overflow.
        device_net_load_maximum = _owner_reduction_bounds(
            self.net_load_power_bounds,
            owners,
            self.num_agents,
            "Maximum reachable agent net load",
        )
        controllable_mask = np.asarray(
            [
                self.device_specs_by_type[device_type].controllable
                for device_type in self.device_types_list
            ],
            dtype=np.bool_,
        )
        controllable_net_load_maximum = _owner_reduction_bounds(
            self.net_load_power_bounds[controllable_mask],
            owners[controllable_mask],
            self.num_agents,
            "Maximum controllable agent net load",
        )
        provider_net_load_maximum = np.asarray(
            [
                _float32_reduction_bound(
                    np.asarray(
                        [
                            passive_maximum_np[agent_index],
                            controllable_net_load_maximum[agent_index],
                        ],
                        dtype=np.float32,
                    ),
                    f"Maximum provider-backed net load for agent {agent_index}",
                )
                for agent_index in range(self.num_agents)
            ],
            dtype=np.float32,
        )
        reachable_net_load = np.maximum(
            device_net_load_maximum,
            provider_net_load_maximum,
        ).astype(np.float32)
        self._validate_observation_bounds(passive_maximum_np, tariff_maximum_np)
        local_cost_maximum = _owner_reduction_bounds(
            self.device_local_cost_bounds,
            owners,
            self.num_agents,
            "Maximum aggregated device-local cost",
        )

        self._initialize_agent_constraint_bounds(owners)

        self._initialize_network_power_bounds(reachable_net_load, owners)

        self._validate_cost_and_reward_bounds(
            reachable_net_load, tariff_maximum_np, local_cost_maximum
        )

    def _validate_observation_bounds(
        self,
        passive_maximum_np: np.ndarray,
        tariff_maximum_np: np.ndarray,
    ) -> None:
        """Check observation scaling over the declared profile domain."""
        _validate_normalised_interval(
            passive_maximum_np,
            self.net_demand_min,
            self.net_demand_normalisation,
            "net_demand",
        )
        for minimum, denominator, name in (
            (
                self.import_price_min,
                self.import_price_normalisation,
                "import_price",
            ),
            (
                self.export_price_min,
                self.export_price_normalisation,
                "export_price",
            ),
        ):
            _validate_normalised_interval(
                tariff_maximum_np,
                minimum,
                denominator,
                name,
            )
        num_heat_pumps = self.device_type_counts.get("heat_pump", 0)
        if num_heat_pumps:
            schema = self.device_specs_by_type["heat_pump"].profile_schema
            if schema is None:
                raise ValueError(
                    "Standard heat-pump observation requires a profile schema."
                )
            outdoor_signal = next(
                (
                    signal
                    for signal in schema.signals
                    if signal.name == "outdoor_temp"
                ),
                None,
            )
            if (
                outdoor_signal is None
                or outdoor_signal.minimum is None
                or outdoor_signal.maximum is None
            ):
                raise ValueError(
                    "Standard heat-pump observation requires finite outdoor_temp "
                    "schema bounds."
                )
            outdoor_bound = np.full(
                (num_heat_pumps,),
                max(
                    abs(float(outdoor_signal.minimum)),
                    abs(float(outdoor_signal.maximum)),
                ),
                dtype=np.float32,
            )
            _validate_normalised_interval(
                outdoor_bound,
                self.outdoor_temp_min,
                self.outdoor_temp_normalisation,
                "outdoor_temp",
            )

    def _initialize_agent_constraint_bounds(
        self,
        owners: np.ndarray,
    ) -> None:
        """Bound each device-to-agent constraint reduction."""
        raw_constraint_maximum = np.zeros(
            (self.num_agents, self.num_agent_constraints), dtype=np.float32
        )
        normalised_constraint_maximum = np.zeros_like(
            raw_constraint_maximum
        )
        for constraint_index, constraint in enumerate(
            self.agent_constraint_specs
        ):
            raw_constraint_maximum[:, constraint_index] = (
                _owner_reduction_bounds(
                    self.device_raw_constraint_bounds[:, constraint_index],
                    owners,
                    self.num_agents,
                    f"Maximum raw {constraint.name!r} violation",
                )
            )
            normalised_constraint_maximum[:, constraint_index] = (
                _owner_reduction_bounds(
                    self.device_normalised_constraint_bounds[
                        :, constraint_index
                    ],
                    owners,
                    self.num_agents,
                    f"Maximum normalised {constraint.name!r} violation",
                )
            )
        self.raw_agent_constraint_violation_bounds = raw_constraint_maximum
        self.normalised_agent_constraint_violation_bounds = (
            normalised_constraint_maximum
        )

    def _initialize_network_power_bounds(
        self,
        reachable_net_load: np.ndarray,
        owners: np.ndarray,
    ) -> None:
        """Bound agent injections and their network-wide sums."""
        try:
            device_q_maximum = np.asarray(
                [
                    _float32_ceiling(
                        abs(float(q_over_p)) * float(net_load),
                        f"Maximum reactive-power contribution for device {index}",
                    )
                    for index, (q_over_p, net_load) in enumerate(
                        zip(
                            self.device_q_over_p_bounds,
                            self.net_load_power_bounds,
                            strict=True,
                        )
                    )
                ],
                dtype=np.float32,
            )
        except ValueError as exc:
            raise ValueError(
                "Maximum per-device reactive-power contribution must remain "
                "finite in float32."
            ) from exc
        agent_q_maximum = _owner_reduction_bounds(
            device_q_maximum,
            owners,
            self.num_agents,
            "Maximum reachable agent reactive power",
        )
        network_wide_net_load = _float32_reduction_bound(
            reachable_net_load,
            "Maximum network-wide net load",
        )
        network_wide_q = _float32_reduction_bound(
            agent_q_maximum,
            "Maximum network-wide reactive power",
        )
        self.agent_net_load_abs_bounds = reachable_net_load
        self.agent_q_abs_bounds = agent_q_maximum
        self.network_net_load_abs_bound = network_wide_net_load
        self.network_q_abs_bound = network_wide_q

    def _validate_cost_and_reward_bounds(
        self,
        reachable_net_load: np.ndarray,
        tariff_maximum_np: np.ndarray,
        local_cost_maximum: np.ndarray,
    ) -> None:
        """Check cost and reward bounds in runtime arithmetic order."""
        # Mirror `_aggregate_agent_metrics` exactly: float32 net load is first
        # multiplied by tariff, then by dt, before local cost is added.
        reachable_net_load_f32 = np.asarray(
            reachable_net_load, dtype=np.float32
        )
        tariff_maximum_f32 = tariff_maximum_np
        local_cost_maximum_f32 = np.asarray(
            local_cost_maximum, dtype=np.float32
        )
        runtime_dt = np.float32(self.dt)
        try:
            priced_power_bound = np.asarray(
                [
                    _float32_ceiling(
                        float(power) * float(tariff),
                        f"Maximum priced power for agent {agent_index}",
                    )
                    for agent_index, (power, tariff) in enumerate(
                        zip(
                            reachable_net_load_f32,
                            tariff_maximum_f32,
                            strict=True,
                        )
                    )
                ],
                dtype=np.float32,
            )
            energy_cost_bound = np.asarray(
                [
                    _float32_ceiling(
                        float(priced_power) * float(runtime_dt),
                        f"Maximum energy cost for agent {agent_index}",
                    )
                    for agent_index, priced_power in enumerate(
                        priced_power_bound
                    )
                ],
                dtype=np.float32,
            )
            cost_bound = np.asarray(
                [
                    _float32_reduction_bound(
                        np.asarray([local, energy], dtype=np.float32),
                        f"Maximum total cost for agent {agent_index}",
                    )
                    for agent_index, (local, energy) in enumerate(
                        zip(
                            local_cost_maximum_f32,
                            energy_cost_bound,
                            strict=True,
                        )
                    )
                ],
                dtype=np.float32,
            )
        except ValueError as exc:
            raise ValueError(
                "Maximum device-local plus energy cost must remain finite "
                "in float32."
            ) from exc
        mean_power_scale = np.float32(np.asarray(self.mean_power_scale))
        try:
            scaled_cost_bound = np.asarray(
                [
                    _float32_division_upper_bound(
                        float(cost),
                        float(mean_power_scale),
                        f"Maximum scaled cost for agent {agent_index}",
                    )
                    for agent_index, cost in enumerate(cost_bound)
                ],
                dtype=np.float32,
            )
            normalised_cost_bound = np.asarray(
                [
                    _float32_ceiling(
                        float(cost) * 200.0,
                        f"Maximum normalised cost for agent {agent_index}",
                    )
                    for agent_index, cost in enumerate(scaled_cost_bound)
                ],
                dtype=np.float32,
            )
        except ValueError as exc:
            raise ValueError(
                "Maximum normalised agent cost must remain finite in float32."
            ) from exc
        try:
            base_reward_magnitude = np.asarray(
                [
                    _float32_division_upper_bound(
                        float(cost),
                        1000.0,
                        f"Maximum reward magnitude for agent {agent_index}",
                    )
                    for agent_index, cost in enumerate(normalised_cost_bound)
                ],
                dtype=np.float32,
            )
            for agent_index, reward in enumerate(base_reward_magnitude):
                _float32_reduction_bound(
                    np.asarray(
                        [reward, self.environment_parameters.solver_failure_penalty],
                        dtype=np.float32,
                    ),
                    f"Maximum failure reward for agent {agent_index}",
                )
        except ValueError as exc:
            raise ValueError(
                "Maximum failure-adjusted reward magnitude must remain finite "
                "in float32."
            ) from exc

    @staticmethod
    def _require_vector(
        values: chex.Array,
        value_name: str,
        size: int,
    ) -> jnp.ndarray:
        expected_shape = (size,)
        dtype = getattr(values, "dtype", None)
        shape = getattr(values, "shape", None)
        if dtype != jnp.float32 or shape != expected_shape:
            raise ValueError(
                f"Normalization value {value_name!r} must be float32 with "
                f"shape {expected_shape}; received {dtype} {shape}."
            )
        if not bool(jnp.all(jnp.isfinite(values))):
            raise ValueError(
                f"Normalization value {value_name!r} must be finite."
            )
        return jnp.asarray(values)
