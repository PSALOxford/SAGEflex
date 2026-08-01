"""Shared grouped-agent and typed-device execution for SAGEflex environments."""

from __future__ import annotations

from functools import partial
import math
from numbers import Real
from typing import Any, NamedTuple, TypeAlias

import chex
from flax import struct
from flax.core import FrozenDict, freeze
import jax
import jax.numpy as jnp
import numpy as np

from ..data.profile_data import flatten_config_devices
from ..data.profile_schema import (
    ProfileSchema,
    ResolvedProfilePlan,
    require_exact_name,
)
from ..data.providers import BaseEpisodeProvider
from ..jaxmarl_util.spaces import Box, Discrete, MultiDiscrete, Space
from .device_catalog import (
    AgentSpec,
    ConstraintSpec,
    DeviceSpec,
    build_profile_requirements,
)
from .env_blocks import (
    ConstraintNumericBounds,
    DeviceNumericBounds,
)
from .logic import (
    AccountingOutput,
    CoreTransition,
    DEFAULT_ENV_LOGIC,
    EnvLogic,
    NetworkOutput,
    NetworkStateUpdate,
    TelemetryField,
    TransitionContext,
)
from .layout import AgentDeviceLayout, AgentDeviceMapping, DeviceBatchPlan
from .networks.api import (
    NetworkBackend,
    NetworkNumericBounds,
    NetworkStep,
    SolverStatus,
)
from .networks.api import require_non_negative_integer, require_positive_integer
from .numerics import (
    float32_ceiling as _float32_ceiling,
    float32_division_upper_bound as _float32_division_upper_bound,
    float32_reduction_upper_bound as _float32_reduction_bound,
)
from .types import (
    ArraySpec,
    ConstraintValues,
    EnvState,
    ProfileValues,
    StepCosts,
    TimeStep,
    array_spec,
    tree_specs,
)


EpisodeStep: TypeAlias = dict[str, dict[str, chex.Array]]
BlockLeafSignature: TypeAlias = tuple[tuple[int, ...], str]
BlockBatchSignature: TypeAlias = tuple[Any, tuple[BlockLeafSignature, ...]]
STANDARD_PHYSICAL_STATE_FIELDS = ("soc", "indoor_temp", "gen_p_prev")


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


@struct.dataclass
class EnvParams:
    """Base environment parameters."""


def gather_profile_values(
    episode_step: EpisodeStep,
    profile_plan: ResolvedProfilePlan,
) -> ProfileValues:
    """Gather compact source rows into exact-size immutable profile leaves.

    Input leaves are ``float32 (P_group,)``. Output leaves are
    ``float32 (N_target,)`` in the target order fixed by ``profile_plan``.
    No signal is expanded to the global physical-device axis ``(D,)``.
    """
    expected_groups = {group.group for group in profile_plan.groups}
    if set(episode_step) != expected_groups:
        raise ValueError(
            "EpisodeStep profile groups must match the resolved plan exactly; "
            f"expected {tuple(sorted(expected_groups))}, received "
            f"{tuple(sorted(episode_step))}."
        )
    groups: dict[str, FrozenDict[str, chex.Array]] = {}
    for group in profile_plan.groups:
        group_values = episode_step[group.group]
        expected_signals = set(group.signal_names)
        if set(group_values) != expected_signals:
            raise ValueError(
                f"EpisodeStep group {group.group!r} signals must match the "
                f"resolved schema exactly; expected "
                f"{tuple(sorted(expected_signals))}, received "
                f"{tuple(sorted(group_values))}."
            )
        source_rows = jnp.asarray(group.source_rows, dtype=jnp.int32)
        scales = jnp.asarray(group.scales, dtype=jnp.float32)
        expected_source_shape = (len(group.source_ids),)
        signal_values: dict[str, chex.Array] = {}
        for signal_name in group.signal_names:
            raw_values = group_values[signal_name]
            dtype = getattr(raw_values, "dtype", None)
            shape = getattr(raw_values, "shape", None)
            if (
                dtype != jnp.float32
                or shape != expected_source_shape
            ):
                raise ValueError(
                    f"{group.group}.{signal_name} must be float32 with shape "
                    f"{expected_source_shape}; received {dtype} {shape}."
                )
            source_values = jnp.asarray(raw_values)
            signal_values[signal_name] = (
                source_values[source_rows] * scales
            ).astype(jnp.float32)
        groups[group.group] = freeze(signal_values)
    return freeze(groups)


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


class SAGEflexBase:
    """Common static layout, typed batching, profiles, reset, and observations."""

    @staticmethod
    def _validate_mode(mode: object) -> str:
        """Require the exact split semantics used by direct and factory builds."""
        if type(mode) is not str or mode not in {"train", "test"}:
            raise ValueError("mode must be exactly 'train' or 'test'.")
        return mode

    @staticmethod
    def _validate_horizon(
        hours: object,
        dt: object,
    ) -> tuple[float, float, int]:
        """Require a positive horizon containing an exact integer step count."""
        validated: list[float] = []
        for value, name in ((hours, "hours"), (dt, "dt")):
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{name} must be a finite positive real scalar.")
            scalar = float(value)
            runtime = np.float32(scalar)
            if (
                not math.isfinite(scalar)
                or scalar <= 0.0
                or not np.isfinite(runtime)
                or runtime <= 0.0
            ):
                raise ValueError(
                    f"{name} must remain finite and positive in float32."
                )
            validated.append(scalar)

        ratio = validated[0] / validated[1]
        episode_length = round(ratio)
        # Decimal timesteps accumulate only a few ULPs here. Keep the
        # tolerance far below half a step even near the int32 horizon limit.
        tolerance = min(
            1.0e-6,
            max(1.0e-12, 8.0 * math.ulp(ratio)),
        )
        if not math.isclose(
            ratio,
            episode_length,
            rel_tol=0.0,
            abs_tol=tolerance,
        ):
            raise ValueError("hours / dt must be a positive integer.")
        if not 0 < episode_length <= np.iinfo(np.int32).max:
            raise ValueError("hours / dt must fit in a positive int32 horizon.")
        return validated[0], validated[1], int(episode_length)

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
        env_logic: EnvLogic = DEFAULT_ENV_LOGIC,
        network_backend: NetworkBackend | None = None,
    ):
        self.env_logic = env_logic
        self.env_params = env_params
        hours, dt, episode_length = self._validate_horizon(hours, dt)
        network_seed = require_non_negative_integer(
            network_seed, "network_seed"
        )
        network_name = require_exact_name(network_name, "network_name")
        action_type = require_exact_name(action_type, "action_type")
        self.dt = dt
        self.mode = self._validate_mode(mode)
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
        self._provided_network_backend = network_backend
        self._protocol_specs: tuple[
            dict[str, ArraySpec],
            Any,
            Any,
        ] | None = None

        self._configure_device_catalog()
        self._validate_constraint_interface()

        self.num_devices = len(agent_configs)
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

        self.init_devices(agent_configs, self.action_type)
        self._init_data_profiles()
        self.init_network()

    # ------------------------------------------------------------------
    # Explicit catalog and grouped-agent layout
    # ------------------------------------------------------------------

    def _configure_device_catalog(self) -> None:
        """Validate the explicit protocol and derive immutable lookup metadata."""
        device_specs = self.env_logic.device_specs
        if not isinstance(device_specs, tuple):
            raise TypeError(
                "EnvLogic.device_specs must be an explicit tuple."
            )
        if not device_specs:
            raise ValueError(
                "EnvLogic.device_specs must contain at least one type."
            )

        type_names = tuple(spec.type_name for spec in device_specs)
        if len(set(type_names)) != len(type_names):
            raise ValueError(
                "EnvLogic.device_specs contains duplicate types: "
                f"{type_names}."
            )
        type_codes = tuple(spec.type_code for spec in device_specs)
        if len(set(type_codes)) != len(type_codes):
            raise ValueError(
                "EnvLogic.device_specs contains duplicate type codes: "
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
    def _process_agent_configs(
        agent_configs: list[dict[str, Any]],
        action_type: str,
        action_nbins: int,
        device_specs: tuple[DeviceSpec, ...],
    ) -> AgentDeviceLayout:
        """Validate grouped config and produce one explicit static layout."""
        if action_type not in {"continuous", "discrete"}:
            raise ValueError(
                "action_type must be exactly 'continuous' or 'discrete', "
                f"got {action_type!r}."
            )
        if type(action_nbins) is not int or action_nbins < 2:
            raise ValueError(
                "action_nbins must be an integer greater than or equal to 2."
            )

        specs_by_type = {spec.type_name: spec for spec in device_specs}
        if len(specs_by_type) != len(device_specs):
            raise ValueError(
                "EnvLogic.device_specs type names must be unique."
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
            missing_agent_keys = {"agent_name", "devices"} - set(agent_config)
            if missing_agent_keys:
                raise ValueError(
                    f"agent_configs[{agent_idx}] is missing required keys: "
                    f"{sorted(missing_agent_keys)}."
                )
            unknown_agent_keys = set(agent_config) - {"agent_name", "devices"}
            if unknown_agent_keys:
                raise ValueError(
                    f"agent_configs[{agent_idx}] has unknown keys: "
                    f"{sorted(unknown_agent_keys)}."
                )
            agent_name = require_exact_name(
                agent_config.get("agent_name"),
                f"agent_configs[{agent_idx}].agent_name",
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
                context = (
                    f"agent_configs[{agent_idx}].devices[{local_idx}]"
                )
                device_type = require_exact_name(
                    device_config.get("type"), f"{context}.type"
                )
                spec = specs_by_type.get(device_type)
                if spec is None:
                    raise ValueError(
                        f"agent_configs[{agent_idx}].devices[{local_idx}] has "
                        f"unsupported type {device_type!r}; expected one of "
                        f"{tuple(specs_by_type)}."
                    )

                device_name = require_exact_name(
                    device_config.get("device_name"),
                    f"{context}.device_name",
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
                    device_action_type = device_config.get(
                        "action_type", action_type
                    )
                    if device_action_type != action_type:
                        raise ValueError(
                            f"agent_configs[{agent_idx}].devices[{local_idx}] "
                            f"action_type={device_action_type!r} must match the "
                            f"environment action_type={action_type!r}."
                        )
                    device_action_nbins = device_config.get(
                        "action_nbins", action_nbins
                    )
                    if (
                        type(device_action_nbins) is not int
                        or device_action_nbins < 2
                    ):
                        raise ValueError(
                            f"agent_configs[{agent_idx}].devices[{local_idx}] "
                            "action_nbins must be an integer greater than or "
                            "equal to 2."
                        )
                    if device_action_nbins != action_nbins:
                        raise ValueError(
                            f"agent_configs[{agent_idx}].devices[{local_idx}] "
                            f"action_nbins={device_action_nbins} must match the "
                            f"environment action_nbins={action_nbins}."
                        )
                    device_config["action_type"] = action_type
                    device_config["action_nbins"] = action_nbins
                    action_dim = device_config.get("action_dim", 1)
                    if type(action_dim) is not int or action_dim != 1:
                        raise ValueError(
                            f"agent_configs[{agent_idx}].devices[{local_idx}] "
                            f"requested action_dim={action_dim!r}; SAGEflex currently "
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
                    None
                    if requested is None
                    else require_non_negative_integer(
                        requested,
                        (
                            f"agent_configs[{agent_idx}].devices[{local_idx}]"
                            ".net_index"
                        ),
                    )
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
            group.requirement for group in episode_provider.profile_plan.groups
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
        self.action_spaces = self.env_logic.action_spaces(self)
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
            config["device_name"] for config in self.device_configs
        ]
        self.device_display_names = [
            f"{self.device_owner_names[device_idx]} | "
            f"{self.device_local_names[device_idx]}"
            for device_idx in range(self.num_devices)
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
        device_local_cost_bounds: list[float] = []
        net_load_power_bounds: list[float] = []
        raw_constraint_bounds: list[np.ndarray] = []
        normalised_constraint_bounds: list[np.ndarray] = []

        for device_idx, config in enumerate(device_configs):
            device_type = config["type"]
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
            metadata.append(tuple(metadata_values))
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
        self.num_controllable_devices = self.mapping.num_controllable_devices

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
                typed_device_indices = [
                    device_idx for device_idx, _ in typed_instances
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
            for item in typed_instances:
                signature = self._controllable_block_signature(spec, item[1])
                for existing_signature, group in variant_groups:
                    if signature == existing_signature:
                        group.append(item)
                        break
                else:
                    variant_groups.append((signature, [item]))

            for _, group in variant_groups:
                typed_device_indices = [device_idx for device_idx, _ in group]
                indices = jnp.asarray(typed_device_indices, dtype=jnp.int32)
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
        return tree_def, tuple(leaf_signature)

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
                plan.spec.block_cls.initial_state_bounds, in_axes=(0,)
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

    def init_network(self) -> None:
        if self._provided_network_backend is not None:
            self.network_backend = self._provided_network_backend
        else:
            backend_cls = getattr(self, "network_backend_cls", None)
            if backend_cls is None:
                raise ValueError(
                    "network_backend_cls must be set before init_network()."
                )
            self.network_backend = backend_cls.create(
                **getattr(self, "network_backend_kwargs", {})
            )
        self._validate_network_numeric_bounds()

    def _validate_network_numeric_bounds(self) -> None:
        """Reject configurations outside the backend's finite input domain."""
        if not hasattr(self.network_backend, "injection_component_abs_limit"):
            raise TypeError(
                "NetworkBackend must define injection_component_abs_limit as "
                "a positive float32 scalar."
            )
        limit = np.asarray(self.network_backend.injection_component_abs_limit)
        if (
            limit.shape != ()
            or limit.dtype != np.float32
            or not np.isfinite(limit)
            or limit <= 0.0
        ):
            raise TypeError(
                "NetworkBackend.injection_component_abs_limit must be a "
                "positive finite float32 scalar."
            )
        invalid = np.flatnonzero(
            (self.agent_net_load_abs_bounds > limit)
            | (self.agent_q_abs_bounds > limit)
        )
        if invalid.size:
            names = tuple(self.agents[int(index)] for index in invalid)
            raise ValueError(
                "Maximum meter P/Q injection exceeds the network backend's "
                f"finite input limit for agents={names}."
            )
        if (
            self.network_net_load_abs_bound > limit
            or self.network_q_abs_bound > limit
        ):
            raise ValueError(
                "Maximum aggregate P/Q injection exceeds the network "
                "backend's finite input limit."
            )
        if not hasattr(self.network_backend, "numeric_bounds"):
            raise TypeError(
                "NetworkBackend must implement numeric_bounds() for successful "
                "substation P/Q outputs."
            )
        bounds = self.network_backend.numeric_bounds(
            np.float32(self.network_net_load_abs_bound),
            np.float32(self.network_q_abs_bound),
        )
        if not isinstance(bounds, NetworkNumericBounds):
            raise TypeError(
                "NetworkBackend.numeric_bounds() must return "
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

    def _network_device_indices(self) -> chex.Array:
        """Expand the backend's int32 ``(A,)`` meter map to device order."""
        meter_to_bus = self.network_backend.meter_to_bus
        dtype, shape = self._array_metadata(
            meter_to_bus, "NetworkBackend.meter_to_bus"
        )
        if (
            dtype != jnp.int32
            or shape != (self.num_agents,)
        ):
            raise ValueError(
                "NetworkBackend.meter_to_bus must be int32 with shape "
                f"{(self.num_agents,)}, got {dtype} {shape}."
            )
        return meter_to_bus[self.device_to_agent]

    def _step_network(
        self,
        state: EnvState,
        device_step: DeviceStep,
        agent_metrics: AgentStepMetrics,
    ) -> NetworkOutput:
        """Run one typed backend and its build-time-selected task interpreter."""
        meter_q_kVAr = self.mapping.sum_device_values_to_agents(
            self.device_q_over_p * device_step.buffers.net_load_contribs
        ).astype(jnp.float32)
        backend_step = self.network_backend.step(
            state.network_state,
            agent_metrics.net_load.astype(jnp.float32),
            meter_q_kVAr,
        )
        self._validate_backend_step(state.network_state, backend_step)
        output_domain_valid = jnp.logical_and(
            jnp.abs(backend_step.substation_p_kW)
            <= self.network_numeric_bounds.substation_p_abs_kW,
            jnp.abs(backend_step.substation_q_kVAr)
            <= self.network_numeric_bounds.substation_q_abs_kVAr,
        )
        backend_step = backend_step.replace(
            status=backend_step.status.replace(
                converged=jnp.logical_and(
                    backend_step.status.converged,
                    output_domain_valid,
                )
            )
        )
        return self.env_logic.network(self, backend_step)

    # ------------------------------------------------------------------
    # Shared typed execution and grouped accounting
    # ------------------------------------------------------------------

    def standard_action_spaces(self) -> dict[str, Space]:
        """Return the actual flat action domain exposed by each agent."""
        action_spaces: dict[str, Space] = {}
        for agent_idx, agent in enumerate(self.agents):
            component_spaces = tuple(
                self.all_device_instances[device_idx].get_action_space()
                for device_idx in self.agent_controllable_device_indices[agent_idx]
            )
            if self.action_type == "continuous":
                if any(
                    not isinstance(space, Box)
                    or space.shape != (1,)
                    or jnp.dtype(space.dtype) != jnp.float32
                    or space.low != -1.0
                    or space.high != 1.0
                    for space in component_spaces
                ):
                    raise TypeError(
                        "Standard continuous control requires one float32 "
                        "Box[-1, 1] scalar per controllable device owned by "
                        f"{agent!r}."
                    )
                action_spaces[agent] = Box(
                    -1.0,
                    1.0,
                    (len(component_spaces),),
                    dtype=jnp.float32,
                )
            elif self.action_type == "discrete":
                if any(
                    not isinstance(space, Discrete)
                    for space in component_spaces
                ):
                    raise TypeError(
                        "Standard discrete control requires one categorical "
                        f"scalar per controllable device owned by {agent!r}."
                    )
                action_spaces[agent] = MultiDiscrete(
                    tuple(int(space.n) for space in component_spaces)
                )
            else:
                raise ValueError(
                    f"Unsupported environment action_type={self.action_type!r}."
                )
        return action_spaces

    def action_space(self, agent: str) -> Any:
        return self.action_spaces[agent]

    def action_spec(self) -> dict[str, ArraySpec]:
        """Describe each public action array in configured agent order."""
        specs: dict[str, ArraySpec] = {}
        for agent in self.agents:
            space = self.action_spaces[agent]
            if not isinstance(space.shape, tuple) or any(
                type(size) is not int or size < 0 for size in space.shape
            ):
                raise TypeError(
                    f"Action space for {agent!r} must expose a tuple of "
                    "non-negative integer dimensions."
                )
            if not hasattr(space, "dtype"):
                raise TypeError(
                    f"Action space for {agent!r} must expose an explicit dtype."
                )
            specs[agent] = ArraySpec(
                shape=space.shape,
                dtype=jnp.dtype(space.dtype),
            )
        return specs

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
            actions[agent].astype(jnp.float32)
            for agent in self.agents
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
        for agent, spec in self.action_spec().items():
            action = actions[agent]
            dtype = getattr(action, "dtype", None)
            shape = getattr(action, "shape", None)
            if dtype != spec.dtype or shape != spec.shape:
                raise ValueError(
                    f"Action for {agent!r} must have dtype {spec.dtype} and "
                    f"shape {spec.shape}; received {dtype} {shape}."
                )
        device_actions = self.env_logic.map_actions(self, actions)
        expected_shape = (self.num_devices, 1)
        if device_actions.shape != expected_shape or device_actions.dtype != jnp.float32:
            raise ValueError(
                "EnvLogic.map_actions must return float32 with shape "
                f"{expected_shape}; received {device_actions.dtype} "
                f"{device_actions.shape}."
            )
        return device_actions

    @staticmethod
    def _batch_profile_values(
        state: EnvState,
        plan: DeviceBatchPlan,
    ) -> FrozenDict[str, chex.Array]:
        """Return this batch's named ``float32 (N_batch,)`` profile leaves."""
        schema = plan.spec.profile_schema
        if schema is None:
            return freeze({})
        group_values = state.profile_values[schema.group]
        rows = plan.profile_target_rows
        return freeze(
            {
                signal.name: group_values[signal.name][rows]
                for signal in schema.signals
            }
        )

    @staticmethod
    def _require_float32_batch(
        values: chex.Array,
        value_name: str,
        batch_size: int,
    ) -> chex.Array:
        """Require one exact scalar-per-device result without coercion."""
        expected_shape = (batch_size,)
        dtype = getattr(values, "dtype", None)
        shape = getattr(values, "shape", None)
        if dtype != jnp.float32 or shape != expected_shape:
            raise ValueError(
                f"{value_name} must be float32 with shape {expected_shape}; "
                f"received {dtype} {shape}."
            )
        return values

    def _run_non_controllable_blocks(self, state: EnvState) -> StepBuffers:
        """Run every passive plan and initialize float32 ``(D, ...)`` buffers."""
        net_load = jnp.zeros((self.num_devices,), dtype=jnp.float32)
        if self.passive_device_batch_plans:
            passive_indices = jnp.concatenate(
                [plan.device_indices for plan in self.passive_device_batch_plans]
            )
            passive_values = jnp.concatenate(
                [
                    self._require_float32_batch(
                        plan.spec.block_cls.step_batch(
                            plan.batched_blocks,
                            state,
                            plan.device_indices,
                            self._batch_profile_values(state, plan),
                        ),
                        f"{plan.spec.type_name}.step_batch result",
                        int(plan.device_indices.shape[0]),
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
                raw_margin = self._require_float32_batch(
                    getattr(result, binding.raw_margin_result_field),
                    (
                        f"{spec.type_name}."
                        f"{binding.raw_margin_result_field}"
                    ),
                    batch_size,
                )
                normalised_margin = self._require_float32_batch(
                    getattr(
                        result,
                        binding.normalised_margin_result_field,
                    ),
                    (
                        f"{spec.type_name}."
                        f"{binding.normalised_margin_result_field}"
                    ),
                    batch_size,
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
        state: EnvState,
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
            batch_size = int(plan.device_indices.shape[0])
            result = jax.vmap(
                plan.spec.block_cls.step,
                in_axes=(0, None, None, 0, 0),
            )(
                plan.batched_blocks,
                state,
                raw_action_batch,
                plan.device_indices,
                self._batch_profile_values(state, plan),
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
            ].set(
                self._require_float32_batch(
                    result.next_phys_state,
                    f"{plan.spec.type_name}.next_phys_state",
                    batch_size,
                )
            )
            (
                raw_rows,
                normalised_rows,
                raw_margin_rows,
                normalised_margin_rows,
            ) = self._constraint_rows(
                plan.spec,
                result,
                batch_size,
            )
            result_indices.append(plan.device_indices)
            net_loads.append(
                self._require_float32_batch(
                    result.net_load_contrib,
                    f"{plan.spec.type_name}.net_load_contrib",
                    batch_size,
                )
            )
            raw_costs.append(
                self._require_float32_batch(
                    result.raw_cost,
                    f"{plan.spec.type_name}.raw_cost",
                    batch_size,
                )
            )
            actual_power.append(
                self._require_float32_batch(
                    result.actual_power,
                    f"{plan.spec.type_name}.actual_power",
                    batch_size,
                )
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
        state: EnvState,
        actions: dict[str, chex.Array],
    ) -> DeviceStep:
        """Execute passive then controllable batches in catalog protocol order."""
        buffers = self._run_non_controllable_blocks(state)
        raw_actions = self._agent_actions_to_device_actions(actions)
        return self._run_controllable_blocks(state, raw_actions, buffers)

    def _aggregate_agent_step(
        self,
        state: EnvState,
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
        agent_schema = self.env_logic.agent_spec.profile_schema
        import_price = self.profile_signal_values(
            state,
            agent_schema,
            "import_price",
        )
        export_price = self.profile_signal_values(
            state,
            agent_schema,
            "export_price",
        )
        energy_cost = (
            jax.nn.relu(agent_net_load) * import_price
            - jax.nn.relu(-agent_net_load) * export_price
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
    def _array_metadata(
        value: Any,
        name: str,
    ) -> tuple[Any, tuple[int, ...]]:
        """Inspect an existing array without converting host values."""
        dtype = getattr(value, "dtype", None)
        shape = getattr(value, "shape", None)
        if dtype is None or shape is None:
            raise TypeError(
                f"{name} must be an array with explicit dtype and shape."
            )
        try:
            exact_shape = tuple(shape)
        except TypeError as error:
            raise TypeError(f"{name}.shape must be a tuple-like value.") from error
        return dtype, exact_shape

    @staticmethod
    def _tree_signature(tree: Any, name: str) -> tuple[Any, tuple[tuple, ...]]:
        """Return the exact PyTree, shape, and dtype signature used by JAX scans."""
        leaves, tree_def = jax.tree_util.tree_flatten(tree)
        signature: list[tuple[tuple[int, ...], str]] = []
        for leaf_idx, leaf in enumerate(leaves):
            dtype, shape = SAGEflexBase._array_metadata(
                leaf, f"{name} leaf {leaf_idx}"
            )
            signature.append((shape, str(dtype)))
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
                "EnvLogic.update_user_state changed the user_state "
                "PyTree, shape, or dtype. JAX scan carry structure must be fixed; "
                f"previous={previous_signature}, next={next_signature}."
            )

    @staticmethod
    def _require_float32_shape(
        value: chex.Array,
        name: str,
        shape: tuple[int, ...],
    ) -> None:
        dtype, received_shape = SAGEflexBase._array_metadata(value, name)
        if dtype != jnp.float32 or received_shape != shape:
            raise ValueError(
                f"{name} must have dtype float32 and shape {shape}; received "
                f"{dtype} {received_shape}."
            )

    @staticmethod
    def _require_bool_shape(
        value: chex.Array,
        name: str,
        shape: tuple[int, ...],
    ) -> None:
        dtype, received_shape = SAGEflexBase._array_metadata(value, name)
        if dtype != jnp.bool_ or received_shape != shape:
            raise ValueError(
                f"{name} must have dtype bool and shape {shape}; received "
                f"{dtype} {received_shape}."
            )

    @staticmethod
    def _require_int32_shape(
        value: chex.Array,
        name: str,
        shape: tuple[int, ...],
    ) -> None:
        dtype, received_shape = SAGEflexBase._array_metadata(value, name)
        if dtype != jnp.int32 or received_shape != shape:
            raise ValueError(
                f"{name} must have dtype int32 and shape {shape}; received "
                f"{dtype} {received_shape}."
            )

    def _validate_accounting(self, accounting: AccountingOutput) -> None:
        """Validate the fixed trainer-facing cost and constraint schema."""
        if not isinstance(accounting, AccountingOutput):
            raise TypeError(
                "EnvLogic.accounting must return AccountingOutput."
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
        self._require_bool_shape(
            accounting.network_converged, "network_converged", ()
        )

    def _validate_backend_step(
        self,
        previous_backend_state: Any,
        backend_step: NetworkStep,
    ) -> None:
        """Validate the common numerical result before task interpretation."""
        if not isinstance(backend_step, NetworkStep):
            raise TypeError("NetworkBackend.step() must return NetworkStep.")
        if not isinstance(backend_step.status, SolverStatus):
            raise TypeError("NetworkStep.status must be SolverStatus.")
        if self._tree_signature(
            previous_backend_state, "previous network state"
        ) != self._tree_signature(backend_step.state, "next network state"):
            raise ValueError(
                "NetworkBackend.step() changed its state PyTree, shape, or dtype."
            )
        self._require_float32_shape(
            backend_step.substation_p_kW, "substation_p_kW", ()
        )
        self._require_float32_shape(
            backend_step.substation_q_kVAr, "substation_q_kVAr", ()
        )
        self._require_bool_shape(
            backend_step.status.converged, "solver converged", ()
        )
        self._require_float32_shape(
            backend_step.status.residual, "solver residual", ()
        )
        self._require_int32_shape(
            backend_step.status.iterations, "solver iterations", ()
        )
        self._tree_signature(backend_step.measurements, "network measurements")

    def _validate_network_step(self, network_step: NetworkOutput) -> None:
        """Validate the network shell's fixed state and constraint boundary."""
        if not isinstance(network_step, NetworkOutput):
            raise TypeError("EnvLogic.network must return NetworkOutput.")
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
            dtype, shape = self._array_metadata(
                observation, f"observation[{agent!r}]"
            )
            if dtype != jnp.float32 or len(shape) != 1:
                raise ValueError(
                    f"Observation for {agent!r} must be a rank-one float32 "
                    f"array; received {dtype} {shape}."
                )

    def _validate_transition(
        self,
        previous_state: EnvState,
        transition: CoreTransition,
    ) -> None:
        """Validate the boundary returned by statically selected logic."""
        if not isinstance(transition, CoreTransition):
            raise TypeError("EnvLogic.transition must return CoreTransition.")
        previous_state_signature = self._tree_signature(
            previous_state, "previous state"
        )
        next_state_signature = self._tree_signature(
            transition.next_state, "next state"
        )
        if previous_state_signature != next_state_signature:
            raise ValueError(
                "EnvLogic.transition changed the State PyTree, "
                "shape, or dtype."
            )
        self._validate_observations(transition.observations)

        if set(transition.rewards) != set(self.agents):
            raise ValueError(
                "Rewards must have exactly the configured agent keys."
            )
        for agent, reward in transition.rewards.items():
            self._require_float32_shape(reward, f"reward[{agent!r}]", ())

        self._validate_costs(transition.costs)
        self._validate_constraints(transition.constraints)
        self._require_bool_shape(transition.terminated, "terminated", ())
        self._tree_signature(
            transition.telemetry_context, "telemetry_context"
        )

    def _validate_costs(self, costs: StepCosts) -> None:
        """Require the fixed float32 cost shapes consumed by learners."""
        if not isinstance(costs, StepCosts):
            raise TypeError("CoreTransition.costs must be StepCosts.")
        agent_shape = (self.num_agents,)
        self._require_float32_shape(
            costs.normalised_agent, "normalised_agent costs", agent_shape
        )
        self._require_float32_shape(
            costs.original_agent, "original_agent costs", agent_shape
        )
        self._require_float32_shape(
            costs.normalised_global_extra,
            "normalised_global_extra cost",
            (),
        )
        self._require_float32_shape(
            costs.original_global_extra, "original_global_extra cost", ()
        )

    def _validate_constraints(self, values: ConstraintValues) -> None:
        """Require exact names, dtypes, and axes for every constraint field."""
        if not isinstance(values, ConstraintValues):
            raise TypeError(
                "CoreTransition.constraints must be ConstraintValues."
            )
        normalised_agent_names = set(self.agent_constraint_names)
        raw_agent_names = {
            constraint.raw_name for constraint in self.agent_constraint_specs
        }
        normalised_global_names = set(self.global_constraint_names)
        raw_global_names = set(self.global_constraint_original_names.values())
        expected_names = (
            (values.normalised_agent_violations, normalised_agent_names),
            (values.raw_agent_violations, raw_agent_names),
            (values.normalised_global_violations, normalised_global_names),
            (values.raw_global_violations, raw_global_names),
            (values.normalised_agent_margins, normalised_agent_names),
            (values.raw_agent_margins, raw_agent_names),
            (values.normalised_global_margins, normalised_global_names),
            (values.raw_global_margins, raw_global_names),
            (values.agent_applicability, normalised_agent_names),
            (values.global_applicability, normalised_global_names),
        )
        for mapping, names in expected_names:
            if set(mapping) != names:
                raise ValueError(
                    "Constraint keys do not match the configured static schema; "
                    f"expected {tuple(sorted(names))}, received "
                    f"{tuple(sorted(mapping))}."
                )

        agent_shape = (self.num_agents,)
        agent_float_fields = (
            values.normalised_agent_violations,
            values.raw_agent_violations,
            values.normalised_agent_margins,
            values.raw_agent_margins,
        )
        global_float_fields = (
            values.normalised_global_violations,
            values.raw_global_violations,
            values.normalised_global_margins,
            values.raw_global_margins,
        )
        for field in agent_float_fields:
            for name, value in field.items():
                self._require_float32_shape(value, name, agent_shape)
        for field in global_float_fields:
            for name, value in field.items():
                self._require_float32_shape(value, name, ())
        for name, value in values.agent_applicability.items():
            self._require_bool_shape(value, name, agent_shape)
        for name, value in values.global_applicability.items():
            self._require_bool_shape(value, name, ())

    def _global_observation(
        self, observations: dict[str, chex.Array]
    ) -> jnp.ndarray:
        """Concatenate local observations once in configured agent order."""
        return jnp.concatenate(
            tuple(observations[agent] for agent in self.agents), axis=0
        )

    def _validate_time_step(self, time_step: TimeStep) -> None:
        """Validate the complete public reset/step output contract."""
        if not isinstance(time_step, TimeStep):
            raise TypeError("reset/step output must be TimeStep.")
        self._validate_observations(time_step.observations)
        global_observation = time_step.global_observation
        dtype, shape = self._array_metadata(
            global_observation, "global_observation"
        )
        expected_size = sum(
            time_step.observations[agent].shape[0] for agent in self.agents
        )
        if (
            dtype != jnp.float32
            or shape != (expected_size,)
        ):
            raise ValueError(
                "global_observation must be one concatenated float32 vector "
                f"with shape ({expected_size},); received "
                f"{dtype} {shape}."
            )
        if set(time_step.rewards) != set(self.agents):
            raise ValueError("TimeStep rewards must match configured agents.")
        for agent, reward in time_step.rewards.items():
            self._require_float32_shape(reward, f"reward[{agent!r}]", ())
        for name in ("first", "terminated", "truncated"):
            self._require_bool_shape(getattr(time_step, name), name, ())
        self._require_float32_shape(time_step.discount, "discount", ())
        self._validate_costs(time_step.costs)
        self._validate_constraints(time_step.constraints)

    def standard_accounting(
        self,
        previous_state: EnvState,
        actions: dict[str, chex.Array],
        device_step: DeviceStep,
        agent_metrics: AgentStepMetrics,
        network_step: NetworkOutput,
        next_state: EnvState,
    ) -> AccountingOutput:
        """Preserve the built-in objective while making reward authoritative."""
        del previous_state, actions, device_step, next_state
        normalised_agent_constraints, raw_agent_constraints = (
            self._agent_constraint_infos(agent_metrics)
        )
        normalised_agent_costs = (
            agent_metrics.raw_cost / self.mean_power_scale * 200
        ).astype(jnp.float32)
        network_failure = jnp.logical_not(
            network_step.backend_step.status.converged
        ).astype(jnp.float32)
        failure_penalty = (
            network_failure * self.env_params.solver_failure_penalty
        ).astype(jnp.float32)
        return AccountingOutput(
            rewards=(
                -normalised_agent_costs / 1000.0 - failure_penalty
            ).astype(jnp.float32),
            normalised_agent_costs=normalised_agent_costs,
            raw_agent_costs=agent_metrics.raw_cost.astype(jnp.float32),
            normalised_agent_constraints=normalised_agent_constraints,
            raw_agent_constraints=raw_agent_constraints,
            normalised_global_cost_extra=failure_penalty,
            raw_global_cost_extra=failure_penalty,
            normalised_global_constraints=network_step.normalised_constraints,
            raw_global_constraints=network_step.raw_constraints,
            network_converged=network_step.backend_step.status.converged,
        )

    def standard_termination(
        self,
        previous_state: EnvState,
        next_state: EnvState,
        accounting: AccountingOutput,
    ) -> chex.Array:
        """Return task termination; the core owns horizon truncation."""
        del previous_state, next_state
        return jnp.logical_not(accounting.network_converged)

    def _build_next_state(
        self,
        state: EnvState,
        device_step: DeviceStep,
        network_step: NetworkOutput,
        next_profile_values: ProfileValues,
    ) -> EnvState:
        """Build the common next state before updating the custom user subtree."""
        update = network_step.state_update
        state_updates = device_step.state_updates
        return self._build_state(
            t=state.t + 1,
            soc=state_updates["soc"],
            indoor_temp=state_updates["indoor_temp"],
            gen_p=state_updates["gen_p_prev"],
            profile_values=next_profile_values,
            sub_power=update.substation_power,
            v_min_A=update.v_min_A,
            v_max_A=update.v_max_A,
            v_min_B=update.v_min_B,
            v_max_B=update.v_max_B,
            v_min_C=update.v_min_C,
            v_max_C=update.v_max_C,
            line_load=update.max_line_loading,
            user_state=state.user_state,
            network_state=network_step.backend_step.state,
        )

    def _build_constraint_values(
        self,
        accounting: AccountingOutput,
        agent_metrics: AgentStepMetrics,
        network_step: NetworkOutput,
    ) -> ConstraintValues:
        """Build the typed learner constraint payload for one transition."""
        (
            normalised_agent_margins,
            raw_agent_margins,
            agent_applicability,
        ) = self._agent_margin_infos(agent_metrics)
        return ConstraintValues(
            normalised_agent_violations=(
                accounting.normalised_agent_constraints
            ),
            raw_agent_violations=accounting.raw_agent_constraints,
            normalised_global_violations=(
                accounting.normalised_global_constraints
            ),
            raw_global_violations=accounting.raw_global_constraints,
            normalised_agent_margins=normalised_agent_margins,
            raw_agent_margins=raw_agent_margins,
            normalised_global_margins=(
                network_step.normalised_constraint_margins
            ),
            raw_global_margins=network_step.raw_constraint_margins,
            agent_applicability=agent_applicability,
            global_applicability=network_step.constraint_applicability,
        )

    def _zero_constraint_values(self) -> ConstraintValues:
        """Return reset-time zeros with the configured static constraint tree."""
        agent_zeros = jnp.zeros((self.num_agents,), dtype=jnp.float32)
        scalar_zero = jnp.asarray(0.0, dtype=jnp.float32)
        agent_false = jnp.zeros((self.num_agents,), dtype=jnp.bool_)
        scalar_false = jnp.asarray(False, dtype=jnp.bool_)
        normalised_agent = {
            name: agent_zeros for name in self.agent_constraint_names
        }
        raw_agent = {
            constraint.raw_name: agent_zeros
            for constraint in self.agent_constraint_specs
        }
        normalised_global = {
            name: scalar_zero for name in self.global_constraint_names
        }
        raw_global = {
            raw_name: scalar_zero
            for raw_name in self.global_constraint_original_names.values()
        }
        return ConstraintValues(
            normalised_agent_violations=normalised_agent,
            raw_agent_violations=raw_agent,
            normalised_global_violations=normalised_global,
            raw_global_violations=raw_global,
            normalised_agent_margins=normalised_agent,
            raw_agent_margins=raw_agent,
            normalised_global_margins=normalised_global,
            raw_global_margins=raw_global,
            agent_applicability={
                name: agent_false for name in self.agent_constraint_names
            },
            global_applicability={
                name: scalar_false for name in self.global_constraint_names
            },
        )

    def _finalize_transition(
        self,
        previous_state: EnvState,
        transition: CoreTransition,
    ) -> CoreTransition:
        """Apply core-owned time progression before validating public output."""
        if not isinstance(transition, CoreTransition):
            raise TypeError("EnvLogic.transition must return CoreTransition.")
        self._require_int32_shape(previous_state.t, "state.t", ())
        next_t = previous_state.t + jnp.asarray(1, dtype=jnp.int32)
        # Time is an environment-boundary value, not a custom logic output.
        transition = transition._replace(
            next_state=transition.next_state.replace(t=next_t)
        )
        self._validate_transition(previous_state, transition)
        return transition

    def _time_step_from_transition(
        self,
        previous_state: EnvState,
        transition: CoreTransition,
    ) -> TimeStep:
        """Apply the fixed episode boundary to one validated logic result."""
        completed_actions = previous_state.t + jnp.asarray(1, dtype=jnp.int32)
        truncated = jnp.asarray(
            completed_actions >= self.episode_length, dtype=jnp.bool_
        )
        ended = jnp.logical_or(transition.terminated, truncated)
        time_step = TimeStep(
            observations=transition.observations,
            global_observation=self._global_observation(
                transition.observations
            ),
            rewards=transition.rewards,
            first=jnp.asarray(False, dtype=jnp.bool_),
            terminated=transition.terminated,
            truncated=truncated,
            discount=jnp.where(ended, 0.0, 1.0).astype(jnp.float32),
            costs=transition.costs,
            constraints=transition.constraints,
        )
        self._validate_time_step(time_step)
        return time_step

    def standard_transition(
        self,
        key: chex.PRNGKey,
        state: EnvState,
        actions: dict[str, chex.Array],
        next_episode_step: EpisodeStep,
    ) -> CoreTransition:
        """Run the fixed device -> network -> user-component pipeline once."""
        device_step = self._step_devices(state, actions)
        agent_metrics = self._aggregate_agent_step(state, device_step.buffers)
        network_step = self._step_network(state, device_step, agent_metrics)
        self._validate_network_step(network_step)
        next_profile_values = gather_profile_values(
            next_episode_step,
            self.episode_provider.profile_plan,
        )
        provisional_next_state = self._build_next_state(
            state,
            device_step,
            network_step,
            next_profile_values,
        )
        next_user_state = self.env_logic.update_user_state(
            self,
            key,
            state,
            actions,
            provisional_next_state,
        )
        self._validate_user_state_update(state.user_state, next_user_state)
        next_state = provisional_next_state.replace(user_state=next_user_state)
        accounting = self.env_logic.accounting(
            self,
            state,
            actions,
            device_step,
            agent_metrics,
            network_step,
            next_state,
        )
        self._validate_accounting(accounting)
        terminated = self.env_logic.termination(
            self, state, next_state, accounting
        )
        self._require_bool_shape(
            terminated, "EnvLogic.termination result", ()
        )

        observations = self.get_obs(next_state, network_step.voltage_observation)
        rewards = {
            agent: accounting.rewards[agent_idx]
            for agent_idx, agent in enumerate(self.agents)
        }
        return CoreTransition(
            next_state=next_state,
            observations=observations,
            rewards=rewards,
            costs=StepCosts(
                normalised_agent=accounting.normalised_agent_costs,
                original_agent=accounting.raw_agent_costs,
                normalised_global_extra=(
                    accounting.normalised_global_cost_extra
                ),
                original_global_extra=accounting.raw_global_cost_extra,
            ),
            constraints=self._build_constraint_values(
                accounting, agent_metrics, network_step
            ),
            terminated=terminated,
            telemetry_context=TransitionContext(
                key=key,
                previous_state=state,
                actions=actions,
                device_step=device_step,
                agent_metrics=agent_metrics,
                network_step=network_step,
                next_profile_values=next_profile_values,
            ),
        )

    @partial(jax.jit, static_argnums=(0,))
    def step(
        self,
        key: chex.PRNGKey,
        state: EnvState,
        actions: dict[str, chex.Array],
        next_episode_step: EpisodeStep,
    ) -> tuple[EnvState, TimeStep]:
        """Execute one transition without automatic reset or telemetry."""
        transition = self.env_logic.transition(
            self, key, state, actions, next_episode_step
        )
        transition = self._finalize_transition(state, transition)
        return transition.next_state, self._time_step_from_transition(
            state, transition
        )

    @partial(jax.jit, static_argnums=(0,))
    def step_with_telemetry(
        self,
        key: chex.PRNGKey,
        state: EnvState,
        actions: dict[str, chex.Array],
        next_episode_step: EpisodeStep,
    ) -> tuple[EnvState, TimeStep, dict[str, chex.Array]]:
        """Execute one transition and materialise its declared telemetry once."""
        transition = self.env_logic.transition(
            self, key, state, actions, next_episode_step
        )
        transition = self._finalize_transition(state, transition)
        telemetry = self.env_logic.telemetry(self, transition)
        self._validate_telemetry(telemetry)
        time_step = self._time_step_from_transition(state, transition)
        return transition.next_state, time_step, telemetry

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
            TelemetryField(
                "demand_kW",
                (self.device_type_counts.get("demand", 0),),
                "kW",
            ),
            TelemetryField(
                "solar_kW",
                (self.device_type_counts.get("solar", 0),),
                "kW",
            ),
            TelemetryField("import_price_GBP_per_kWh", ("agent",), "GBP/kWh"),
            TelemetryField("export_price_GBP_per_kWh", ("agent",), "GBP/kWh"),
            TelemetryField("reward", ("agent",), "normalised"),
            TelemetryField("agent_cost_GBP", ("agent",), "GBP"),
            TelemetryField("substation_power_kW", (), "kW"),
            TelemetryField("substation_reactive_power_kVAr", (), "kVAr"),
            TelemetryField("network_solver_converged", (), "bool", "bool"),
            TelemetryField(
                "network_solver_residual", (), "solver residual"
            ),
            TelemetryField(
                "network_solver_iterations", (), "count", "int32"
            ),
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
        agent_schema = self.env_logic.agent_spec.profile_schema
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
            "demand_kW": self._built_in_device_profile_values(
                context.previous_state,
                "demand",
                "demand",
            ),
            "solar_kW": self._built_in_device_profile_values(
                context.previous_state,
                "solar",
                "solar",
            ),
            "import_price_GBP_per_kWh": self.profile_signal_values(
                context.previous_state,
                agent_schema,
                "import_price",
            ),
            "export_price_GBP_per_kWh": self.profile_signal_values(
                context.previous_state,
                agent_schema,
                "export_price",
            ),
            "reward": jnp.stack(
                [transition.rewards[agent] for agent in self.agents]
            ),
            "agent_cost_GBP": transition.costs.original_agent,
            "substation_power_kW": next_state.substation_power,
            "substation_reactive_power_kVAr": (
                context.network_step.backend_step.substation_q_kVAr
            ),
            "network_solver_converged": (
                context.network_step.backend_step.status.converged
            ),
            "network_solver_residual": (
                context.network_step.backend_step.status.residual
            ),
            "network_solver_iterations": (
                context.network_step.backend_step.status.iterations
            ),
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
        schema = self.env_logic.telemetry_schema(self)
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
            value = telemetry[field.name]
            dtype, shape = self._array_metadata(
                value, f"Telemetry {field.name!r}"
            )
            if dtype != jnp.dtype(field.dtype) or shape != expected_shape:
                raise ValueError(
                    f"Telemetry {field.name!r} must have dtype {field.dtype} and "
                    f"shape {expected_shape}; received {dtype} {shape}."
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
            statistics["outdoor_temp_min"],
            "outdoor_temp_min",
            self.device_type_counts.get("heat_pump", 0),
        )
        self.outdoor_temp_max = self._require_vector(
            statistics["outdoor_temp_max"],
            "outdoor_temp_max",
            self.device_type_counts.get("heat_pump", 0),
        )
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
        local_cost_maximum = _owner_reduction_bounds(
            self.device_local_cost_bounds,
            owners,
            self.num_agents,
            "Maximum aggregated device-local cost",
        )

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

        # Mirror `_aggregate_agent_step` exactly: float32 net load is first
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
            failure_reward_bound = np.asarray(
                [
                    _float32_reduction_bound(
                        np.asarray(
                            [
                                reward,
                                self.env_params.solver_failure_penalty,
                            ],
                            dtype=np.float32,
                        ),
                        f"Maximum failure reward for agent {agent_index}",
                    )
                    for agent_index, reward in enumerate(base_reward_magnitude)
                ],
                dtype=np.float32,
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

    @staticmethod
    def profile_signal_values(
        state: EnvState,
        schema: ProfileSchema,
        signal_name: str,
    ) -> jnp.ndarray:
        """Read one schema-declared exact-size ``float32 (N_target,)`` leaf."""
        if signal_name not in schema.signal_names:
            raise KeyError(
                f"Profile schema {schema.group!r} does not declare "
                f"signal {signal_name!r}."
            )
        return jnp.asarray(
            state.profile_values[schema.group][signal_name],
            dtype=jnp.float32,
        )

    def _built_in_device_profile_values(
        self,
        state: EnvState,
        device_type: str,
        signal_name: str,
    ) -> jnp.ndarray:
        """Read an optional built-in group, returning its exact empty shape."""
        if self.device_type_counts.get(device_type, 0) == 0:
            return jnp.empty((0,), dtype=jnp.float32)
        schema = self.device_specs_by_type[device_type].profile_schema
        if schema is None:
            raise ValueError(
                f"Built-in device {device_type!r} has no profile schema."
            )
        return self.profile_signal_values(state, schema, signal_name)

    def _standard_agent_net_demand(self, state: EnvState) -> jnp.ndarray:
        """Aggregate exact-size demand and solar profile rows to ``float32 (A,)``."""
        agent_net_demand = jnp.zeros((self.num_agents,), dtype=jnp.float32)
        for device_type, signal_name, sign in (
            ("demand", "demand", 1.0),
            ("solar", "solar", -1.0),
        ):
            if self.device_type_counts.get(device_type, 0) == 0:
                continue
            schema = self.device_specs_by_type[device_type].profile_schema
            if schema is None:
                raise ValueError(
                    f"Built-in device {device_type!r} has no profile schema."
                )
            values = self.profile_signal_values(state, schema, signal_name)
            owners = jnp.asarray(
                self.episode_provider.profile_plan.group(
                    schema.group
                ).owner_indices,
                dtype=jnp.int32,
            )
            agent_net_demand = agent_net_demand.at[owners].add(sign * values)
        return agent_net_demand.astype(jnp.float32)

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
                    * self.state_perturbation_spans[field]
                )
                initial = jnp.clip(
                    initial,
                    self.state_lower_bounds[field],
                    self.state_upper_bounds[field],
                )
            values.append(jnp.asarray(initial, dtype=jnp.float32))
        return tuple(values)

    def _reset_impl(
        self,
        key: chex.PRNGKey,
        episode_step: EpisodeStep,
        init_state_arrays: tuple[chex.Array, ...] | None = None,
    ) -> tuple[EnvState, TimeStep]:
        """Implement reset once for both compiled execution and static specs."""
        user_state_key, init_state_key = jax.random.split(key)
        if init_state_arrays is None:
            init_state_arrays = self._default_init_state_arrays(key=init_state_key)
        if len(init_state_arrays) != len(self.physical_state_fields):
            raise ValueError(
                f"init_state_arrays must contain {len(self.physical_state_fields)} "
                f"arrays in field order {self.physical_state_fields}."
            )
        physical_state = {
            field: self._require_float32_batch(
                values,
                f"init_state_arrays[{field!r}]",
                self.num_devices,
            )
            for field, values in zip(
                self.physical_state_fields,
                init_state_arrays,
            )
        }
        profile_values = gather_profile_values(
            episode_step,
            self.episode_provider.profile_plan,
        )
        state = self._build_state(
            t=0,
            soc=physical_state["soc"],
            indoor_temp=physical_state["indoor_temp"],
            gen_p=physical_state["gen_p_prev"],
            profile_values=profile_values,
            sub_power=0.0,
            v_min_A=1.0,
            v_max_A=1.0,
            v_min_B=1.0,
            v_max_B=1.0,
            v_min_C=1.0,
            v_max_C=1.0,
            line_load=0.0,
            user_state=(),
            network_state=self.network_backend.initial_state(),
        )
        user_state = self.env_logic.init_user_state(
            self, user_state_key, state
        )
        self._tree_signature(user_state, "initial user_state")
        state = state.replace(user_state=user_state)
        voltage = jnp.ones((self.num_devices,), dtype=jnp.float32)
        observations = self.get_obs(state, voltage)
        agent_zeros = jnp.zeros((self.num_agents,), dtype=jnp.float32)
        time_step = TimeStep(
            observations=observations,
            global_observation=self._global_observation(observations),
            rewards={
                agent: agent_zeros[agent_idx]
                for agent_idx, agent in enumerate(self.agents)
            },
            first=jnp.asarray(True, dtype=jnp.bool_),
            terminated=jnp.asarray(False, dtype=jnp.bool_),
            truncated=jnp.asarray(False, dtype=jnp.bool_),
            discount=jnp.asarray(1.0, dtype=jnp.float32),
            costs=StepCosts(
                normalised_agent=agent_zeros,
                original_agent=agent_zeros,
                normalised_global_extra=jnp.asarray(0.0, dtype=jnp.float32),
                original_global_extra=jnp.asarray(0.0, dtype=jnp.float32),
            ),
            constraints=self._zero_constraint_values(),
        )
        self._validate_time_step(time_step)
        return state, time_step

    def _validate_initial_state_arrays(
        self,
        init_state_arrays: tuple[chex.Array, ...],
    ) -> tuple[jnp.ndarray, ...]:
        """Validate an explicit host initial state against the device domain."""
        if not isinstance(init_state_arrays, tuple):
            raise TypeError("init_state_arrays must be a tuple.")
        if len(init_state_arrays) != len(self.physical_state_fields):
            raise ValueError(
                f"init_state_arrays must contain {len(self.physical_state_fields)} "
                f"arrays in field order {self.physical_state_fields}."
            )

        validated: list[jnp.ndarray] = []
        for field, values in zip(
            self.physical_state_fields,
            init_state_arrays,
            strict=True,
        ):
            host_values = np.asarray(values)
            expected_shape = (self.num_devices,)
            if host_values.shape != expected_shape:
                raise ValueError(
                    f"init_state_arrays[{field!r}] must have shape "
                    f"{expected_shape}, got {host_values.shape}."
                )
            if host_values.dtype != np.float32:
                raise ValueError(
                    f"init_state_arrays[{field!r}] must be float32, got "
                    f"{host_values.dtype}."
                )
            if not np.all(np.isfinite(host_values)):
                raise ValueError(
                    f"init_state_arrays[{field!r}] must be finite."
                )
            lower = np.asarray(self.state_lower_bounds[field], dtype=np.float32)
            upper = np.asarray(self.state_upper_bounds[field], dtype=np.float32)
            if not np.all((host_values >= lower) & (host_values <= upper)):
                raise ValueError(
                    f"init_state_arrays[{field!r}] must lie within the "
                    "configured device bounds."
                )
            validated.append(jnp.asarray(host_values, dtype=jnp.float32))
        return tuple(validated)

    @partial(jax.jit, static_argnums=(0,))
    def reset(
        self,
        key: chex.PRNGKey,
        episode_step: EpisodeStep,
    ) -> tuple[EnvState, TimeStep]:
        """Build a JIT-compatible sampled ``x_0`` and zero-valued first step."""
        return self._reset_impl(key, episode_step)

    def reset_from_state(
        self,
        key: chex.PRNGKey,
        episode_step: EpisodeStep,
        init_state_arrays: tuple[chex.Array, ...],
    ) -> tuple[EnvState, TimeStep]:
        """Validate an explicit host ``x_0`` before environment arithmetic."""
        validated = self._validate_initial_state_arrays(init_state_arrays)
        return self._reset_impl(key, episode_step, validated)

    def _protocol_episode_step(self) -> EpisodeStep:
        """Build a finite shape-only reset input without reading episode data."""
        return {
            group.group: {
                signal_name: jnp.zeros(
                    (len(group.source_ids),),
                    dtype=jnp.float32,
                )
                for signal_name in group.signal_names
            }
            for group in self.episode_provider.profile_plan.groups
        }

    def _get_protocol_specs(
        self,
    ) -> tuple[dict[str, ArraySpec], Any, TimeStep]:
        """Derive reset-output specs eagerly, without provider I/O or JIT."""
        if self._protocol_specs is None:
            initial_state = self._default_init_state_arrays(perturb=False)
            state, time_step = self._reset_impl(
                jax.random.PRNGKey(0),
                self._protocol_episode_step(),
                initial_state,
            )
            observation_specs = {
                agent: array_spec(time_step.observations[agent])
                for agent in self.agents
            }
            self._protocol_specs = (
                observation_specs,
                tree_specs(state),
                tree_specs(time_step),
            )
        return self._protocol_specs

    def observation_spec(self) -> dict[str, ArraySpec]:
        """Return reset-derived local observation specs in agent order."""
        return dict(self._get_protocol_specs()[0])

    def state_spec(self) -> Any:
        """Return the reset-derived state PyTree with ``ArraySpec`` leaves."""
        return self._get_protocol_specs()[1]

    def time_step_spec(self) -> TimeStep:
        """Return the reset-derived ``TimeStep`` tree with ``ArraySpec`` leaves."""
        return self._get_protocol_specs()[2]

    def get_obs(
        self,
        state: EnvState,
        voltage_obs: chex.Array,
    ) -> dict[str, chex.Array]:
        """Apply and validate the statically selected observation model."""
        observations = self.env_logic.observation(
            self, state, voltage_obs
        )
        self._validate_observations(observations)
        return observations

    def standard_observation(
        self,
        state: EnvState,
        voltage_obs: chex.Array,
    ) -> dict[str, chex.Array]:
        """Build eight float32 features per controllable device."""
        t_safe = jnp.minimum(state.t, self.episode_length - 1)
        remaining_steps = (
            jnp.maximum(
                jnp.asarray(1.0, dtype=jnp.float32),
                jnp.asarray(self.episode_length - t_safe, dtype=jnp.float32),
            )
            * self.inverse_episode_length
        )

        observation_positions: list[jnp.ndarray] = []
        typed_observations: list[jnp.ndarray] = []
        for plan in self.controllable_device_batch_plans:
            resource, urgency = jax.vmap(
                plan.spec.block_cls.observe,
                in_axes=(0, None, 0, None, 0),
            )(
                plan.batched_blocks,
                state,
                plan.device_indices,
                remaining_steps,
                self._batch_profile_values(state, plan),
            )
            batch_size = int(plan.device_indices.shape[0])
            resource = self._require_float32_batch(
                resource,
                f"{plan.spec.type_name}.observe resource",
                batch_size,
            )
            urgency = self._require_float32_batch(
                urgency,
                f"{plan.spec.type_name}.observe urgency",
                batch_size,
            )
            observation_positions.append(plan.control_positions)
            typed_observations.append(
                jnp.stack([resource, urgency], axis=1)
            )
        resource_and_urgency = jnp.zeros(
            (self.num_controllable_devices, 2), dtype=jnp.float32
        ).at[jnp.concatenate(observation_positions)].set(
            jnp.concatenate(typed_observations, axis=0)
        )

        agent_net_demand = self._standard_agent_net_demand(state)
        agent_net_demand_norm = (
            agent_net_demand - self.net_demand_min
        ) / self.net_demand_normalisation
        agent_schema = self.env_logic.agent_spec.profile_schema
        import_price = self.profile_signal_values(
            state,
            agent_schema,
            "import_price",
        )
        export_price = self.profile_signal_values(
            state,
            agent_schema,
            "export_price",
        )
        agent_import_norm = (
            import_price - self.import_price_min
        ) / self.import_price_normalisation
        agent_export_norm = (
            export_price - self.export_price_min
        ) / self.export_price_normalisation
        control_indices = self.controllable_indices
        control_owners = self.mapping.controllable_to_agent
        outdoor_temp_norm = jnp.zeros(
            (self.num_controllable_devices,),
            dtype=jnp.float32,
        )
        for plan in self.device_plans_by_type.get("heat_pump", ()):
            outdoor_temp = self._batch_profile_values(
                state,
                plan,
            )["outdoor_temp"]
            target_rows = plan.profile_target_rows
            normalised = (
                outdoor_temp - self.outdoor_temp_min[target_rows]
            ) / self.outdoor_temp_normalisation[target_rows]
            outdoor_temp_norm = outdoor_temp_norm.at[
                plan.control_positions
            ].set(normalised)
        t_norm = jnp.full(
            (self.num_controllable_devices,),
            jnp.asarray(t_safe, dtype=jnp.float32)
            * self.inverse_episode_length,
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
