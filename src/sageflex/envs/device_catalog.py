"""Explicit device protocol used by the JAX environment coordinator."""

from dataclasses import dataclass
import math
from numbers import Real
import operator
from typing import Any

import numpy as np

from sageflex.data.profile_schema import (
    ProfileRequirement,
    ProfileSchema,
    ProfileSignal,
    ProfileTarget,
    require_non_empty_string,
)

from .env_blocks import (
    BlockBattery,
    BlockGen,
    BlockHeatPump,
    BlockNonControllableDemand,
    BlockNonControllableSolar,
)
from .tools.device_builders import (
    OUTDOOR_TEMP_MAX_C,
    OUTDOOR_TEMP_MIN_C,
)


@dataclass(frozen=True, slots=True, eq=False)
class ConstraintSpec:
    """Map one trainer-facing constraint to fields in a device step result.

    ``terminal`` marks applicability at the final episode transition. It does
    not change the block's returned margins or the ReLU-derived violations.
    Built-in blocks gate terminal margins themselves; consumers must respect
    the separate applicability signal when using constraint values.
    """

    name: str
    raw_name: str
    raw_margin_field: str
    normalised_margin_field: str
    terminal: bool = False

    def __post_init__(self) -> None:
        for field_name in (
            "name",
            "raw_name",
            "raw_margin_field",
            "normalised_margin_field",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value or value != value.strip():
                raise ValueError(
                    f"ConstraintSpec.{field_name} must be a non-empty, "
                    "un-padded string."
                )
        if type(self.terminal) is not bool:
            raise TypeError("ConstraintSpec.terminal must be bool.")


@dataclass(frozen=True, slots=True, eq=False)
class StateTelemetry:
    """Publish one controllable device's physical state as standard telemetry."""

    name: str
    unit: str

    def __post_init__(self) -> None:
        for field_name in ("name", "unit"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value or value != value.strip():
                raise ValueError(
                    f"StateTelemetry.{field_name} must be a non-empty, "
                    "un-padded string."
                )


@dataclass(frozen=True, slots=True, eq=False)
class ProfileTelemetry:
    """Publish one device profile signal as telemetry and optional net demand.

    ``net_demand_sign`` is ``+1`` for consumption, ``-1`` for generation, and
    ``0`` for a signal that informs a device but is not itself a meter load.
    """

    signal: str
    name: str
    unit: str
    net_demand_sign: float = 0.0

    def __post_init__(self) -> None:
        for field_name in ("signal", "name", "unit"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value or value != value.strip():
                raise ValueError(
                    f"ProfileTelemetry.{field_name} must be a non-empty, "
                    "un-padded string."
                )
        sign = self.net_demand_sign
        if isinstance(sign, bool) or not isinstance(sign, Real):
            raise TypeError("ProfileTelemetry.net_demand_sign must be a real scalar.")
        sign = float(sign)
        if sign not in (-1.0, 0.0, 1.0):
            raise ValueError(
                "ProfileTelemetry.net_demand_sign must be exactly -1, 0, or 1."
            )
        object.__setattr__(self, "net_demand_sign", sign)


@dataclass(frozen=True, slots=True, eq=False)
class DeviceSpec:
    """Static execution metadata for one homogeneous device batch.

    ``block_class`` supplies construction and numerical hooks; it need not
    inherit a base class. All blocks provide ``from_config``,
    ``metadata_values`` and ``numeric_bounds``. Passive blocks also provide
    ``step_batch``; controllable blocks provide ``get_action_space``,
    ``initial_state_bounds``, ``observe`` and ``step``.

    The tuple hooks have fixed field order:
    ``metadata_values`` returns (max_power, capacity, setpoint, deadband);
    ``initial_state_bounds`` returns (initial, lower, upper, perturbation_scale);
    ``observe`` returns (resource_fraction, urgency). Their units depend on
    the physical device. Runtime hooks use JAX arrays and exact group sizes.
    See the add-device guide for a complete block and step-result contract.
    """

    type_name: str
    block_class: type[Any]
    controllable: bool
    state_field: str | None
    constraints: tuple[ConstraintSpec, ...]
    type_code: int
    q_over_p: float
    profile_schema: ProfileSchema | None = None
    state_telemetry: StateTelemetry | None = None
    profile_telemetry: ProfileTelemetry | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.type_name, str)
            or not self.type_name
            or self.type_name != self.type_name.strip()
        ):
            raise ValueError(
                "DeviceSpec.type_name must be a non-empty, un-padded string."
            )
        if not isinstance(self.block_class, type):
            raise TypeError("DeviceSpec.block_class must be a class.")
        if type(self.controllable) is not bool:
            raise TypeError("DeviceSpec.controllable must be bool.")
        if self.state_field is not None and (
            not isinstance(self.state_field, str)
            or not self.state_field
            or self.state_field != self.state_field.strip()
        ):
            raise ValueError(
                "DeviceSpec.state_field must be None or a non-empty, "
                "un-padded string."
            )
        if not isinstance(self.constraints, tuple) or any(
            not isinstance(constraint, ConstraintSpec)
            for constraint in self.constraints
        ):
            raise TypeError(
                "DeviceSpec.constraints must be a tuple of ConstraintSpec values."
            )
        constraint_names = tuple(
            constraint.name for constraint in self.constraints
        )
        if len(set(constraint_names)) != len(constraint_names):
            raise ValueError(
                f"DeviceSpec {self.type_name!r} constraint names must be unique."
            )
        raw_constraint_names = tuple(
            constraint.raw_name for constraint in self.constraints
        )
        if len(set(raw_constraint_names)) != len(raw_constraint_names):
            raise ValueError(
                f"DeviceSpec {self.type_name!r} raw constraint names must be unique."
            )
        if self.controllable and self.state_field is None:
            raise ValueError(
                f"Controllable device {self.type_name!r} must define state_field."
            )
        if not self.controllable and self.state_field is not None:
            raise ValueError(
                f"Passive device {self.type_name!r} cannot define state_field."
            )
        if not self.controllable and self.constraints:
            raise ValueError(
                f"Passive device {self.type_name!r} cannot define constraints."
            )
        if isinstance(self.type_code, bool):
            raise TypeError("DeviceSpec.type_code must be an integer, not bool.")
        try:
            type_code = operator.index(self.type_code)
        except TypeError as error:
            raise TypeError("DeviceSpec.type_code must be an integer.") from error
        if type_code < 0:
            raise ValueError("DeviceSpec.type_code must be non-negative.")
        if type_code > np.iinfo(np.int32).max:
            raise ValueError("DeviceSpec.type_code must fit exactly in int32.")
        object.__setattr__(self, "type_code", int(type_code))
        if isinstance(self.q_over_p, bool) or not isinstance(self.q_over_p, Real):
            raise TypeError("DeviceSpec.q_over_p must be a real scalar.")
        q_over_p = float(self.q_over_p)
        if not math.isfinite(q_over_p):
            raise ValueError("DeviceSpec.q_over_p must be finite.")
        with np.errstate(over="ignore", under="ignore"):
            runtime_q_over_p = np.float32(q_over_p)
        if not np.isfinite(runtime_q_over_p):
            raise ValueError("DeviceSpec.q_over_p must remain finite in float32.")
        object.__setattr__(self, "q_over_p", float(runtime_q_over_p))
        if self.profile_schema is not None:
            if not isinstance(self.profile_schema, ProfileSchema):
                raise TypeError(
                    "DeviceSpec.profile_schema must be a ProfileSchema or None."
                )
            if self.profile_schema.group != self.type_name:
                raise ValueError(
                    f"DeviceSpec {self.type_name!r} profile group must match "
                    "its type_name."
                )
        if self.state_telemetry is not None:
            if not isinstance(self.state_telemetry, StateTelemetry):
                raise TypeError(
                    "DeviceSpec.state_telemetry must be a StateTelemetry or None."
                )
            if self.state_field is None:
                raise ValueError(
                    f"DeviceSpec {self.type_name!r} declares state_telemetry "
                    "without a state_field."
                )
        if self.profile_telemetry is not None:
            if not isinstance(self.profile_telemetry, ProfileTelemetry):
                raise TypeError(
                    "DeviceSpec.profile_telemetry must be a ProfileTelemetry "
                    "or None."
                )
            if self.profile_schema is None:
                raise ValueError(
                    f"DeviceSpec {self.type_name!r} declares profile_telemetry "
                    "without a profile_schema."
                )
            if self.profile_telemetry.signal not in self.profile_schema.signal_names:
                raise ValueError(
                    f"DeviceSpec {self.type_name!r} profile_telemetry signal "
                    f"{self.profile_telemetry.signal!r} is not declared by its "
                    f"schema {tuple(self.profile_schema.signal_names)}."
                )


@dataclass(frozen=True, slots=True, eq=False)
class AgentSpec:
    """Static agent-meter metadata selected by the environment build layer."""

    profile_schema: ProfileSchema

    def __post_init__(self) -> None:
        if not isinstance(self.profile_schema, ProfileSchema):
            raise TypeError("AgentSpec.profile_schema must be a ProfileSchema.")
        if self.profile_schema.group != "agent":
            raise ValueError("AgentSpec.profile_schema group must be 'agent'.")
        required_signals = {"import_price", "export_price"}
        missing_signals = required_signals - set(
            self.profile_schema.signal_names
        )
        if missing_signals:
            raise ValueError(
                "AgentSpec.profile_schema must retain the current agent-meter "
                f"signals; missing={sorted(missing_signals)}."
            )
        units_by_name = {
            signal.name: signal.unit for signal in self.profile_schema.signals
        }
        invalid_units = {
            name: units_by_name[name]
            for name in required_signals
            if units_by_name[name] != "GBP_per_kWh"
        }
        if invalid_units:
            raise ValueError(
                "AgentSpec tariff signals must use GBP_per_kWh; "
                f"received={invalid_units}."
            )


AGENT_SPEC = AgentSpec(
    profile_schema=ProfileSchema(
        group="agent",
        signals=(
            ProfileSignal("import_price", "GBP_per_kWh"),
            ProfileSignal("export_price", "GBP_per_kWh"),
        ),
    )
)


DEVICE_SPECS: tuple[DeviceSpec, ...] = (
    DeviceSpec(
        type_name="demand",
        block_class=BlockNonControllableDemand,
        controllable=False,
        state_field=None,
        constraints=(),
        type_code=3,
        q_over_p=0.2,
        profile_schema=ProfileSchema(
            group="demand",
            signals=(
                ProfileSignal("demand", "unitless", minimum=0.0, maximum=1.0),
            ),
            scale_parameter="peak_power_kW",
        ),
        profile_telemetry=ProfileTelemetry(
            signal="demand",
            name="demand_kW",
            unit="kW",
            net_demand_sign=1.0,
        ),
    ),
    DeviceSpec(
        type_name="solar",
        block_class=BlockNonControllableSolar,
        controllable=False,
        state_field=None,
        constraints=(),
        type_code=4,
        q_over_p=0.2,
        profile_schema=ProfileSchema(
            group="solar",
            signals=(
                ProfileSignal("solar", "unitless", minimum=0.0, maximum=1.0),
            ),
            scale_parameter="peak_power_kW",
        ),
        profile_telemetry=ProfileTelemetry(
            signal="solar",
            name="solar_kW",
            unit="kW",
            net_demand_sign=-1.0,
        ),
    ),
    DeviceSpec(
        type_name="battery",
        block_class=BlockBattery,
        controllable=True,
        state_field="soc",
        constraints=(
            ConstraintSpec(
                name="soc_step",
                raw_name="soc_step_kWh",
                raw_margin_field="raw_soc_margin",
                normalised_margin_field="normalised_soc_margin",
            ),
            ConstraintSpec(
                name="soc_end",
                raw_name="soc_end_kWh",
                raw_margin_field="raw_end_soc_margin",
                normalised_margin_field="normalised_end_soc_margin",
                terminal=True,
            ),
        ),
        type_code=0,
        q_over_p=0.2,
        state_telemetry=StateTelemetry(name="soc_kWh", unit="kWh"),
    ),
    DeviceSpec(
        type_name="heat_pump",
        block_class=BlockHeatPump,
        controllable=True,
        state_field="indoor_temp",
        constraints=(
            ConstraintSpec(
                name="temp_step",
                raw_name="temp_step_degC",
                raw_margin_field="raw_temp_margin",
                normalised_margin_field="normalised_temp_margin",
            ),
            ConstraintSpec(
                name="temp_end",
                raw_name="temp_end_degC",
                raw_margin_field="raw_end_temp_margin",
                normalised_margin_field="normalised_end_temp_margin",
                terminal=True,
            ),
        ),
        type_code=1,
        q_over_p=0.2,
        profile_schema=ProfileSchema(
            group="heat_pump",
            signals=(
                ProfileSignal(
                    "outdoor_temp",
                    "degC",
                    minimum=OUTDOOR_TEMP_MIN_C,
                    maximum=OUTDOOR_TEMP_MAX_C,
                ),
            ),
        ),
        state_telemetry=StateTelemetry(name="indoor_temp_degC", unit="degC"),
    ),
    DeviceSpec(
        type_name="gen",
        block_class=BlockGen,
        controllable=True,
        state_field="previous_generator_power",
        constraints=(
            ConstraintSpec(
                name="gen_ramp",
                raw_name="gen_ramp_kW",
                raw_margin_field="raw_ramp_margin",
                normalised_margin_field="normalised_ramp_margin",
            ),
        ),
        type_code=2,
        q_over_p=0.2,
        state_telemetry=StateTelemetry(name="generator_power_kW", unit="kW"),
    ),
)


def build_profile_requirements(
    agent_configs: list[dict[str, Any]],
    device_specs: tuple[DeviceSpec, ...] = DEVICE_SPECS,
    agent_spec: AgentSpec = AGENT_SPEC,
) -> tuple[ProfileRequirement, ...]:
    """Resolve selected schemas and concrete targets in deterministic order.

    This is ordinary Python build work. The returned tuple contains no block
    classes or environment objects, so the data package does not import the
    device catalog.
    """
    if not isinstance(agent_spec, AgentSpec):
        raise TypeError("agent_spec must be an AgentSpec.")
    if not isinstance(device_specs, tuple) or not device_specs:
        raise TypeError(
            "device_specs must be an explicit tuple with at least one entry."
        )
    if any(not isinstance(spec, DeviceSpec) for spec in device_specs):
        raise TypeError("device_specs must contain only DeviceSpec values.")
    for spec in device_specs:
        if spec.profile_schema is not None and not isinstance(
            spec.profile_schema,
            ProfileSchema,
        ):
            raise TypeError(
                f"DeviceSpec {spec.type_name!r} profile_schema must be a "
                "ProfileSchema or None."
            )
        if (
            spec.profile_schema is not None
            and spec.profile_schema.group != spec.type_name
        ):
            raise ValueError(
                f"DeviceSpec {spec.type_name!r} profile group must match its "
                "type_name."
            )
    specs_by_type = {spec.type_name: spec for spec in device_specs}
    if len(specs_by_type) != len(device_specs):
        raise ValueError("device_specs must use unique type_name values.")

    data_schemas = (
        agent_spec.profile_schema,
        *(spec.profile_schema for spec in device_specs if spec.profile_schema),
    )
    data_groups = tuple(schema.group for schema in data_schemas)
    if len(set(data_groups)) != len(data_groups):
        raise ValueError(
            f"Agent/device profile schemas must use unique groups: {data_groups}."
        )
    if not isinstance(agent_configs, list) or not agent_configs:
        raise TypeError("agent_configs must be a non-empty list.")

    agent_targets: list[ProfileTarget] = []
    device_targets: dict[str, list[ProfileTarget]] = {
        spec.profile_schema.group: []
        for spec in device_specs
        if spec.profile_schema is not None
    }
    used_agent_names: set[str] = set()
    device_index = 0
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
            raise ValueError(f"Duplicate agent_name {agent_name!r}.")
        used_agent_names.add(agent_name)
        agent_targets.append(
            ProfileTarget(
                target_index=agent_index,
                owner_index=agent_index,
                agent_name=agent_name,
                device_name=None,
                scale=_profile_scale(
                    agent_config,
                    agent_spec.profile_schema,
                    f"agent_configs[{agent_index}]",
                ),
            )
        )

        devices = agent_config.get("devices")
        if not isinstance(devices, list) or not devices:
            raise ValueError(
                f"agent_configs[{agent_index}] must define a non-empty devices list."
            )
        used_device_names: set[str] = set()
        for local_index, device_config in enumerate(devices):
            context = f"agent_configs[{agent_index}].devices[{local_index}]"
            if not isinstance(device_config, dict):
                raise TypeError(f"{context} must be a dict.")
            device_type = require_non_empty_string(
                device_config.get("type"), f"{context}.type"
            )
            spec = specs_by_type.get(device_type)
            if spec is None:
                raise ValueError(
                    f"{context} has unsupported type {device_type!r}; expected "
                    f"one of {tuple(specs_by_type)}."
                )
            device_name = require_non_empty_string(
                device_config.get("device_name"), f"{context}.device_name"
            )
            if device_name in used_device_names:
                raise ValueError(
                    f"agent_configs[{agent_index}] has duplicate device_name "
                    f"{device_name!r}."
                )
            used_device_names.add(device_name)

            schema = spec.profile_schema
            if schema is not None:
                device_targets[schema.group].append(
                    ProfileTarget(
                        target_index=device_index,
                        owner_index=agent_index,
                        agent_name=agent_name,
                        device_name=device_name,
                        scale=_profile_scale(device_config, schema, context),
                    )
                )
            device_index += 1

    requirements = [
        ProfileRequirement(
            schema=agent_spec.profile_schema,
            target_kind="agent",
            targets=tuple(agent_targets),
        )
    ]
    for spec in device_specs:
        schema = spec.profile_schema
        if schema is None or not device_targets[schema.group]:
            continue
        telemetry = spec.profile_telemetry
        net_demand_signal = None
        net_demand_sign = 0.0
        if telemetry is not None and telemetry.net_demand_sign != 0.0:
            net_demand_signal = telemetry.signal
            net_demand_sign = telemetry.net_demand_sign
        requirements.append(
            ProfileRequirement(
                schema=schema,
                target_kind="device",
                targets=tuple(device_targets[schema.group]),
                net_demand_signal=net_demand_signal,
                net_demand_sign=net_demand_sign,
            )
        )
    return tuple(requirements)


def _profile_scale(
    config: dict[str, Any],
    schema: ProfileSchema,
    context: str,
) -> float:
    parameter = schema.scale_parameter
    if parameter is None:
        return 1.0
    if parameter not in config:
        raise ValueError(
            f"{context} must define profile scale parameter {parameter!r}."
        )
    value = config[parameter]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{context}.{parameter} must be a finite positive number.")
    with np.errstate(over="ignore", under="ignore"):
        scale = np.float32(value)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(
            f"{context}.{parameter} must remain finite and positive in float32."
        )
    return float(scale)
