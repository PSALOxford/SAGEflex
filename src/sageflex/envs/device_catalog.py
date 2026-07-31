"""Explicit device protocol used by the JAX environment coordinator."""

from dataclasses import dataclass
from typing import Any

from .env_blocks import (
    BlockBattery,
    BlockGen,
    BlockHeatPump,
    BlockNonControllableDemand,
    BlockNonControllableSolar,
)


@dataclass(frozen=True, slots=True, eq=False)
class ConstraintSpec:
    """Map one trainer-facing constraint to fields in ``BlockStepResult``."""

    name: str
    raw_name: str
    raw_margin_result_field: str
    normalised_margin_result_field: str
    terminal: bool = False


@dataclass(frozen=True, slots=True, eq=False)
class DeviceSpec:
    """Static execution metadata for one homogeneous device batch."""

    type_name: str
    block_cls: type[Any]
    controllable: bool
    state_field: str | None
    constraints: tuple[ConstraintSpec, ...]
    type_code: int
    q_over_p: float


DEVICE_SPECS: tuple[DeviceSpec, ...] = (
    DeviceSpec(
        type_name="demand",
        block_cls=BlockNonControllableDemand,
        controllable=False,
        state_field=None,
        constraints=(),
        type_code=3,
        q_over_p=0.2,
    ),
    DeviceSpec(
        type_name="solar",
        block_cls=BlockNonControllableSolar,
        controllable=False,
        state_field=None,
        constraints=(),
        type_code=4,
        q_over_p=0.2,
    ),
    DeviceSpec(
        type_name="battery",
        block_cls=BlockBattery,
        controllable=True,
        state_field="soc",
        constraints=(
            ConstraintSpec(
                name="soc_step",
                raw_name="soc_step_kWh",
                raw_margin_result_field="raw_soc_margin",
                normalised_margin_result_field="normalised_soc_margin",
            ),
            ConstraintSpec(
                name="soc_end",
                raw_name="soc_end_kWh",
                raw_margin_result_field="raw_end_soc_margin",
                normalised_margin_result_field="normalised_end_soc_margin",
                terminal=True,
            ),
        ),
        type_code=0,
        q_over_p=0.2,
    ),
    DeviceSpec(
        type_name="heat_pump",
        block_cls=BlockHeatPump,
        controllable=True,
        state_field="indoor_temp",
        constraints=(
            ConstraintSpec(
                name="temp_step",
                raw_name="temp_step_degC",
                raw_margin_result_field="raw_temp_margin",
                normalised_margin_result_field="normalised_temp_margin",
            ),
            ConstraintSpec(
                name="temp_end",
                raw_name="temp_end_degC",
                raw_margin_result_field="raw_end_temp_margin",
                normalised_margin_result_field="normalised_end_temp_margin",
                terminal=True,
            ),
        ),
        type_code=1,
        q_over_p=0.2,
    ),
    DeviceSpec(
        type_name="gen",
        block_cls=BlockGen,
        controllable=True,
        state_field="gen_p_prev",
        constraints=(
            ConstraintSpec(
                name="gen_ramp",
                raw_name="gen_ramp_kW",
                raw_margin_result_field="raw_ramp_margin",
                normalised_margin_result_field="normalised_ramp_margin",
            ),
        ),
        type_code=2,
        q_over_p=0.2,
    ),
)
