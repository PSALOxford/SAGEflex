"""Built-in device specifications in physical execution order."""

from .battery import DEVICE_SPEC as BATTERY_SPEC
from .demand import DEVICE_SPEC as DEMAND_SPEC
from .generator import DEVICE_SPEC as GENERATOR_SPEC
from .heat_pump import DEVICE_SPEC as HEAT_PUMP_SPEC
from .solar import DEVICE_SPEC as SOLAR_SPEC

DEVICE_SPECS = (
    DEMAND_SPEC,
    SOLAR_SPEC,
    BATTERY_SPEC,
    HEAT_PUMP_SPEC,
    GENERATOR_SPEC,
)
