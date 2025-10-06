"""Types for Home Energy Management System"""

from dataclasses import dataclass
from functools import cached_property

import chex
from flax import struct

@struct.dataclass
class HEMSState:
    """
    Data class for the state of the environment.
    """
    t: int         
    "The current time step"

    soc: chex.Array
    "State of charge for each agent's battery"

    substation_power: chex.Array
    "Substation net import trace, used for visualization"

@dataclass
class HEMSParams:
    battery_capacity: float = 10.0
    init_soc_prop: float = 0.5
    charge_eff: float = 0.95
    discharge_eff: float = 0.95
    max_power: float = 3.0
    substation_cap_prop: float = 0.3
    substation_cap_reverse_cap_prop: float = 1

    @cached_property
    def init_soc(self) -> float:
        return self.init_soc_prop * self.battery_capacity
