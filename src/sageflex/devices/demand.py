"""Demand configuration and physical equations."""

from dataclasses import dataclass
from typing import Any, Mapping, Self

import chex
import jax.numpy as jnp
import numpy as np

from sageflex.envs.types import EnvState

from .types import DeviceNumericBounds


@dataclass(frozen=True, slots=True)
class BlockNonControllableDemand:
    """Stateless demand block with positive net-load convention."""

    peak_power_kW: np.float32

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        dt: float,
        episode_length: int,
        capacity_scale: float,
        default_action_type: str,
    ) -> Self:
        """Build the stateless demand block through the common device hook."""
        peak_power_kW = float(np.float32(float(config.get("peak_power_kW"))))
        del dt, episode_length, capacity_scale, default_action_type
        return cls(peak_power_kW=np.float32(peak_power_kW))

    @staticmethod
    def metadata_values() -> tuple[float, float, float, float]:
        """Return max power, capacity, setpoint, and deadband metadata."""
        return 0.0, 0.0, 0.0, 1.0

    def numeric_bounds(self) -> DeviceNumericBounds:
        """Bound the scaled unitless demand profile by its configured peak."""
        return DeviceNumericBounds(
            net_load_abs_kW=self.peak_power_kW,
            local_cost_abs=np.float32(0.0),
            constraints=(),
        )

    @staticmethod
    def step_batch(
        blocks: tuple["BlockNonControllableDemand", ...],
        global_state: EnvState,
        device_indices: chex.Array,
        profile_values: Mapping[str, chex.Array],
    ) -> jnp.ndarray:
        """Return positive demand contributions as float32 shape ``(N,)``."""
        del blocks, global_state, device_indices
        return jnp.asarray(profile_values["demand"], dtype=jnp.float32)


from sageflex.data.profile_schema import ProfileSchema, ProfileSignal

from .types import DeviceSpec, ProfileTelemetry

DEVICE_SPEC = DeviceSpec(
    type_name="demand",
    block_class=BlockNonControllableDemand,
    controllable=False,
    state_field=None,
    constraints=(),
    type_code=3,
    q_over_p=0.2,
    profile_schema=ProfileSchema(
        group="demand",
        signals=(ProfileSignal("demand", "unitless", minimum=0.0, maximum=1.0),),
        scale_parameter="peak_power_kW",
    ),
    profile_telemetry=ProfileTelemetry(
        signal="demand",
        name="demand_kW",
        unit="kW",
        net_demand_sign=1.0,
    ),
)
