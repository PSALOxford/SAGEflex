"""Passive device used by the dispatch replay test."""

from dataclasses import dataclass
from numbers import Real
from typing import Any, Mapping, Self

import jax
import jax.numpy as jnp
import numpy as np

from sageflex.envs import DeviceNumericBounds, DeviceSpec


@dataclass(frozen=True, slots=True)
class BlockFixedLoad:
    """One constant import-positive load with no action or time-series input."""

    power_kW: np.float32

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
        del dt, episode_length, capacity_scale, default_action_type
        value = config.get("power_kW")
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError("fixed_load power_kW must be a real scalar.")
        power_kW = np.float32(value)
        if not np.isfinite(power_kW) or power_kW < 0.0:
            raise ValueError("fixed_load power_kW must be finite and non-negative.")
        return cls(power_kW=power_kW)

    def metadata_values(self) -> tuple[float, float, float, float]:
        # Max power, unused capacity, temperature setpoint and deadband.
        return float(self.power_kW), 0.0, 0.0, 1.0

    def numeric_bounds(self) -> DeviceNumericBounds:
        return DeviceNumericBounds(
            net_load_abs_kW=self.power_kW,
            local_cost_abs=np.float32(0.0),
            constraints=(),
        )

    @staticmethod
    def step_batch(
        blocks: tuple["BlockFixedLoad", ...],
        global_state: Any,
        device_indices: jax.Array,
        profile_values: Mapping[str, jax.Array],
    ) -> jax.Array:
        del global_state, device_indices, profile_values
        # Positive power means electricity consumed at the home meter.
        return jnp.asarray(
            [block.power_kW for block in blocks], dtype=jnp.float32
        )


FIXED_LOAD_SPEC = DeviceSpec(
    type_name="fixed_load",
    block_class=BlockFixedLoad,
    controllable=False,
    state_field=None,
    constraints=(),
    type_code=5,
    q_over_p=0.0,
)
