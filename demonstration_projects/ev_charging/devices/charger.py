"""An EV can charge only between arrival and departure."""

from flax import struct
import jax
import jax.numpy as jnp
import numpy as np

from sageflex.data import ProfileSchema, ProfileSignal
from sageflex.devices.types import (
    BlockStepResult, ConstraintNumericBounds, ConstraintSpec, DeviceNumericBounds,
    DeviceSpec, StateTelemetry,
)
from sageflex.env_tools.spaces import Box


@struct.dataclass
class Charger:
    capacity: jax.Array
    max_power: jax.Array
    dt: jax.Array
    action_dim: int = struct.field(pytree_node=False, default=1)

    @classmethod
    def from_config(cls, config, *, dt, episode_length, capacity_scale, default_action_type):
        return cls(
            jnp.float32(config["capacity"] * capacity_scale),
            jnp.float32(config["max_power"] * capacity_scale),
            jnp.float32(dt),
        )

    def get_action_space(self):
        return Box(-1.0, 1.0, (1,))

    def metadata_values(self):
        return self.max_power, self.capacity, 0.0, 1.0

    def numeric_bounds(self):
        return DeviceNumericBounds(
            np.float32(self.max_power), np.float32(0),
            (ConstraintNumericBounds("departure_soc", np.float32(self.capacity), np.float32(1)),),
        )

    def initial_state_bounds(self):
        return jnp.float32(0), jnp.float32(0), self.capacity, jnp.float32(0)

    def observe(self, state, device_index, remaining_episode_fraction, profile_values):
        fraction = state.stored_energy_kWh[device_index] / self.capacity
        hour = state.t * self.dt
        departure = profile_values["departure"]
        connected = (profile_values["arrival"] <= hour) & (hour < departure)
        deficit = jnp.maximum(profile_values["end_soc_requirement"] - fraction, 0)
        hours_left = jnp.maximum(departure - hour, self.dt)
        urgency = deficit * self.capacity / (hours_left * self.max_power)
        return jnp.where(connected, fraction, 0.0), jnp.where(connected, urgency, 0.0)

    def step(self, state, raw_action, device_index, profile_values):
        energy = state.stored_energy_kWh[device_index]
        requested_kW = self.max_power * jnp.clip((raw_action[0] + 1) / 2, 0, 1)
        hour = state.t * self.dt
        departure = profile_values["departure"]
        connected = (profile_values["arrival"] <= hour) & (hour < departure)
        power = jnp.where(connected, jnp.minimum(requested_kW, (self.capacity - energy) / self.dt), 0.0)
        next_energy = energy + power * self.dt
        required = profile_values["end_soc_requirement"] * self.capacity
        margin = jnp.where(hour + self.dt == departure, required - next_energy, 0.0)
        return BlockStepResult(
            next_phys_state=next_energy,
            raw_end_soc_margin=margin, normalised_end_soc_margin=margin / self.capacity,
            net_load_contrib=power, actual_power=power, raw_cost=jnp.float32(0),
        )


CHARGER = DeviceSpec(
    type_name="charger", block_class=Charger, controllable=True,
    state_field="stored_energy_kWh", type_code=7, q_over_p=0.0,
    profile_schema=ProfileSchema(
        group="charger",
        signals=(
            ProfileSignal("arrival", "h", 0, 23),
            ProfileSignal("departure", "h", 1, 24),
            ProfileSignal("init_soc", "unitless", 0, 1),
            ProfileSignal("end_soc_requirement", "unitless", 0, 1),
        ),
    ),
    constraints=(ConstraintSpec(
        name="departure_soc", raw_name="departure_shortfall_kWh",
        raw_margin_field="raw_end_soc_margin", normalised_margin_field="normalised_end_soc_margin",
    ),),
    state_telemetry=StateTelemetry("ev_energy", "kWh"),
)
