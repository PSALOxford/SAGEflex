"""Minimal controllable device: lossless storage, one action, one energy state."""

from flax import struct
import jax
import jax.numpy as jnp
import numpy as np

from sageflex.envs import DeviceNumericBounds, DeviceSpec, HEMS, StateTelemetry
from sageflex.devices import DEVICE_SPECS
from sageflex.env_tools.spaces import Box


@struct.dataclass
class StorageStep:
    # All four leaves are float32 scalars for one device, (N,) after vmap.
    next_phys_state: jax.Array  # accepted stored energy, kWh
    net_load_contrib: jax.Array  # meter power, kW; charging is positive
    actual_power: jax.Array     # accepted device power, kW
    raw_cost: jax.Array         # local cost for this interval, GBP


@struct.dataclass
class IdealStorage:
    capacity: jax.Array  # float32 scalar, kWh
    max_power: jax.Array  # float32 scalar, kW
    dt: jax.Array  # float32 scalar, hours
    action_dim: int = struct.field(pytree_node=False, default=1)

    @classmethod
    def from_config(cls, config, *, dt, episode_length, capacity_scale, default_action_type):
        if config.get("action_type", default_action_type) != "continuous":
            raise ValueError("ideal_storage supports continuous actions only.")
        ratings = np.asarray([config["capacity"], config["max_power"]], dtype=np.float32)
        ratings *= np.float32(capacity_scale)
        if not np.all(np.isfinite(ratings) & (ratings > 0)):
            raise ValueError("Storage capacity and max_power must be positive finite float32 values.")
        return cls(jnp.asarray(ratings[0]), jnp.asarray(ratings[1]), jnp.float32(dt))

    def metadata_values(self):
        # Max power, capacity, unused temperature setpoint and deadband.
        return self.max_power, self.capacity, 0.0, 1.0

    def numeric_bounds(self):
        return DeviceNumericBounds(
            net_load_abs_kW=np.float32(self.max_power),
            local_cost_abs=np.float32(0), constraints=(),
        )

    def get_action_space(self):
        return Box(-1.0, 1.0, (1,))

    def initial_state_bounds(self):
        # Initial energy, lower/upper bounds, reset perturbation scale.
        return self.capacity / 2, jnp.float32(0), self.capacity, jnp.float32(0)

    def observe(self, state, device_index, remaining_episode_fraction, profile_values):
        # Resource fraction and urgency; this example has no terminal target.
        return state.stored_energy_kWh[device_index] / self.capacity, jnp.float32(0)

    def step(self, state, raw_action, device_index, profile_values):
        stored_energy = state.stored_energy_kWh[device_index]
        requested_power = self.max_power * jnp.clip(raw_action[0], -1.0, 1.0)
        actual_power = jnp.clip(
            requested_power, -stored_energy / self.dt,
            (self.capacity - stored_energy) / self.dt,
        )
        next_energy = jnp.clip(stored_energy + self.dt * actual_power, 0.0, self.capacity)
        return StorageStep(
            next_phys_state=next_energy,
            net_load_contrib=actual_power,
            actual_power=actual_power,
            raw_cost=jnp.float32(0),
        )


IDEAL_STORAGE_SPEC = DeviceSpec(
    type_name="ideal_storage", block_class=IdealStorage,
    controllable=True, state_field="stored_energy_kWh", constraints=(), type_code=7, q_over_p=0.0,
    state_telemetry=StateTelemetry("stored_energy", "kWh"),
)


class StorageHEMS(HEMS):
    device_specs = (*DEVICE_SPECS, IDEAL_STORAGE_SPEC)


if __name__ == "__main__":
    from types import SimpleNamespace

    block = IdealStorage.from_config(
        dict(capacity=10.0, max_power=2.0), dt=0.25, episode_length=4,
        capacity_scale=1.0, default_action_type="continuous",
    )
    # Isolate the physical equation; a real environment supplies its EnvState.
    state = SimpleNamespace(stored_energy_kWh=jnp.asarray([5.0], dtype=jnp.float32))
    transition = lambda action: block.step(state, action, 0, {})
    action = jnp.asarray([1.0], dtype=jnp.float32)
    eager, compiled = transition(action), jax.jit(transition)(action)
    for left, right in zip(jax.tree.leaves(eager), jax.tree.leaves(compiled), strict=True):
        np.testing.assert_array_equal(left, right)
    batched = jax.jit(jax.vmap(transition))(jnp.asarray([[-1.0], [0.0], [1.0]], dtype=jnp.float32))
    np.testing.assert_allclose(batched.next_phys_state, [4.5, 5.0, 5.5])
    assert batched.net_load_contrib.dtype == jnp.float32
    print("Ideal storage: eager, jit and vmap equations agree.")
