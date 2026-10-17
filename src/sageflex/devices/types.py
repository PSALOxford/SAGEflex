"""Device step outputs and physical constraint bounds."""

import operator
from dataclasses import dataclass
from typing import Any

import chex
import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from sageflex.data.profile_schema import ProfileSchema


@dataclass(frozen=True, slots=True)
class ConstraintNumericBounds:
    """Maximum non-negative violation for one named device constraint."""

    name: str
    raw_violation_max: np.float32
    normalised_violation_max: np.float32


@dataclass(frozen=True, slots=True)
class DeviceNumericBounds:
    """Conservative one-step bounds for one configured device.

    ``net_load_abs_kW`` bounds ``abs(net_load_contrib)``.
    ``local_cost_abs`` bounds ``abs(raw_cost)`` after applying ``dt`` and uses
    the same monetary unit as agent tariff accounting. ``constraints`` gives
    the largest possible ``relu(margin)`` in the exact ``DeviceSpec`` order.
    Every value is an exact float32 host scalar covering every valid state,
    action, and profile value.
    """

    net_load_abs_kW: np.float32
    local_cost_abs: np.float32
    constraints: tuple[ConstraintNumericBounds, ...]


@struct.dataclass
class BlockStepResult:
    """Outputs of the built-in scalar-state devices.

    Custom blocks can define their own result PyTree with the four accounting
    fields below and the margins declared by their DeviceSpec. They need not
    add fields to this built-in result type.
    """

    # One float32 scalar per device; vmap produces (N_group,).
    next_phys_state: chex.Array
    # Import-positive scalar contribution in kW.
    net_load_contrib: chex.Numeric = 0.0
    actual_power: chex.Numeric = 0.0
    raw_cost: chex.Numeric = 0.0
    # Signed physical margins use one convention: positive means violated.
    raw_soc_margin: chex.Numeric = 0.0
    raw_end_soc_margin: chex.Numeric = 0.0
    raw_temp_margin: chex.Numeric = 0.0
    raw_end_temp_margin: chex.Numeric = 0.0
    raw_ramp_margin: chex.Numeric = 0.0
    normalised_soc_margin: chex.Numeric = 0.0
    normalised_end_soc_margin: chex.Numeric = 0.0
    normalised_temp_margin: chex.Numeric = 0.0
    normalised_end_temp_margin: chex.Numeric = 0.0
    normalised_ramp_margin: chex.Numeric = 0.0


def _combine_two_sided_margin(
    first_margin: chex.Array,
    second_margin: chex.Array,
) -> chex.Array:
    """Combine lower/upper margins while preserving simultaneous violation."""
    violation = jax.nn.relu(first_margin) + jax.nn.relu(second_margin)
    return jnp.where(
        violation > 0.0,
        violation,
        jnp.maximum(first_margin, second_margin),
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


@dataclass(frozen=True, slots=True, eq=False)
class StateTelemetry:
    """Publish one controllable device's physical state as standard telemetry."""

    name: str
    unit: str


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
        object.__setattr__(self, "net_demand_sign", float(self.net_demand_sign))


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
        object.__setattr__(self, "type_code", int(operator.index(self.type_code)))
        object.__setattr__(self, "q_over_p", float(np.float32(float(self.q_over_p))))
