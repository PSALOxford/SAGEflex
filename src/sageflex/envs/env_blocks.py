"""Typed device physics blocks used by grid environment execution."""

from dataclasses import dataclass
from typing import Any, Mapping, Self

import chex
from flax import struct
import jax
import jax.numpy as jnp
import numpy as np

from ..jaxmarl_util.spaces import Box, Discrete
from .tools.device_builders import (
    _generator_maximum_fuel_cost,
    build_battery,
    build_demand,
    build_generator,
    build_heat_pump,
    build_solar,
)
from .tools.numerics import float32_product_upper_bound
from .types import EnvState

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
        """Build one validated device from researcher configuration."""
        return build_demand(
            cls,
            config,
            dt=dt,
            episode_length=episode_length,
            capacity_scale=capacity_scale,
            default_action_type=default_action_type,
        )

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


@dataclass(frozen=True, slots=True)
class BlockNonControllableSolar:
    """Stateless solar block with negative net-load convention."""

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
        """Build one validated device from researcher configuration."""
        return build_solar(
            cls,
            config,
            dt=dt,
            episode_length=episode_length,
            capacity_scale=capacity_scale,
            default_action_type=default_action_type,
        )

    @staticmethod
    def metadata_values() -> tuple[float, float, float, float]:
        """Return max power, capacity, setpoint, and deadband metadata."""
        return 0.0, 0.0, 0.0, 1.0

    def numeric_bounds(self) -> DeviceNumericBounds:
        """Bound the scaled unitless solar profile by its configured peak."""
        return DeviceNumericBounds(
            net_load_abs_kW=self.peak_power_kW,
            local_cost_abs=np.float32(0.0),
            constraints=(),
        )

    @staticmethod
    def step_batch(
        blocks: tuple["BlockNonControllableSolar", ...],
        global_state: EnvState,
        device_indices: chex.Array,
        profile_values: Mapping[str, chex.Array],
    ) -> jnp.ndarray:
        """Return negative solar contributions as float32 shape ``(N,)``."""
        del blocks, global_state, device_indices
        return -jnp.asarray(profile_values["solar"], dtype=jnp.float32)


# =============================================================================
# Battery Block
# =============================================================================
def interpretable_efficiency_curve(
    x: chex.Array,
    eta_1: float,
    eta_0: float,
    k: float,
) -> chex.Array:
    """
    Args:
        x: normalized power in [-1, 1]
        eta_1: actual efficiency at full load (absolute x equals 1)
        eta_0: actual efficiency close to zero power (absolute x approaches 0)
        k: decay-shape parameter; larger k keeps efficiency high over a wider range

    Returns:
        Efficiency curve
    """
    # Use the absolute value so the curve is symmetric for charge and discharge.
    x_abs = jnp.abs(x)

    # Apply the closed-form curve so x=1 maps to eta_1 and x=0 maps to eta_0.
    numerator = -jnp.expm1(-k * x_abs)
    denominator = -jnp.expm1(-k)

    ratio = jnp.clip(numerator / denominator, 0.0, 1.0)
    # Evaluate from the nearest endpoint. The equivalent single expression
    # ``eta_0 + (eta_1 - eta_0) * ratio`` can cancel to zero when eta_1 is
    # small and ratio is close to one.
    eta_percent = jnp.where(
        ratio <= 0.5,
        eta_0 + (eta_1 - eta_0) * ratio,
        eta_1 + (eta_0 - eta_1) * (1.0 - ratio),
    )
    percent_to_fraction = jnp.asarray(0.01, dtype=jnp.float32)
    efficiency = (
        jnp.clip(eta_percent, 0.0, 100.0) * percent_to_fraction
    )
    # The curve is an interpolation between its configured endpoints. This
    # clamp makes that physical range exact after accelerator arithmetic.
    lower = jnp.minimum(eta_0, eta_1) * percent_to_fraction
    upper = jnp.maximum(eta_0, eta_1) * percent_to_fraction
    return jnp.clip(efficiency, lower, upper)


@struct.dataclass
class BlockBattery:
    """Battery storage with optional nonlinear efficiency.

    The state field ``soc`` stores energy in kWh, not a fraction. Requested
    power is in kW: positive charges the battery; negative discharges it.
    With constant efficiency, charging at 1 kW for ``dt=0.25`` hours adds
    ``0.25 * charge_eff`` kWh before capacity clipping.
    """

    # Physical parameters are array leaves so compatible batteries can be batched.
    battery_capacity: chex.Array
    max_power: chex.Array
    end_soc_target: chex.Array
    # Construction-only float32 vectors with shape (2,) in DeviceSpec order.
    raw_violation_bounds: chex.Array
    normalised_violation_bounds: chex.Array
    charge_eff: float = 0.95
    discharge_eff: float = 0.95
    # Degradation cost per unit of energy throughput (based on OPLEM).
    deg_cost_coeff: float = 0.005

    # --- Nonlinear Efficiency Mode ---
    use_nonlinear_efficiency: bool = struct.field(
        pytree_node=False, default=False
    )
    eta_1_chg: float = 90.0
    eta_0_chg: float = 30.0
    k_chg: float = 5.0
    eta_1_dis: float = 90.0
    eta_0_dis: float = 40.0
    k_dis: float = 5.0

    # --- Configuration ---
    dt: float = struct.field(pytree_node=False, default=0.5)
    episode_length: int = struct.field(pytree_node=False, default=48)
    action_dim: int = struct.field(pytree_node=False, default=1)
    discrete_action_bins: int = struct.field(pytree_node=False, default=5)
    action_type: str = struct.field(pytree_node=False, default="continuous")
    # Adjust only the realised device transition; margins keep the request.
    device_safe_clipping: bool = struct.field(pytree_node=False, default=True)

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
        """Build one validated device from researcher configuration."""
        return build_battery(
            cls,
            config,
            dt=dt,
            episode_length=episode_length,
            capacity_scale=capacity_scale,
            default_action_type=default_action_type,
        )

    def initial_state_bounds(
        self,
    ) -> tuple[chex.Array, chex.Array, chex.Array, chex.Array]:
        """Return float32 scalar initial, bounds, and perturbation scale."""
        initial = jnp.asarray(self.end_soc_target, dtype=jnp.float32)
        lower = jnp.asarray(0.0, dtype=jnp.float32)
        upper = jnp.asarray(self.battery_capacity, dtype=jnp.float32)
        perturb_scale = jnp.asarray(0.5, dtype=jnp.float32)
        return initial, lower, upper, perturb_scale

    def observe(
        self,
        global_state: EnvState,
        device_index: int,
        remaining_episode_fraction: chex.Numeric,
        profile_values: Mapping[str, chex.Array],
    ) -> tuple[chex.Array, chex.Array]:
        """Return float32 scalar normalized resource and terminal urgency."""
        del profile_values
        soc = jnp.asarray(global_state.soc[device_index], dtype=jnp.float32)
        capacity = jnp.asarray(self.battery_capacity, dtype=jnp.float32)
        target = jnp.asarray(self.end_soc_target, dtype=jnp.float32)
        remaining = jnp.asarray(remaining_episode_fraction, dtype=jnp.float32)
        resource = soc / capacity
        urgency = (target - soc) / remaining / (capacity / 2.0)
        return resource.astype(jnp.float32), urgency.astype(jnp.float32)

    def metadata_values(
        self,
    ) -> tuple[chex.Array, chex.Array, float, float]:
        """Return max power, capacity, setpoint, and deadband metadata."""
        return self.max_power, self.battery_capacity, 0.0, 1.0

    def numeric_bounds(self) -> DeviceNumericBounds:
        """Return meter, local-cost, and named violation maxima."""
        maximum_power = float(self.max_power)
        return DeviceNumericBounds(
            net_load_abs_kW=np.float32(maximum_power),
            local_cost_abs=float32_product_upper_bound(
                "battery maximum local cost",
                maximum_power,
                self.deg_cost_coeff,
                self.dt,
            ),
            constraints=(
                ConstraintNumericBounds(
                    "soc_step",
                    np.float32(self.raw_violation_bounds[0]),
                    np.float32(self.normalised_violation_bounds[0]),
                ),
                ConstraintNumericBounds(
                    "soc_end",
                    np.float32(self.raw_violation_bounds[1]),
                    np.float32(self.normalised_violation_bounds[1]),
                ),
            ),
        )

    def get_action_space(self):
        if self.action_type == "discrete":
            return Discrete(self.discrete_action_bins)
        if self.action_type == "continuous":
            return Box(-1, 1, (self.action_dim,))
        raise ValueError(f"Unsupported battery action_type={self.action_type!r}.")

    def decode_action(self, raw_action: chex.Array) -> chex.Array:
        if self.action_type == "continuous":
            control_signal = jnp.clip(raw_action, -1.0, 1.0)
        elif self.action_type == "discrete":
            act_float = raw_action.astype(jnp.float32)
            control_signal = (act_float / (self.discrete_action_bins - 1)) * 2.0 - 1.0
            control_signal = jnp.clip(control_signal, -1.0, 1.0)
        else:
            raise ValueError(
                f"Unsupported battery action_type={self.action_type!r}."
            )
        return control_signal * self.max_power

    def step(
        self,
        global_state: EnvState,
        raw_action: jnp.ndarray,
        device_index: int,
        profile_values: Mapping[str, chex.Array],
    ) -> BlockStepResult:
        """Decode one policy action, then execute the physical battery model."""
        requested_power_kW = self.decode_action(raw_action)
        return self.step_from_requested_power(
            global_state,
            requested_power_kW,
            device_index,
            profile_values,
        )

    def step_from_requested_power(
        self,
        global_state: EnvState,
        requested_power_kW: jnp.ndarray,
        device_index: int,
        profile_values: Mapping[str, chex.Array],
    ) -> BlockStepResult:
        """Return physical state, meter contribution, cost, and margins."""
        del profile_values
        # 1. Physics: Calculate Next SoC
        soc = global_state.soc[device_index]

        is_final_transition = global_state.t >= self.episode_length - 1

        target_power = requested_power_kW

        if self.use_nonlinear_efficiency:
            x_normalized = target_power / self.max_power
            chg_eff = interpretable_efficiency_curve(
                x_normalized,
                self.eta_1_chg,
                self.eta_0_chg,
                self.k_chg,
            )
            dis_eff = interpretable_efficiency_curve(
                x_normalized,
                self.eta_1_dis,
                self.eta_0_dis,
                self.k_dis,
            )
            eff = jnp.where(target_power >= 0, chg_eff, 1.0 / dis_eff)
        else:
            eff = jnp.where(target_power >= 0, self.charge_eff, 1.0 / self.discharge_eff)
        energy_delta = target_power * eff * self.dt

        new_soc_unclipped = soc + energy_delta

        if self.device_safe_clipping:
            # Clip the small energy delta before adding it to a potentially
            # large SoC. Recovering power from two rounded state values can
            # otherwise amplify float32 cancellation beyond ``max_power``.
            accepted_energy_delta = jnp.clip(
                energy_delta,
                -soc,
                self.battery_capacity - soc,
            )
            new_soc = jnp.clip(
                soc + accepted_energy_delta,
                0.0,
                self.battery_capacity,
            )
            recovered_power = accepted_energy_delta / self.dt / eff
            actual_power = jnp.clip(
                recovered_power,
                jnp.minimum(target_power, 0.0),
                jnp.maximum(target_power, 0.0),
            )
        else:
            # With device-local clipping disabled, the requested transition
            # and commanded meter power are applied directly.
            new_soc = new_soc_unclipped
            actual_power = target_power

        # Battery charging is positive net load; discharging is negative.
        net_load_local = actual_power.sum()

        # Grid import/export is accounted for once at the logical-agent meter.
        deg_cost = jnp.abs(actual_power) * self.deg_cost_coeff * self.dt

        upper_margin = new_soc_unclipped - self.battery_capacity
        lower_margin = -new_soc_unclipped
        soc_margin = _combine_two_sided_margin(
            upper_margin,
            lower_margin,
        )

        # The terminal constraint is active only on the final transition.
        end_soc_margin = (self.end_soc_target - new_soc) * is_final_transition
        # A zero end target is physically valid. Use capacity only for that
        # exact case; positive targets retain the established normalization.
        end_soc_scale = jnp.where(
            self.end_soc_target > 0.0,
            self.end_soc_target,
            self.battery_capacity,
        )
        phys_soc_margin = soc_margin.mean().astype(jnp.float32)
        phys_end_soc_margin = end_soc_margin.mean().astype(jnp.float32)
        norm_soc_margin = (
            soc_margin / self.max_power / self.episode_length
        ).mean().astype(jnp.float32)
        norm_end_soc_margin = (
            end_soc_margin / end_soc_scale
        ).mean().astype(jnp.float32)

        return BlockStepResult(
            next_phys_state=new_soc.squeeze(),
            net_load_contrib=net_load_local,
            actual_power=jnp.sum(actual_power, dtype=jnp.float32),
            raw_cost=jnp.sum(deg_cost, dtype=jnp.float32),
            raw_soc_margin=phys_soc_margin,
            raw_end_soc_margin=phys_end_soc_margin,
            normalised_soc_margin=norm_soc_margin,
            normalised_end_soc_margin=norm_end_soc_margin,
        )


# =============================================================================
# Generator Block
# =============================================================================

@struct.dataclass
class BlockGen:
    """Dispatchable generator with output and ramp dynamics."""

    # --- Physical Parameters ---
    p_min: chex.Array
    p_max: chex.Array
    ramp_up: chex.Array
    ramp_down: chex.Array
    ramp_normalisation: chex.Array  # float32 scalar, precomputed on the host
    # Construction-only float32 vectors with shape (1,) in DeviceSpec order.
    raw_violation_bounds: chex.Array
    normalised_violation_bounds: chex.Array

    # Economics
    # Near the mean Agile export price to avoid trivial always-on generation.
    cost_coeff_linear: float = 0.0916
    cost_coeff_quad: float = 0.01

    # --- Configuration ---
    dt: float = struct.field(pytree_node=False, default=0.5)
    episode_length: int = struct.field(pytree_node=False, default=48)
    action_dim: int = struct.field(pytree_node=False, default=1)
    discrete_action_bins: int = struct.field(pytree_node=False, default=5)
    action_type: str = struct.field(pytree_node=False, default="continuous")
    # Adjust only the realised device transition; margins keep the request.
    device_safe_clipping: bool = struct.field(pytree_node=False, default=True)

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
        """Build one validated device from researcher configuration."""
        return build_generator(
            cls,
            config,
            dt=dt,
            episode_length=episode_length,
            capacity_scale=capacity_scale,
            default_action_type=default_action_type,
        )

    def initial_state_bounds(
        self,
    ) -> tuple[chex.Array, chex.Array, chex.Array, chex.Array]:
        """Return float32 scalar initial, bounds, and perturbation scale."""
        lower = jnp.asarray(self.p_min, dtype=jnp.float32)
        upper = jnp.asarray(self.p_max, dtype=jnp.float32)
        perturb_scale = jnp.asarray(1.0, dtype=jnp.float32)
        return lower, lower, upper, perturb_scale

    def observe(
        self,
        global_state: EnvState,
        device_index: int,
        remaining_episode_fraction: chex.Numeric,
        profile_values: Mapping[str, chex.Array],
    ) -> tuple[chex.Array, chex.Array]:
        """Return float32 scalar normalized output and zero urgency."""
        del remaining_episode_fraction, profile_values
        current_power = jnp.asarray(
            global_state.previous_generator_power[device_index],
            dtype=jnp.float32,
        )
        p_max = jnp.asarray(self.p_max, dtype=jnp.float32)
        resource = current_power / p_max
        urgency = jnp.asarray(0.0, dtype=jnp.float32)
        return resource.astype(jnp.float32), urgency

    def metadata_values(
        self,
    ) -> tuple[chex.Array, chex.Array, float, float]:
        """Return max power, capacity, setpoint, and deadband metadata."""
        return self.p_max, self.p_max, 0.0, 1.0

    def numeric_bounds(self) -> DeviceNumericBounds:
        """Return meter, local-cost, and named violation maxima."""
        maximum_power = float(self.p_max)
        return DeviceNumericBounds(
            net_load_abs_kW=np.float32(maximum_power),
            local_cost_abs=_generator_maximum_fuel_cost(
                maximum_power,
                self.cost_coeff_linear,
                self.cost_coeff_quad,
                self.dt,
            ),
            constraints=(
                ConstraintNumericBounds(
                    "gen_ramp",
                    np.float32(self.raw_violation_bounds[0]),
                    np.float32(self.normalised_violation_bounds[0]),
                ),
            ),
        )

    def get_action_space(self):
        if self.action_type == "discrete":
            return Discrete(self.discrete_action_bins)
        if self.action_type == "continuous":
            return Box(-1, 1, (self.action_dim,))
        raise ValueError(
            f"Unsupported generator action_type={self.action_type!r}."
        )

    def decode_action(self, raw_action: chex.Array) -> chex.Array:
        if self.action_type == "continuous":
            sig = jnp.clip(raw_action, -1.0, 1.0)
        elif self.action_type == "discrete":
            sig = (
                raw_action.astype(jnp.float32) / (self.discrete_action_bins - 1)
            ) * 2.0 - 1.0
        else:
            raise ValueError(
                f"Unsupported generator action_type={self.action_type!r}."
            )

        sig_01 = (sig + 1.0) / 2.0
        target_p = self.p_min + sig_01 * (self.p_max - self.p_min)
        # Preserve the configured endpoints despite float32 add/sub rounding.
        return jnp.clip(target_p, self.p_min, self.p_max)

    def step(
        self,
        global_state: EnvState,
        raw_action: jnp.ndarray,
        device_index: int,
        profile_values: Mapping[str, chex.Array],
    ) -> BlockStepResult:
        """Decode one policy action, then execute the physical generator model."""
        requested_power_kW = self.decode_action(raw_action)
        return self.step_from_requested_power(
            global_state,
            requested_power_kW,
            device_index,
            profile_values,
        )

    def step_from_requested_power(
        self,
        global_state: EnvState,
        requested_power_kW: jnp.ndarray,
        device_index: int,
        profile_values: Mapping[str, chex.Array],
    ) -> BlockStepResult:
        """Execute the generator model from its requested electrical power."""
        del profile_values
        # 1. Physics: Calculate Next Power
        current_power = global_state.previous_generator_power[device_index]

        target_p = requested_power_kW

        delta_req = target_p - current_power

        if self.device_safe_clipping:
            delta_clipped = jnp.clip(
                delta_req,
                -self.ramp_down * self.p_max * self.dt,
                self.ramp_up * self.p_max * self.dt,
            )
            next_p_phys = current_power + delta_clipped
            next_p = jnp.clip(next_p_phys, self.p_min, self.p_max)
        else:
            next_p = target_p

        # 2. Net Load Calculation (Generator reduces load)
        actual_power_gen = next_p
        # Generator output reduces net load.
        net_load_local = -actual_power_gen.sum()

        # Grid import/export is accounted for once at the logical-agent meter.
        # Multiply each coefficient by power before adding. This avoids both
        # ``p**2`` overflow and overflow from adding two large coefficients
        # when the reachable power itself is small.
        # NVIDIA fast division can make the exact endpoint ``p_max / p_max``
        # one ULP larger than one. The physical generation fraction is closed
        # on [0, 1], so enforce that domain before evaluating quadratic cost.
        normalised_power = jnp.clip(
            actual_power_gen / self.p_max,
            0.0,
            1.0,
        )
        linear_cost = (
            actual_power_gen * self.cost_coeff_linear * self.dt
        )
        quadratic_cost = (
            actual_power_gen
            * self.cost_coeff_quad
            * normalised_power
            * self.dt
        )
        fuel_cost = linear_cost + quadratic_cost

        # Positive margin means the requested change exceeds either ramp limit.
        # Monitoring is independent of device-local clipping: researchers can
        # compare the requested ramp violation under either transition model.
        ramp_margin = _combine_two_sided_margin(
            delta_req - self.ramp_up * self.p_max * self.dt,
            -delta_req - self.ramp_down * self.p_max * self.dt,
        )
        phys_ramp_margin = ramp_margin.mean().astype(jnp.float32)
        norm_ramp_margin = (
            ramp_margin / self.ramp_normalisation
        ).mean().astype(jnp.float32)

        return BlockStepResult(
            next_phys_state=next_p.squeeze(),
            net_load_contrib=net_load_local,
            actual_power=jnp.sum(actual_power_gen, dtype=jnp.float32),
            raw_cost=jnp.sum(fuel_cost).astype(jnp.float32),
            raw_ramp_margin=phys_ramp_margin,
            normalised_ramp_margin=norm_ramp_margin,
        )



@struct.dataclass
class BlockHeatPump:
    """First-order discrete RC model for single-zone thermal dynamics."""

    # Thermal parameters at the reference power rating.
    c_th: float = 2.0       # [kWh/degC], reference value at p_rated_ref
    r_th: float = 2.0       # [degC/kW], reference value at p_rated_ref
    p_rated: float = 5.6    # [kW] electrical rated power
    p_rated_ref: float = 5.6  # [kW] reference power where c_th/r_th are defined
    cop: float = 2.25       # [-]
    theta_r: float = 20   # [degC] comfort setpoint
    end_temp_target: float = 20 # [degC] end of episode comfort target
    deadband: float = 1   # [degC]
    # Degradation cost per unit of energy throughput (based on OPLEM).
    deg_cost_coeff: float = 0.005
    # Reachable electrical power after device-local clipping. This is a
    # dynamic scalar because it varies with each device's RC parameters and
    # must not split otherwise batch-compatible heat pumps.
    max_actual_power: float = 5.6
    # Precomputed float32 scalars for
    # ``T_next = beta*T + alpha*T_out + power_gain*P``.
    thermal_alpha: chex.Array = struct.field(
        default_factory=lambda: jnp.asarray(0.125, dtype=jnp.float32)
    )
    thermal_beta: chex.Array = struct.field(
        default_factory=lambda: jnp.asarray(0.875, dtype=jnp.float32)
    )
    power_to_temperature: chex.Array = struct.field(
        default_factory=lambda: jnp.asarray(0.5625, dtype=jnp.float32)
    )
    # Construction-only float32 vectors with shape (2,) in DeviceSpec order.
    raw_violation_bounds: chex.Array = struct.field(
        default_factory=lambda: jnp.zeros((2,), dtype=jnp.float32)
    )
    normalised_violation_bounds: chex.Array = struct.field(
        default_factory=lambda: jnp.zeros((2,), dtype=jnp.float32)
    )

    # --- Configuration ---
    dt: float = struct.field(pytree_node=False, default=0.5)
    episode_length: int = struct.field(pytree_node=False, default=48)
    action_dim: int = struct.field(pytree_node=False, default=1)
    discrete_action_bins: int = struct.field(pytree_node=False, default=5)
    action_type: str = struct.field(pytree_node=False, default="continuous")
    # Adjust only the realised device transition; margins keep the request.
    device_safe_clipping: bool = struct.field(pytree_node=False, default=True)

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
        """Build one validated device from researcher configuration."""
        return build_heat_pump(
            cls,
            config,
            dt=dt,
            episode_length=episode_length,
            capacity_scale=capacity_scale,
            default_action_type=default_action_type,
        )

    def initial_state_bounds(
        self,
    ) -> tuple[chex.Array, chex.Array, chex.Array, chex.Array]:
        """Return float32 scalar initial, bounds, and perturbation scale."""
        setpoint = jnp.asarray(self.theta_r, dtype=jnp.float32)
        deadband = jnp.asarray(self.deadband, dtype=jnp.float32)
        perturb_scale = jnp.asarray(0.5, dtype=jnp.float32)
        return (
            setpoint,
            setpoint - deadband,
            setpoint + deadband,
            perturb_scale,
        )

    def observe(
        self,
        global_state: EnvState,
        device_index: int,
        remaining_episode_fraction: chex.Numeric,
        profile_values: Mapping[str, chex.Array],
    ) -> tuple[chex.Array, chex.Array]:
        """Return float32 scalar normalized temperature and terminal urgency."""
        del profile_values
        indoor_temp = jnp.asarray(
            global_state.indoor_temp[device_index],
            dtype=jnp.float32,
        )
        setpoint = jnp.asarray(self.theta_r, dtype=jnp.float32)
        deadband = jnp.asarray(self.deadband, dtype=jnp.float32)
        target = jnp.asarray(self.end_temp_target, dtype=jnp.float32)
        remaining = jnp.asarray(remaining_episode_fraction, dtype=jnp.float32)
        denominator = deadband
        resource = (indoor_temp - setpoint) / denominator
        urgency = (target - indoor_temp) / remaining / denominator
        return resource.astype(jnp.float32), urgency.astype(jnp.float32)

    def metadata_values(
        self,
    ) -> tuple[float, float, float, float]:
        """Return max power, capacity, setpoint, and deadband metadata."""
        return self.p_rated, self.p_rated, self.theta_r, self.deadband

    def numeric_bounds(self) -> DeviceNumericBounds:
        """Return meter, local-cost, and named violation maxima."""
        maximum_power = float(self.max_actual_power)
        return DeviceNumericBounds(
            net_load_abs_kW=np.float32(maximum_power),
            local_cost_abs=float32_product_upper_bound(
                "heat-pump maximum local cost",
                maximum_power,
                self.deg_cost_coeff,
                self.dt,
            ),
            constraints=(
                ConstraintNumericBounds(
                    "temp_step",
                    np.float32(self.raw_violation_bounds[0]),
                    np.float32(self.normalised_violation_bounds[0]),
                ),
                ConstraintNumericBounds(
                    "temp_end",
                    np.float32(self.raw_violation_bounds[1]),
                    np.float32(self.normalised_violation_bounds[1]),
                ),
            ),
        )

    def get_action_space(self):
        if self.action_type == "discrete":
            return Discrete(self.discrete_action_bins)
        if self.action_type == "continuous":
            return Box(-1, 1, (self.action_dim,))
        raise ValueError(
            f"Unsupported heat-pump action_type={self.action_type!r}."
        )

    def decode_action(self, raw_action: chex.Array) -> chex.Array:
        """
        Maps raw action to electrical heat-pump power in [0, p_rated].
        Continuous: raw in [-1, 1] -> duty in [0, 1]
        Discrete:   bin in {0 ... discrete_action_bins-1} -> duty in [0, 1]
        """
        if self.action_type == "continuous":
            sig = jnp.clip(raw_action, -1.0, 1.0)
        elif self.action_type == "discrete":
            sig = (
                raw_action.astype(jnp.float32) / (self.discrete_action_bins - 1)
            ) * 2.0 - 1.0
            sig = jnp.clip(sig, -1.0, 1.0)
        else:
            raise ValueError(
                f"Unsupported heat-pump action_type={self.action_type!r}."
            )

        duty = (sig + 1.0) / 2.0
        return jnp.clip(duty, 0.0, 1.0) * self.p_rated

    def step_temperature(
        self,
        indoor_temp: chex.Array,
        raw_action: chex.Array,
        outdoor_temp: chex.Array,
        done: chex.Numeric = 0.0,
    ) -> BlockStepResult:
        """
        One-step thermal update with the discrete RC model:

        ``T[k+1] = T[k] + dt/C * ((T_out[k]-T[k])/R + COP * P_hp[k])``
        """
        requested_power_kW = self.decode_action(raw_action)
        return self.step_temperature_from_requested_power(
            indoor_temp,
            requested_power_kW,
            outdoor_temp,
            done,
        )

    def step_temperature_from_requested_power(
        self,
        indoor_temp: chex.Array,
        requested_power_kW: chex.Array,
        outdoor_temp: chex.Array,
        done: chex.Numeric = 0.0,
    ) -> BlockStepResult:
        """Advance the RC model from requested heat-pump power in kW."""
        indoor_temp = jnp.asarray(indoor_temp, dtype=jnp.float32)
        outdoor_temp = jnp.asarray(outdoor_temp, dtype=jnp.float32)

        power_cmd = jnp.asarray(requested_power_kW, dtype=jnp.float32).sum()
        done = jnp.asarray(done, dtype=jnp.float32)

        ambient_temperature = (
            self.thermal_beta * indoor_temp
            + self.thermal_alpha * outdoor_temp
        )
        commanded_temperature_delta = self.power_to_temperature * power_cmd
        next_temp_unclipped = (
            ambient_temperature + commanded_temperature_delta
        )

        comfort_lo = self.theta_r - self.deadband
        comfort_hi = self.theta_r + self.deadband
        if self.device_safe_clipping:
            # A heating-only actuator can raise temperature but cannot provide
            # implicit cooling when passive thermal dynamics exceed comfort.
            minimum_heating_delta = jnp.maximum(
                comfort_lo - ambient_temperature,
                0.0,
            )
            maximum_heating_delta = jnp.maximum(
                comfort_hi - ambient_temperature,
                0.0,
            )
            realised_temperature_delta = jnp.clip(
                commanded_temperature_delta,
                minimum_heating_delta,
                maximum_heating_delta,
            )
            actual_power = (
                realised_temperature_delta / self.power_to_temperature
            )
            actual_power = jnp.clip(
                actual_power,
                0.0,
                self.p_rated,
            )
            next_temp = (
                ambient_temperature
                + self.power_to_temperature * actual_power
            )
        else:
            next_temp = next_temp_unclipped
            actual_power = power_cmd

        net_load_local = actual_power
        # Grid import/export is accounted for once at the logical-agent meter.
        # Keep only the local heat-pump degradation term here.
        deg_cost = jnp.abs(actual_power) * self.deg_cost_coeff * self.dt

        # Compute violations before clipping so learning sees attempted violations.
        comfort_margin = _combine_two_sided_margin(
            comfort_lo - next_temp_unclipped,
            next_temp_unclipped - comfort_hi,
        )
        end_temp_margin = (self.end_temp_target - next_temp) * done
        raw_temp_margin = comfort_margin.astype(jnp.float32)
        raw_end_temp_margin = end_temp_margin.astype(jnp.float32)
        normalised_temp_margin = (
            comfort_margin / self.deadband / self.episode_length
        ).astype(jnp.float32)
        normalised_end_temp_margin = (
            end_temp_margin / self.deadband
        ).astype(jnp.float32)

        return BlockStepResult(
            next_phys_state=next_temp.squeeze(),
            net_load_contrib=net_load_local.astype(jnp.float32),
            actual_power=actual_power.astype(jnp.float32),
            raw_cost=deg_cost.astype(jnp.float32),
            raw_temp_margin=raw_temp_margin,
            raw_end_temp_margin=raw_end_temp_margin,
            normalised_temp_margin=normalised_temp_margin,
            normalised_end_temp_margin=normalised_end_temp_margin,
        )

    def step(
        self,
        global_state: EnvState,
        raw_action: jnp.ndarray,
        device_index: int,
        profile_values: Mapping[str, chex.Array],
    ) -> BlockStepResult:
        """
        Global-state wrapper for coordinator environments.

        Household demand, solar, and tariff accounting belong to their own
        blocks and the logical-agent meter.
        """
        indoor_temp = global_state.indoor_temp[device_index]
        outdoor_temp = profile_values["outdoor_temp"]
        done = global_state.t >= self.episode_length - 1

        return self.step_temperature(
            indoor_temp=indoor_temp,
            raw_action=raw_action,
            outdoor_temp=outdoor_temp,
            done=done,
        )

    def step_from_requested_power(
        self,
        global_state: EnvState,
        requested_power_kW: jnp.ndarray,
        device_index: int,
        profile_values: Mapping[str, chex.Array],
    ) -> BlockStepResult:
        """Execute the heat-pump model from requested electrical power."""
        indoor_temp = global_state.indoor_temp[device_index]
        outdoor_temp = profile_values["outdoor_temp"]
        done = global_state.t >= self.episode_length - 1

        return self.step_temperature_from_requested_power(
            indoor_temp=indoor_temp,
            requested_power_kW=requested_power_kW,
            outdoor_temp=outdoor_temp,
            done=done,
        )
