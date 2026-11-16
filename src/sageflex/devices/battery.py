"""Battery configuration and physical equations."""

import operator
from typing import Any, Mapping, Self

import chex
import jax.numpy as jnp
import numpy as np
from flax import struct

from sageflex.env_tools.numerics import (
    _float32_upper_bound,
    _normalisation_upper_bound,
    float32_product_upper_bound,
)
from sageflex.env_tools.numerics import (
    float32_ceiling as _float32_ceiling,
)
from sageflex.env_tools.numerics import (
    float32_division_upper_bound as _float32_division_upper_bound,
)
from sageflex.envs.types import EnvState
from sageflex.env_tools.spaces import Box, Discrete

from .types import (
    BlockStepResult,
    ConstraintNumericBounds,
    DeviceNumericBounds,
    _combine_two_sided_margin,
)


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
    efficiency = jnp.clip(eta_percent, 0.0, 100.0) * percent_to_fraction
    # The curve is an interpolation between its configured endpoints. This
    # clamp makes that physical range exact after accelerator arithmetic.
    lower = jnp.minimum(eta_0, eta_1) * percent_to_fraction
    upper = jnp.maximum(eta_0, eta_1) * percent_to_fraction
    return jnp.clip(efficiency, lower, upper)


@struct.dataclass
class BlockBattery:
    """Battery storage with optional nonlinear efficiency.

    The state field ``stored_energy_kWh`` stores energy, not a fraction.
    Requested power is in kW: positive charges the battery; negative discharges it.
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
    use_nonlinear_efficiency: bool = struct.field(pytree_node=False, default=False)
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
        """Build one battery while applying the global capacity scale once."""
        scale = float(np.float32(float(capacity_scale)))
        capacity_unscaled = float(np.float32(float(config.get("capacity", 10.0))))
        max_power_unscaled = float(
            np.float32(float(config.get("max_power", 0.5 * capacity_unscaled)))
        )
        end_soc_target_unscaled = float(
            np.float32(float(config.get("end_soc_target", 0.5 * capacity_unscaled)))
        )
        capacity = float(np.float32(float(capacity_unscaled * scale)))
        max_power = float(np.float32(float(max_power_unscaled * scale)))
        end_soc_target = float(np.float32(float(end_soc_target_unscaled * scale)))
        use_nonlinear_efficiency = config.get("use_nonlinear_efficiency", False)
        (
            action_dim,
            discrete_action_bins,
            action_type,
            device_safe_clipping,
        ) = (
            config.get("action_dim", 1),
            config.get("discrete_action_bins", 5),
            config.get("action_type", default_action_type),
            config.get("device_safe_clipping", True),
        )
        charge_eff = float(np.float32(float(config.get("charge_eff", 0.95))))
        discharge_eff = float(np.float32(float(config.get("discharge_eff", 0.95))))
        eta_1_chg = float(np.float32(float(config.get("eta_1_chg", 90.0))))
        eta_0_chg = float(np.float32(float(config.get("eta_0_chg", 30.0))))
        eta_1_dis = float(np.float32(float(config.get("eta_1_dis", 90.0))))
        eta_0_dis = float(np.float32(float(config.get("eta_0_dis", 40.0))))
        k_chg = float(np.float32(float(config.get("k_chg", 5.0))))
        k_dis = float(np.float32(float(config.get("k_dis", 5.0))))
        runtime_dt = float(np.float32(float(dt)))
        runtime_episode_length = int(operator.index(episode_length))
        episode_length_f32 = np.float32(runtime_episode_length)
        if use_nonlinear_efficiency:
            minimum_discharge_efficiency = float(
                np.float32(min(eta_1_dis, eta_0_dis)) * np.float32(0.01)
            )
            maximum_charge_efficiency = float(
                np.float32(max(eta_1_chg, eta_0_chg)) * np.float32(0.01)
            )
        else:
            minimum_discharge_efficiency = discharge_eff
            maximum_charge_efficiency = charge_eff

        # Device code forms discharge efficiency as ``1 / eta`` before
        # multiplying by power, so propagate the accelerator division guard in
        # that same order. Charge uses only correctly rounded products.
        maximum_charge_power = _float32_ceiling(
            float(max_power) * float(maximum_charge_efficiency),
            "battery maximum charge power",
        )
        discharge_reciprocal = _float32_division_upper_bound(
            1.0,
            minimum_discharge_efficiency,
            "battery maximum discharge efficiency reciprocal",
        )
        maximum_discharge_power = _float32_ceiling(
            float(max_power) * float(discharge_reciprocal),
            "battery maximum discharge power",
        )
        maximum_charge_energy = _float32_ceiling(
            float(maximum_charge_power) * float(runtime_dt),
            "battery maximum charge energy",
        )
        maximum_discharge_energy = _float32_ceiling(
            float(maximum_discharge_power) * float(runtime_dt),
            "battery maximum discharge energy",
        )
        with np.errstate(over="ignore", invalid="ignore"):
            reachable_step_count = 1 if device_safe_clipping else runtime_episode_length
            reachable_steps = np.float32(reachable_step_count)
            minimum_reachable_soc_ideal = -(maximum_discharge_energy * reachable_steps)
            maximum_reachable_soc_ideal = (
                np.float32(capacity) + maximum_charge_energy * reachable_steps
            )
        rounding_terms = reachable_step_count + 4
        rounding_fraction = float(rounding_terms * np.finfo(np.float32).eps / 2.0)
        recurrence_scale = abs(float(capacity)) + reachable_step_count * (
            abs(float(maximum_charge_energy)) + abs(float(maximum_discharge_energy))
        )
        recurrence_guard = float(rounding_fraction / (1.0 - rounding_fraction)) * float(
            recurrence_scale
        )
        minimum_reachable_soc = float(minimum_reachable_soc_ideal) - recurrence_guard
        maximum_reachable_soc = float(maximum_reachable_soc_ideal) + recurrence_guard

        maximum_step_margin = max(
            capacity / 2.0,
            max(0.0, -float(minimum_reachable_soc)),
            max(0.0, float(maximum_reachable_soc) - capacity),
        )
        maximum_step_margin_f32 = _float32_upper_bound(
            maximum_step_margin,
            "battery maximum step violation",
        )
        maximum_normalised_step_margin = _normalisation_upper_bound(
            "battery maximum normalised step margin",
            maximum_step_margin_f32,
            max_power,
            episode_length_f32,
        )
        if device_safe_clipping:
            physical_minimum_soc = 0.0
            physical_maximum_soc = capacity
        else:
            physical_minimum_soc = float(minimum_reachable_soc)
            physical_maximum_soc = float(maximum_reachable_soc)
        maximum_terminal_difference = max(
            abs(end_soc_target - physical_minimum_soc),
            abs(end_soc_target - physical_maximum_soc),
        )
        maximum_terminal_difference_f32 = _float32_upper_bound(
            maximum_terminal_difference,
            "battery maximum terminal SoC difference",
        )
        terminal_scale = end_soc_target if end_soc_target > 0.0 else capacity
        maximum_normalised_terminal_margin = _normalisation_upper_bound(
            "battery maximum normalised terminal margin",
            maximum_terminal_difference_f32,
            terminal_scale,
        )
        deg_cost_coeff = float(np.float32(float(config.get("deg_cost_coeff", 0.005))))

        return cls(
            battery_capacity=np.asarray(capacity, dtype=np.float32),
            max_power=np.asarray(max_power, dtype=np.float32),
            end_soc_target=np.asarray(end_soc_target, dtype=np.float32),
            raw_violation_bounds=np.asarray(
                [
                    maximum_step_margin_f32,
                    maximum_terminal_difference_f32,
                ],
                dtype=np.float32,
            ),
            normalised_violation_bounds=np.asarray(
                [
                    maximum_normalised_step_margin,
                    maximum_normalised_terminal_margin,
                ],
                dtype=np.float32,
            ),
            charge_eff=charge_eff,
            discharge_eff=discharge_eff,
            deg_cost_coeff=deg_cost_coeff,
            use_nonlinear_efficiency=use_nonlinear_efficiency,
            eta_1_chg=eta_1_chg,
            eta_0_chg=eta_0_chg,
            k_chg=k_chg,
            eta_1_dis=eta_1_dis,
            eta_0_dis=eta_0_dis,
            k_dis=k_dis,
            dt=runtime_dt,
            episode_length=runtime_episode_length,
            action_dim=action_dim,
            discrete_action_bins=discrete_action_bins,
            action_type=action_type,
            device_safe_clipping=device_safe_clipping,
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
        stored_energy_kWh = jnp.asarray(
            global_state.stored_energy_kWh[device_index], dtype=jnp.float32
        )
        capacity = jnp.asarray(self.battery_capacity, dtype=jnp.float32)
        target = jnp.asarray(self.end_soc_target, dtype=jnp.float32)
        remaining = jnp.asarray(remaining_episode_fraction, dtype=jnp.float32)
        resource = stored_energy_kWh / capacity
        urgency = (target - stored_energy_kWh) / remaining / (capacity / 2.0)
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
            raise ValueError(f"Unsupported battery action_type={self.action_type!r}.")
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
        # 1. Apply requested power to stored energy.
        stored_energy_kWh = global_state.stored_energy_kWh[device_index]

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
            eff = jnp.where(
                target_power >= 0, self.charge_eff, 1.0 / self.discharge_eff
            )
        energy_delta = target_power * eff * self.dt

        requested_energy_kWh = stored_energy_kWh + energy_delta

        if self.device_safe_clipping:
            # Clip the small energy delta before adding it to a potentially
            # large SoC. Recovering power from two rounded state values can
            # otherwise amplify float32 cancellation beyond ``max_power``.
            accepted_energy_delta = jnp.clip(
                energy_delta,
                -stored_energy_kWh,
                self.battery_capacity - stored_energy_kWh,
            )
            next_energy_kWh = jnp.clip(
                stored_energy_kWh + accepted_energy_delta,
                0.0,
                self.battery_capacity,
            )
            # Zero command has zero meter power even at a zero-efficiency endpoint.
            zero_command_limit = (eff == 0.0) & (target_power == 0.0)
            recovery_efficiency = jnp.where(zero_command_limit, 1.0, eff)
            recovered_power = accepted_energy_delta / self.dt / recovery_efficiency
            clipped_power = jnp.clip(
                recovered_power,
                jnp.minimum(target_power, 0.0),
                jnp.maximum(target_power, 0.0),
            )
            actual_power = jnp.where(zero_command_limit, target_power, clipped_power)
        else:
            # With device-local clipping disabled, the requested transition
            # and commanded meter power are applied directly.
            next_energy_kWh = requested_energy_kWh
            actual_power = target_power

        # Battery charging is positive net load; discharging is negative.
        net_load_local = actual_power.sum()

        # Grid import/export is accounted for once at the logical-agent meter.
        deg_cost = jnp.abs(actual_power) * self.deg_cost_coeff * self.dt

        upper_margin = requested_energy_kWh - self.battery_capacity
        lower_margin = -requested_energy_kWh
        soc_margin = _combine_two_sided_margin(
            upper_margin,
            lower_margin,
        )

        # The terminal constraint is active only on the final transition.
        end_soc_margin = (self.end_soc_target - next_energy_kWh) * is_final_transition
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
            (soc_margin / self.max_power / self.episode_length)
            .mean()
            .astype(jnp.float32)
        )
        norm_end_soc_margin = (
            (end_soc_margin / end_soc_scale).mean().astype(jnp.float32)
        )

        return BlockStepResult(
            next_phys_state=next_energy_kWh.squeeze(),
            net_load_contrib=net_load_local,
            actual_power=jnp.sum(actual_power, dtype=jnp.float32),
            raw_cost=jnp.sum(deg_cost, dtype=jnp.float32),
            raw_soc_margin=phys_soc_margin,
            raw_end_soc_margin=phys_end_soc_margin,
            normalised_soc_margin=norm_soc_margin,
            normalised_end_soc_margin=norm_end_soc_margin,
        )


from .types import ConstraintSpec, DeviceSpec, StateTelemetry

DEVICE_SPEC = DeviceSpec(
    type_name="battery",
    block_class=BlockBattery,
    controllable=True,
    state_field="stored_energy_kWh",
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
)
