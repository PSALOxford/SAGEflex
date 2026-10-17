"""Heat pump configuration and physical equations."""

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
from sageflex.envs.types import EnvState
from sageflex.env_tools.spaces import Box, Discrete

from .types import (
    BlockStepResult,
    ConstraintNumericBounds,
    DeviceNumericBounds,
    _combine_two_sided_margin,
)

OUTDOOR_TEMP_MIN_C = -100.0
OUTDOOR_TEMP_MAX_C = 100.0


@struct.dataclass
class BlockHeatPump:
    """First-order discrete RC model for single-zone thermal dynamics."""

    # Thermal parameters at the reference power rating.
    c_th: float = 2.0  # [kWh/degC], reference value at p_rated_ref
    r_th: float = 2.0  # [degC/kW], reference value at p_rated_ref
    p_rated: float = 5.6  # [kW] electrical rated power
    p_rated_ref: float = 5.6  # [kW] reference power where c_th/r_th are defined
    cop: float = 2.25  # [-]
    theta_r: float = 20  # [degC] comfort setpoint
    end_temp_target: float = 20  # [degC] end of episode comfort target
    deadband: float = 1  # [degC]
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
        """Build one heat pump and scale only its electrical power rating."""
        scale = float(np.float32(float(capacity_scale)))
        p_rated_unscaled = float(np.float32(float(config.get("p_rated", 5.6))))
        p_rated = float(np.float32(float(p_rated_unscaled * scale)))
        theta_r = float(np.float32(float(config.get("theta_r", 20.0))))
        deadband = float(np.float32(float(config.get("deadband", 1.0))))
        end_temp_target = float(
            np.float32(float(config.get("end_temp_target", theta_r)))
        )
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
        c_th = float(np.float32(float(config.get("c_th", 2.0))))
        r_th = float(np.float32(float(config.get("r_th", 2.0))))
        p_rated_ref = float(np.float32(float(config.get("p_rated_ref", 5.6))))
        cop = float(np.float32(float(config.get("cop", 2.25))))
        deg_cost_coeff = float(np.float32(float(config.get("deg_cost_coeff", 0.005))))
        runtime_dt = float(np.float32(float(dt)))
        runtime_episode_length = int(operator.index(episode_length))
        episode_length_f32 = np.float32(runtime_episode_length)
        with np.errstate(
            over="ignore", under="ignore", divide="ignore", invalid="ignore"
        ):
            power_scale = np.float32(p_rated) / np.float32(p_rated_ref)
            c_eff = np.float32(c_th) * power_scale
            r_eff = np.float32(r_th) / power_scale
            thermal_step = np.float32(runtime_dt) / c_eff
            alpha = thermal_step / r_eff
        with np.errstate(over="ignore", invalid="ignore"):
            indoor_min = np.float32(theta_r) - np.float32(deadband)
            indoor_max = np.float32(theta_r) + np.float32(deadband)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            power_to_temperature = alpha * r_eff * np.float32(cop)
            maximum_heating_delta = power_to_temperature * np.float32(p_rated)

        # Stable convex dynamics admit an exact finite-horizon interval with a
        # geometric sum, even when float32 rounds (1 - alpha) to exactly one.
        beta = float(np.float32(1.0) - alpha)
        horizon = int(episode_length)
        decay = beta**horizon
        geometric_sum = float(horizon) if beta == 1.0 else (1.0 - decay) / (1.0 - beta)
        minimum_additive_temperature = float(alpha) * OUTDOOR_TEMP_MIN_C
        maximum_additive_temperature = float(alpha) * OUTDOOR_TEMP_MAX_C + float(
            maximum_heating_delta
        )
        minimum_after_horizon = (
            decay * float(indoor_min) + geometric_sum * minimum_additive_temperature
        )
        maximum_after_horizon = (
            decay * float(indoor_max) + geometric_sum * maximum_additive_temperature
        )
        minimum_reachable_temperature = min(
            float(indoor_min), float(minimum_after_horizon)
        )
        maximum_reachable_temperature = max(
            float(indoor_max), float(maximum_after_horizon)
        )

        # Heating-only clipped dynamics remain between the no-heating and full-heating
        # affine recurrences. Unlike the former two-sided comfort clamp, passive
        # weather can carry the state outside the comfort band across the horizon.
        # The unclipped recurrence extrema are therefore a conservative envelope
        # for both modes, including each attempted constraint proposal.
        raw_step_min = minimum_reachable_temperature
        raw_step_max = maximum_reachable_temperature
        maximum_step_margin = float(
            max(
                deadband,
                max(0.0, indoor_min - raw_step_min),
                max(0.0, raw_step_max - indoor_max),
            )
        )
        # XLA may fuse the affine RC operations while NumPy evaluates them
        # separately. Bound either association with a gamma_n guard over the
        # absolute operands; this matters when large temperatures nearly
        # cancel at a narrow comfort boundary.
        rounding_terms = 16 if device_safe_clipping else 12
        rounding_fraction = rounding_terms * np.finfo(np.float32).eps / 2.0
        gamma = rounding_fraction / (1.0 - rounding_fraction)
        state_magnitude = max(
            abs(float(indoor_min)),
            abs(float(indoor_max)),
            abs(float(minimum_reachable_temperature)),
            abs(float(maximum_reachable_temperature)),
        )
        one_step_rounding_scale = (
            abs(float(beta)) * state_magnitude
            + abs(float(alpha)) * max(abs(OUTDOOR_TEMP_MIN_C), abs(OUTDOOR_TEMP_MAX_C))
            + abs(float(maximum_heating_delta))
            + max(abs(float(indoor_min)), abs(float(indoor_max)))
        )
        recurrence_error = (
            float(gamma)
            * float(one_step_rounding_scale)
            * max(1.0, float(geometric_sum))
        )
        maximum_step_margin += recurrence_error
        maximum_step_margin_f32 = _float32_upper_bound(
            maximum_step_margin,
            "heat_pump maximum step violation",
        )
        maximum_normalised_step_margin = _normalisation_upper_bound(
            "heat_pump maximum normalised step margin",
            maximum_step_margin_f32,
            deadband,
            episode_length_f32,
        )
        physical_min = minimum_reachable_temperature - recurrence_error
        physical_max = maximum_reachable_temperature + recurrence_error
        maximum_terminal_difference = max(
            abs(float(end_temp_target) - float(physical_min)),
            abs(float(end_temp_target) - float(physical_max)),
        )
        maximum_terminal_difference_f32 = _float32_upper_bound(
            maximum_terminal_difference,
            "heat_pump maximum terminal temperature difference",
        )
        maximum_normalised_terminal_margin = _normalisation_upper_bound(
            "heat_pump maximum normalised terminal margin",
            maximum_terminal_difference_f32,
            deadband,
        )

        maximum_actual_power = p_rated
        maximum_actual_power = _float32_upper_bound(
            float(maximum_actual_power),
            "heat-pump maximum reachable actual power",
        )
        return cls(
            c_th=c_th,
            r_th=r_th,
            p_rated=p_rated,
            p_rated_ref=p_rated_ref,
            cop=cop,
            theta_r=theta_r,
            end_temp_target=end_temp_target,
            deadband=deadband,
            deg_cost_coeff=deg_cost_coeff,
            max_actual_power=jnp.asarray(maximum_actual_power, dtype=jnp.float32),
            thermal_alpha=jnp.asarray(alpha, dtype=jnp.float32),
            thermal_beta=jnp.asarray(beta, dtype=jnp.float32),
            power_to_temperature=jnp.asarray(
                power_to_temperature,
                dtype=jnp.float32,
            ),
            raw_violation_bounds=jnp.asarray(
                [
                    maximum_step_margin_f32,
                    maximum_terminal_difference_f32,
                ],
                dtype=jnp.float32,
            ),
            normalised_violation_bounds=jnp.asarray(
                [
                    maximum_normalised_step_margin,
                    maximum_normalised_terminal_margin,
                ],
                dtype=jnp.float32,
            ),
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
        indoor_temperature_degC = jnp.asarray(
            global_state.indoor_temperature_degC[device_index],
            dtype=jnp.float32,
        )
        setpoint = jnp.asarray(self.theta_r, dtype=jnp.float32)
        deadband = jnp.asarray(self.deadband, dtype=jnp.float32)
        target = jnp.asarray(self.end_temp_target, dtype=jnp.float32)
        remaining = jnp.asarray(remaining_episode_fraction, dtype=jnp.float32)
        denominator = deadband
        resource = (indoor_temperature_degC - setpoint) / denominator
        urgency = (target - indoor_temperature_degC) / remaining / denominator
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
        raise ValueError(f"Unsupported heat-pump action_type={self.action_type!r}.")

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
            raise ValueError(f"Unsupported heat-pump action_type={self.action_type!r}.")

        duty = (sig + 1.0) / 2.0
        return jnp.clip(duty, 0.0, 1.0) * self.p_rated

    def step_temperature(
        self,
        indoor_temperature_degC: chex.Array,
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
            indoor_temperature_degC,
            requested_power_kW,
            outdoor_temp,
            done,
        )

    def step_temperature_from_requested_power(
        self,
        indoor_temperature_degC: chex.Array,
        requested_power_kW: chex.Array,
        outdoor_temp: chex.Array,
        done: chex.Numeric = 0.0,
    ) -> BlockStepResult:
        """Advance the RC model from requested heat-pump power in kW."""
        indoor_temperature_degC = jnp.asarray(
            indoor_temperature_degC, dtype=jnp.float32
        )
        outdoor_temp = jnp.asarray(outdoor_temp, dtype=jnp.float32)

        power_cmd = jnp.asarray(requested_power_kW, dtype=jnp.float32).sum()
        done = jnp.asarray(done, dtype=jnp.float32)

        ambient_temperature = (
            self.thermal_beta * indoor_temperature_degC
            + self.thermal_alpha * outdoor_temp
        )
        commanded_temperature_delta = self.power_to_temperature * power_cmd
        next_temp_unclipped = ambient_temperature + commanded_temperature_delta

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
            actual_power = realised_temperature_delta / self.power_to_temperature
            actual_power = jnp.clip(
                actual_power,
                0.0,
                self.p_rated,
            )
            next_temp = ambient_temperature + self.power_to_temperature * actual_power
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
        normalised_end_temp_margin = (end_temp_margin / self.deadband).astype(
            jnp.float32
        )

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
        indoor_temperature_degC = global_state.indoor_temperature_degC[device_index]
        outdoor_temp = profile_values["outdoor_temp"]
        done = global_state.t >= self.episode_length - 1

        return self.step_temperature(
            indoor_temperature_degC=indoor_temperature_degC,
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
        indoor_temperature_degC = global_state.indoor_temperature_degC[device_index]
        outdoor_temp = profile_values["outdoor_temp"]
        done = global_state.t >= self.episode_length - 1

        return self.step_temperature_from_requested_power(
            indoor_temperature_degC=indoor_temperature_degC,
            requested_power_kW=requested_power_kW,
            outdoor_temp=outdoor_temp,
            done=done,
        )


from sageflex.data.profile_schema import ProfileSchema, ProfileSignal

from .types import ConstraintSpec, DeviceSpec, StateTelemetry

DEVICE_SPEC = DeviceSpec(
    type_name="heat_pump",
    block_class=BlockHeatPump,
    controllable=True,
    state_field="indoor_temperature_degC",
    constraints=(
        ConstraintSpec(
            name="temp_step",
            raw_name="temp_step_degC",
            raw_margin_field="raw_temp_margin",
            normalised_margin_field="normalised_temp_margin",
        ),
        ConstraintSpec(
            name="temp_end",
            raw_name="temp_end_degC",
            raw_margin_field="raw_end_temp_margin",
            normalised_margin_field="normalised_end_temp_margin",
            terminal=True,
        ),
    ),
    type_code=1,
    q_over_p=0.2,
    profile_schema=ProfileSchema(
        group="heat_pump",
        signals=(
            ProfileSignal(
                "outdoor_temp",
                "degC",
                minimum=OUTDOOR_TEMP_MIN_C,
                maximum=OUTDOOR_TEMP_MAX_C,
            ),
        ),
    ),
    state_telemetry=StateTelemetry(name="indoor_temp_degC", unit="degC"),
)
