"""Host-side construction and numerical proofs for built-in devices."""

from __future__ import annotations

import math
from numbers import Real
import operator
from typing import Any, Mapping

import jax.numpy as jnp
import numpy as np

from .numerics import (
    float32_ceiling as _float32_ceiling,
    float32_division_upper_bound as _float32_division_upper_bound,
)


OUTDOOR_TEMP_MIN_C = -100.0
OUTDOOR_TEMP_MAX_C = 100.0


def _finite_float32(value: object, name: str) -> float:
    """Validate one host config scalar before it reaches a JAX array."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite numeric scalar.")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be finite.")
    with np.errstate(over="ignore", under="ignore"):
        runtime_scalar = np.float32(scalar)
    if not np.isfinite(runtime_scalar):
        raise ValueError(f"{name} must remain finite in float32.")
    return float(runtime_scalar)


def _positive_float32(value: object, name: str) -> float:
    scalar = _finite_float32(value, name)
    if scalar <= 0.0:
        raise ValueError(f"{name} must be positive.")
    if scalar < np.finfo(np.float32).tiny:
        raise ValueError(f"{name} must be a normal positive float32 value.")
    return scalar


def _non_negative_float32(value: object, name: str) -> float:
    scalar = _finite_float32(value, name)
    if scalar < 0.0:
        raise ValueError(f"{name} must be non-negative.")
    return scalar


def _efficiency_percent(
    value: object,
    name: str,
    *,
    active: bool,
) -> float:
    scalar = _positive_float32(value, name)
    if scalar > 100.0:
        raise ValueError(f"{name} must be at most 100 percent.")
    if active:
        _require_stable_efficiency(
            np.float32(scalar) * np.float32(0.01),
            name,
        )
    return scalar


def _efficiency_fraction(
    value: object,
    name: str,
    *,
    active: bool,
) -> float:
    scalar = _positive_float32(value, name)
    if scalar > 1.0:
        raise ValueError(f"{name} must be at most 1.0.")
    if active:
        _require_stable_efficiency(np.float32(scalar), name)
    return scalar


def _require_stable_efficiency(fraction: np.float32, name: str) -> None:
    """Reject efficiencies whose float32 reciprocal is undefined or unstable."""
    if fraction < np.finfo(np.float32).tiny:
        raise ValueError(
            f"{name} must remain a normal float32 fraction with a finite reciprocal."
        )
    _float32_division_upper_bound(1.0, float(fraction), f"{name} reciprocal")


def _float32_product_upper_bound(
    name: str,
    *values: float,
) -> np.float32:
    """Propagate a directed upper bound through non-negative products."""
    bound = np.float32(1.0)
    for index, value in enumerate(values):
        factor = np.float32(value)
        if not np.isfinite(factor) or factor < 0.0:
            raise ValueError(
                f"{name} factor {index} must be finite and non-negative."
            )
        bound = _float32_ceiling(
            float(bound) * float(factor),
            name,
        )
    return bound


def _generator_maximum_fuel_cost(
    maximum_power: float,
    linear_coefficient: float,
    quadratic_coefficient: float,
    dt: float,
) -> np.float32:
    """Return a conservative float32 bound for maximum generator cost."""
    linear_cost = _float32_product_upper_bound(
        "generator maximum fuel cost (linear term)",
        maximum_power,
        linear_coefficient,
        dt,
    )
    quadratic_cost = _float32_product_upper_bound(
        "generator maximum fuel cost (quadratic term)",
        maximum_power,
        quadratic_coefficient,
        1.0,
        dt,
    )
    with np.errstate(over="ignore", invalid="ignore"):
        fuel_cost = linear_cost + quadratic_cost
    if not np.isfinite(fuel_cost):
        raise ValueError(
            "generator maximum fuel cost must remain finite in float32."
        )

    # XLA may fuse the products while NumPy evaluates them sequentially. Use
    # directed float32 ceilings for both associations. All terms are
    # non-negative, so the maximum occurs at ``maximum_power``.
    linear_product = _float32_ceiling(
        float(maximum_power) * float(linear_coefficient),
        "generator maximum fuel cost (linear product)",
    )
    linear_sequential = _float32_ceiling(
        float(linear_product) * float(dt),
        "generator maximum fuel cost (linear term)",
    )
    linear_fused = _float32_ceiling(
        float(maximum_power) * float(linear_coefficient) * float(dt),
        "generator maximum fuel cost (fused linear term)",
    )
    quadratic_product = _float32_ceiling(
        float(maximum_power) * float(quadratic_coefficient),
        "generator maximum fuel cost (quadratic product)",
    )
    quadratic_sequential = _float32_ceiling(
        float(quadratic_product) * float(dt),
        "generator maximum fuel cost (quadratic term)",
    )
    quadratic_fused = _float32_ceiling(
        float(maximum_power) * float(quadratic_coefficient) * float(dt),
        "generator maximum fuel cost (fused quadratic term)",
    )
    sequential_sum = _float32_ceiling(
        float(max(linear_sequential, linear_fused))
        + float(max(quadratic_sequential, quadratic_fused)),
        "generator maximum fuel cost",
    )
    fused_sum = _float32_ceiling(
        float(maximum_power) * float(linear_coefficient) * float(dt)
        + float(maximum_power)
        * float(quadratic_coefficient)
        * float(dt),
        "generator maximum fused fuel cost",
    )
    return np.float32(max(sequential_sum, fused_sum))


def _require_finite_float32_ratio(
    name: str,
    numerator: float,
    *denominators: float,
) -> np.float32:
    """Bound sequential accelerator divisions used by runtime normalisation."""
    result = np.float32(numerator)
    for denominator in denominators:
        result = _float32_division_upper_bound(
            float(result),
            denominator,
            name,
        )
    return result


def _float32_upper_bound(value: float, name: str) -> np.float32:
    """Round a non-negative analytical bound upward to float32."""
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    if value == 0.0:
        return np.float32(0.0)
    with np.errstate(over="ignore", invalid="ignore"):
        rounded = np.nextafter(
            np.float32(value),
            np.float32(np.inf),
            dtype=np.float32,
        )
    if not np.isfinite(rounded):
        raise ValueError(f"{name} upper bound must remain finite in float32.")
    return np.float32(rounded)


def _positive_integer(value: object, name: str) -> int:
    """Require a genuine positive integer for static episode semantics."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not bool.")
    try:
        integer = operator.index(value)
    except TypeError as error:
        raise TypeError(f"{name} must be an integer.") from error
    if integer <= 0 or integer > np.iinfo(np.int32).max:
        raise ValueError(f"{name} must fit in a positive int32 value.")
    return int(integer)


def _require_normal_float32_result(name: str, value: np.float32) -> float:
    """Require a positive derived value usable as a float32 denominator."""
    if not np.isfinite(value) or value < np.finfo(np.float32).tiny:
        raise ValueError(
            f"{name} must remain a normal positive float32 value."
        )
    return float(value)


def _control_config(
    config: Mapping[str, Any],
    default_action_type: str,
    device_type: str,
) -> tuple[int, int, str, str]:
    """Validate the static action and real/virtual mode shared by controls."""
    action_dim = config.get("action_dim", 1)
    if type(action_dim) is not int or action_dim != 1:
        raise ValueError(f"{device_type}.action_dim must be exactly integer 1.")
    action_nbins = config.get("action_nbins", 5)
    if type(action_nbins) is not int or action_nbins < 2:
        raise ValueError(
            f"{device_type}.action_nbins must be an integer at least 2."
        )
    action_type = config.get("action_type", default_action_type)
    if not isinstance(action_type, str) or action_type not in {
        "continuous",
        "discrete",
    }:
        raise ValueError(
            f"{device_type}.action_type must be 'continuous' or 'discrete'."
        )
    sim_real = config.get("sim_real", "real")
    if not isinstance(sim_real, str) or sim_real not in {"real", "virtual"}:
        raise ValueError(f"{device_type}.sim_real must be 'real' or 'virtual'.")
    return action_dim, action_nbins, action_type, sim_real


_DEVICE_IDENTITY_KEYS = frozenset({"type", "device_name", "net_index"})
_CONTROL_KEYS = frozenset(
    {"action_dim", "action_nbins", "action_type", "sim_real"}
)
_PASSIVE_PROFILE_KEYS = _DEVICE_IDENTITY_KEYS | {"peak_power_kW"}
_BATTERY_CONFIG_KEYS = _DEVICE_IDENTITY_KEYS | _CONTROL_KEYS | {
    "capacity",
    "max_power",
    "end_soc_target",
    "charge_eff",
    "discharge_eff",
    "deg_cost_coeff",
    "nonlinear_eff_mode",
    "eta_1_chg",
    "eta_0_chg",
    "k_chg",
    "eta_1_dis",
    "eta_0_dis",
    "k_dis",
}
_GEN_CONFIG_KEYS = _DEVICE_IDENTITY_KEYS | _CONTROL_KEYS | {
    "p_min",
    "p_max",
    "ramp_up",
    "ramp_down",
    "cost_coeff_linear",
    "cost_coeff_quad",
}
_HEAT_PUMP_CONFIG_KEYS = _DEVICE_IDENTITY_KEYS | _CONTROL_KEYS | {
    "c_th",
    "r_th",
    "p_rated",
    "p_rated_ref",
    "cop",
    "theta_r",
    "end_temp_target",
    "deadband",
    "deg_cost_coeff",
}


def _reject_unknown_config_keys(
    config: Mapping[str, Any],
    allowed_keys: frozenset[str],
    device_type: str,
) -> None:
    """Reject misspelled built-in fields instead of applying a default."""
    unknown_keys = set(config) - allowed_keys
    if unknown_keys:
        rendered = sorted(repr(key) for key in unknown_keys)
        raise ValueError(
            f"{device_type} config has unknown keys: {rendered}."
        )


def build_demand(
    cls,
    config: Mapping[str, Any],
    *,
    dt: float,
    episode_length: int,
    capacity_scaler: float,
    default_action_type: str,
) -> Any:
    """Build the stateless demand block through the common device hook."""
    _reject_unknown_config_keys(config, _PASSIVE_PROFILE_KEYS, "demand")
    peak_power_kW = _positive_float32(
        config.get("peak_power_kW"), "demand.peak_power_kW"
    )
    del dt, episode_length, capacity_scaler, default_action_type
    return cls(peak_power_kW=np.float32(peak_power_kW))

def build_solar(
    cls,
    config: Mapping[str, Any],
    *,
    dt: float,
    episode_length: int,
    capacity_scaler: float,
    default_action_type: str,
) -> Any:
    """Build the stateless solar block through the common device hook."""
    _reject_unknown_config_keys(config, _PASSIVE_PROFILE_KEYS, "solar")
    peak_power_kW = _positive_float32(
        config.get("peak_power_kW"), "solar.peak_power_kW"
    )
    del dt, episode_length, capacity_scaler, default_action_type
    return cls(peak_power_kW=np.float32(peak_power_kW))

def build_battery(
    cls,
    config: Mapping[str, Any],
    *,
    dt: float,
    episode_length: int,
    capacity_scaler: float,
    default_action_type: str,
) -> Any:
    """Build one battery while applying the global power scaler once."""
    _reject_unknown_config_keys(
        config, _BATTERY_CONFIG_KEYS, "battery"
    )
    scale = _positive_float32(capacity_scaler, "capacity_scaler")
    capacity_unscaled = _positive_float32(
        config.get("capacity", 10.0),
        "battery.capacity",
    )
    max_power_unscaled = _positive_float32(
        config.get("max_power", 0.5 * capacity_unscaled),
        "battery.max_power",
    )
    end_soc_target_unscaled = _non_negative_float32(
        config.get("end_soc_target", 0.5 * capacity_unscaled),
        "battery.end_soc_target",
    )
    if end_soc_target_unscaled > capacity_unscaled:
        raise ValueError(
            "battery.end_soc_target must not exceed battery.capacity."
        )
    capacity = _positive_float32(
        capacity_unscaled * scale,
        "scaled battery.capacity",
    )
    max_power = _positive_float32(
        max_power_unscaled * scale,
        "scaled battery.max_power",
    )
    end_soc_target = _non_negative_float32(
        end_soc_target_unscaled * scale,
        "scaled battery.end_soc_target",
    )
    nonlinear_eff_mode = config.get("nonlinear_eff_mode", False)
    if type(nonlinear_eff_mode) is not bool:
        raise TypeError("battery.nonlinear_eff_mode must be bool.")
    action_dim, action_nbins, action_type, sim_real = _control_config(
        config,
        default_action_type,
        "battery",
    )
    charge_eff = _efficiency_fraction(
        config.get("charge_eff", 0.95),
        "battery.charge_eff",
        active=not nonlinear_eff_mode,
    )
    discharge_eff = _efficiency_fraction(
        config.get("discharge_eff", 0.95),
        "battery.discharge_eff",
        active=not nonlinear_eff_mode,
    )
    eta_1_chg = _efficiency_percent(
        config.get("eta_1_chg", 90.0),
        "battery.eta_1_chg",
        active=nonlinear_eff_mode,
    )
    eta_0_chg = _efficiency_percent(
        config.get("eta_0_chg", 30.0),
        "battery.eta_0_chg",
        active=nonlinear_eff_mode,
    )
    eta_1_dis = _efficiency_percent(
        config.get("eta_1_dis", 90.0),
        "battery.eta_1_dis",
        active=nonlinear_eff_mode,
    )
    eta_0_dis = _efficiency_percent(
        config.get("eta_0_dis", 40.0),
        "battery.eta_0_dis",
        active=nonlinear_eff_mode,
    )
    k_chg = _positive_float32(
        config.get("k_chg", 5.0), "battery.k_chg"
    )
    k_dis = _positive_float32(
        config.get("k_dis", 5.0), "battery.k_dis"
    )
    if nonlinear_eff_mode:
        for name, value in (("k_chg", k_chg), ("k_dis", k_dis)):
            denominator = np.float32(
                -np.expm1(-np.float32(value))
            )
            _require_normal_float32_result(
                f"battery nonlinear {name} denominator",
                denominator,
            )
    runtime_dt = _positive_float32(dt, "dt")
    runtime_episode_length = _positive_integer(
        episode_length, "episode_length"
    )
    episode_length_f32 = np.float32(runtime_episode_length)
    if nonlinear_eff_mode:
        minimum_discharge_efficiency = float(
            np.float32(min(eta_1_dis, eta_0_dis))
            * np.float32(0.01)
        )
        maximum_charge_efficiency = float(
            np.float32(max(eta_1_chg, eta_0_chg))
            * np.float32(0.01)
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
        reachable_step_count = (
            runtime_episode_length if sim_real == "virtual" else 1
        )
        reachable_steps = np.float32(reachable_step_count)
        minimum_reachable_soc_ideal = -(
            maximum_discharge_energy * reachable_steps
        )
        maximum_reachable_soc_ideal = (
            np.float32(capacity)
            + maximum_charge_energy * reachable_steps
        )
    rounding_terms = reachable_step_count + 4
    rounding_fraction = float(
        rounding_terms * np.finfo(np.float32).eps / 2.0
    )
    if rounding_fraction >= 1.0:
        raise ValueError(
            "battery virtual horizon is too long for a finite float32 "
            "recurrence error bound."
        )
    recurrence_scale = (
        abs(float(capacity))
        + reachable_step_count
        * (
            abs(float(maximum_charge_energy))
            + abs(float(maximum_discharge_energy))
        )
    )
    recurrence_guard = float(
        rounding_fraction / (1.0 - rounding_fraction)
    ) * float(recurrence_scale)
    minimum_reachable_soc = (
        float(minimum_reachable_soc_ideal) - recurrence_guard
    )
    maximum_reachable_soc = (
        float(maximum_reachable_soc_ideal) + recurrence_guard
    )
    for name, value in (
        ("battery maximum charge power", maximum_charge_power),
        ("battery maximum discharge power", maximum_discharge_power),
        ("battery maximum charge energy", maximum_charge_energy),
        ("battery maximum discharge energy", maximum_discharge_energy),
        ("battery minimum reachable SoC", minimum_reachable_soc),
        ("battery maximum reachable SoC", maximum_reachable_soc),
    ):
        _finite_float32(value, name)

    maximum_step_margin = max(
        capacity / 2.0,
        max(0.0, -float(minimum_reachable_soc)),
        max(0.0, float(maximum_reachable_soc) - capacity),
    )
    maximum_step_margin_f32 = _float32_upper_bound(
        maximum_step_margin,
        "battery maximum step violation",
    )
    maximum_normalised_step_margin = _require_finite_float32_ratio(
        "battery maximum normalised step margin",
        maximum_step_margin_f32,
        max_power,
        episode_length_f32,
    )
    if sim_real == "real":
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
    maximum_normalised_terminal_margin = _require_finite_float32_ratio(
        "battery maximum normalised terminal margin",
        maximum_terminal_difference_f32,
        terminal_scale,
    )
    maximum_state_magnitude = max(
        abs(physical_minimum_soc),
        abs(physical_maximum_soc),
    )
    _require_finite_float32_ratio(
        "battery maximum normalised observation state",
        maximum_state_magnitude,
        capacity,
    )
    minimum_remaining_fraction = 1.0 / runtime_episode_length
    _require_finite_float32_ratio(
        "battery maximum terminal-urgency observation",
        maximum_terminal_difference_f32,
        minimum_remaining_fraction,
        capacity / 2.0,
    )
    deg_cost_coeff = _non_negative_float32(
        config.get("deg_cost_coeff", 0.005),
        "battery.deg_cost_coeff",
    )
    _float32_product_upper_bound(
        "battery maximum local cost",
        max_power,
        deg_cost_coeff,
        runtime_dt,
    )

    return cls(
        battery_capacity=jnp.asarray(capacity, dtype=jnp.float32),
        max_power=jnp.asarray(max_power, dtype=jnp.float32),
        end_soc_target=jnp.asarray(end_soc_target, dtype=jnp.float32),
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
        charge_eff=charge_eff,
        discharge_eff=discharge_eff,
        deg_cost_coeff=deg_cost_coeff,
        nonlinear_eff_mode=nonlinear_eff_mode,
        eta_1_chg=eta_1_chg,
        eta_0_chg=eta_0_chg,
        k_chg=k_chg,
        eta_1_dis=eta_1_dis,
        eta_0_dis=eta_0_dis,
        k_dis=k_dis,
        dt=runtime_dt,
        episode_length=runtime_episode_length,
        action_dim=action_dim,
        action_nbins=action_nbins,
        action_type=action_type,
        sim_real=sim_real,
    )

def build_generator(
    cls,
    config: Mapping[str, Any],
    *,
    dt: float,
    episode_length: int,
    capacity_scaler: float,
    default_action_type: str,
) -> Any:
    """Build one dispatchable generator from its explicit config."""
    _reject_unknown_config_keys(config, _GEN_CONFIG_KEYS, "gen")
    scale = _positive_float32(capacity_scaler, "capacity_scaler")
    p_min_unscaled = _non_negative_float32(
        config.get("p_min", 0.0),
        "gen.p_min",
    )
    p_max_unscaled = _positive_float32(
        config.get("p_max", 10.0),
        "gen.p_max",
    )
    if p_min_unscaled >= p_max_unscaled:
        raise ValueError("gen requires 0 <= p_min < p_max.")
    p_min = _non_negative_float32(
        p_min_unscaled * scale,
        "scaled gen.p_min",
    )
    p_max = _positive_float32(
        p_max_unscaled * scale,
        "scaled gen.p_max",
    )
    ramp_up = _non_negative_float32(
        config.get("ramp_up", 1.0),
        "gen.ramp_up",
    )
    ramp_down = _non_negative_float32(
        config.get("ramp_down", 1.0),
        "gen.ramp_down",
    )
    if ramp_up + ramp_down <= 0.0:
        raise ValueError("gen.ramp_up and gen.ramp_down cannot both be zero.")
    action_dim, action_nbins, action_type, sim_real = _control_config(
        config,
        default_action_type,
        "gen",
    )
    cost_coeff_linear = _non_negative_float32(
        config.get("cost_coeff_linear", 0.0916),
        "gen.cost_coeff_linear",
    )
    cost_coeff_quad = _non_negative_float32(
        config.get("cost_coeff_quad", 0.01),
        "gen.cost_coeff_quad",
    )
    runtime_dt = _positive_float32(dt, "dt")
    runtime_episode_length = _positive_integer(
        episode_length, "episode_length"
    )
    episode_length_f32 = np.float32(runtime_episode_length)
    _generator_maximum_fuel_cost(
        p_max,
        cost_coeff_linear,
        cost_coeff_quad,
        runtime_dt,
    )
    _float32_product_upper_bound(
        "generator ramp-up power", ramp_up, p_max, runtime_dt
    )
    _float32_product_upper_bound(
        "generator ramp-down power", ramp_down, p_max, runtime_dt
    )
    with np.errstate(
        over="ignore", under="ignore", divide="ignore", invalid="ignore"
    ):
        ramp_denominator = np.float32(
            np.float32(ramp_up + ramp_down)
            * np.float32(0.5)
            * np.float32(p_max)
            * episode_length_f32
        )
    _require_normal_float32_result(
        "generator ramp normalization denominator", ramp_denominator
    )
    maximum_normalised_ramp = _require_finite_float32_ratio(
        "generator maximum normalised ramp violation",
        p_max,
        float(ramp_denominator),
    )
    return cls(
        p_min=jnp.asarray(p_min, dtype=jnp.float32),
        p_max=jnp.asarray(p_max, dtype=jnp.float32),
        ramp_up=jnp.asarray(ramp_up, dtype=jnp.float32),
        ramp_down=jnp.asarray(ramp_down, dtype=jnp.float32),
        ramp_normalisation=jnp.asarray(
            ramp_denominator, dtype=jnp.float32
        ),
        raw_violation_bounds=jnp.asarray(
            [p_max if sim_real == "real" else 0.0],
            dtype=jnp.float32,
        ),
        normalised_violation_bounds=jnp.asarray(
            [maximum_normalised_ramp if sim_real == "real" else 0.0],
            dtype=jnp.float32,
        ),
        cost_coeff_linear=cost_coeff_linear,
        cost_coeff_quad=cost_coeff_quad,
        dt=runtime_dt,
        episode_length=runtime_episode_length,
        action_dim=action_dim,
        action_nbins=action_nbins,
        action_type=action_type,
        sim_real=sim_real,
    )

def build_heat_pump(
    cls,
    config: Mapping[str, Any],
    *,
    dt: float,
    episode_length: int,
    capacity_scaler: float,
    default_action_type: str,
) -> Any:
    """Build one heat pump and scale only its electrical power rating."""
    _reject_unknown_config_keys(
        config, _HEAT_PUMP_CONFIG_KEYS, "heat_pump"
    )
    scale = _positive_float32(capacity_scaler, "capacity_scaler")
    p_rated_unscaled = _positive_float32(
        config.get("p_rated", 5.6),
        "heat_pump.p_rated",
    )
    p_rated = _positive_float32(
        p_rated_unscaled * scale,
        "scaled heat_pump.p_rated",
    )
    theta_r = _finite_float32(
        config.get("theta_r", 20.0),
        "heat_pump.theta_r",
    )
    deadband = _positive_float32(
        config.get("deadband", 1.0),
        "heat_pump.deadband",
    )
    end_temp_target = _finite_float32(
        config.get("end_temp_target", theta_r),
        "heat_pump.end_temp_target",
    )
    action_dim, action_nbins, action_type, sim_real = _control_config(
        config,
        default_action_type,
        "heat_pump",
    )
    c_th = _positive_float32(
        config.get("c_th", 2.0), "heat_pump.c_th"
    )
    r_th = _positive_float32(
        config.get("r_th", 2.0), "heat_pump.r_th"
    )
    p_rated_ref = _positive_float32(
        config.get("p_rated_ref", 5.6),
        "heat_pump.p_rated_ref",
    )
    cop = _positive_float32(config.get("cop", 2.25), "heat_pump.cop")
    deg_cost_coeff = _non_negative_float32(
        config.get("deg_cost_coeff", 0.005),
        "heat_pump.deg_cost_coeff",
    )
    runtime_dt = _positive_float32(dt, "dt")
    runtime_episode_length = _positive_integer(
        episode_length, "episode_length"
    )
    episode_length_f32 = np.float32(runtime_episode_length)
    with np.errstate(
        over="ignore", under="ignore", divide="ignore", invalid="ignore"
    ):
        power_scale = np.float32(p_rated) / np.float32(p_rated_ref)
        c_eff = np.float32(c_th) * power_scale
        r_eff = np.float32(r_th) / power_scale
        thermal_step = np.float32(runtime_dt) / c_eff
        thermal_leak = np.float32(1.0) / r_eff
        alpha = thermal_step / r_eff
    _require_normal_float32_result(
        "heat_pump power scaling ratio", power_scale
    )
    _require_normal_float32_result("heat_pump scaled c_th", c_eff)
    _require_normal_float32_result("heat_pump scaled r_th", r_eff)
    _require_normal_float32_result(
        "heat_pump thermal timestep coefficient", thermal_step
    )
    _require_normal_float32_result(
        "heat_pump thermal leakage coefficient", thermal_leak
    )
    _require_normal_float32_result(
        "heat_pump discrete RC coefficient", alpha
    )
    if alpha > 1.0:
        raise ValueError(
            "heat_pump discrete RC coefficient dt/(R*C) must be at most "
            "1.0 for stable convex dynamics."
        )
    with np.errstate(over="ignore", invalid="ignore"):
        indoor_min = np.float32(theta_r) - np.float32(deadband)
        indoor_max = np.float32(theta_r) + np.float32(deadband)
    for name, value in (
        ("heat_pump minimum comfort temperature", indoor_min),
        ("heat_pump maximum comfort temperature", indoor_max),
    ):
        _finite_float32(value, name)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        maximum_heat_gain = np.float32(cop) * np.float32(p_rated)
        power_to_temperature = alpha * r_eff * np.float32(cop)
        maximum_heating_delta = (
            power_to_temperature * np.float32(p_rated)
        )
    for name, value in (
        ("heat-pump maximum heat gain", maximum_heat_gain),
        (
            "heat-pump electrical-to-temperature coefficient",
            power_to_temperature,
        ),
        (
            "heat-pump maximum heating temperature change",
            maximum_heating_delta,
        ),
    ):
        _finite_float32(value, name)
    _require_normal_float32_result(
        "heat_pump electrical-to-temperature coefficient",
        power_to_temperature,
    )

    # Stable convex dynamics admit an exact finite-horizon interval with a
    # geometric sum, even when float32 rounds (1 - alpha) to exactly one.
    beta = float(np.float32(1.0) - alpha)
    horizon = int(episode_length)
    decay = beta**horizon
    geometric_sum = (
        float(horizon)
        if beta == 1.0
        else (1.0 - decay) / (1.0 - beta)
    )
    minimum_additive_temperature = (
        float(alpha) * OUTDOOR_TEMP_MIN_C
    )
    maximum_additive_temperature = (
        float(alpha) * OUTDOOR_TEMP_MAX_C
        + float(maximum_heating_delta)
    )
    for name, value in (
        (
            "heat-pump minimum additive temperature change",
            minimum_additive_temperature,
        ),
        (
            "heat-pump maximum additive temperature change",
            maximum_additive_temperature,
        ),
    ):
        _finite_float32(value, name)
    minimum_after_horizon = (
        decay * float(indoor_min)
        + geometric_sum * minimum_additive_temperature
    )
    maximum_after_horizon = (
        decay * float(indoor_max)
        + geometric_sum * maximum_additive_temperature
    )
    minimum_reachable_temperature = min(
        float(indoor_min), float(minimum_after_horizon)
    )
    maximum_reachable_temperature = max(
        float(indoor_max), float(maximum_after_horizon)
    )
    for name, value in (
        (
            "heat-pump minimum reachable temperature",
            minimum_reachable_temperature,
        ),
        (
            "heat-pump maximum reachable temperature",
            maximum_reachable_temperature,
        ),
    ):
        _finite_float32(value, name)

    if sim_real == "real":
        raw_step_min = (
            beta * indoor_min + minimum_additive_temperature
        )
        raw_step_max = (
            beta * indoor_max + maximum_additive_temperature
        )
    else:
        raw_step_min = minimum_reachable_temperature
        raw_step_max = maximum_reachable_temperature
    maximum_step_margin = float(max(
        deadband,
        max(0.0, indoor_min - raw_step_min),
        max(0.0, raw_step_max - indoor_max),
    ))
    # XLA may fuse the affine RC operations while NumPy evaluates them
    # separately. Bound either association with a gamma_n guard over the
    # absolute operands; this matters when large temperatures nearly
    # cancel at a narrow comfort boundary.
    rounding_terms = (
        16
        if sim_real == "real"
        else 12 * runtime_episode_length + 4
    )
    rounding_fraction = (
        rounding_terms * np.finfo(np.float32).eps / 2.0
    )
    if rounding_fraction >= 1.0:
        raise ValueError(
            "heat_pump virtual horizon is too long for a finite "
            "float32 recurrence error bound."
        )
    gamma = (
        rounding_fraction / (1.0 - rounding_fraction)
    )
    recurrence_steps = 1 if sim_real == "real" else runtime_episode_length
    state_magnitude = max(
        abs(float(indoor_min)),
        abs(float(indoor_max)),
        abs(float(minimum_reachable_temperature)),
        abs(float(maximum_reachable_temperature)),
    )
    rounding_scale = (
        abs(float(beta)) * state_magnitude
        + recurrence_steps
        * (
            abs(float(alpha))
            * max(abs(OUTDOOR_TEMP_MIN_C), abs(OUTDOOR_TEMP_MAX_C))
            + abs(float(maximum_heating_delta))
        )
        + max(abs(float(indoor_min)), abs(float(indoor_max)))
    )
    recurrence_error = float(gamma) * float(rounding_scale)
    maximum_step_margin += recurrence_error
    maximum_step_margin_f32 = _float32_upper_bound(
        maximum_step_margin,
        "heat_pump maximum step violation",
    )
    maximum_normalised_step_margin = _require_finite_float32_ratio(
        "heat_pump maximum normalised step margin",
        maximum_step_margin_f32,
        deadband,
        episode_length_f32,
    )
    if sim_real == "real":
        physical_min = indoor_min
        physical_max = indoor_max
    else:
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
    maximum_normalised_terminal_margin = _require_finite_float32_ratio(
        "heat_pump maximum normalised terminal margin",
        maximum_terminal_difference_f32,
        deadband,
    )
    maximum_state_offset = max(
        abs(physical_min - theta_r),
        abs(physical_max - theta_r),
    )
    _require_finite_float32_ratio(
        "heat_pump maximum normalised observation state",
        maximum_state_offset,
        deadband,
    )
    _require_finite_float32_ratio(
        "heat_pump maximum terminal-urgency observation",
        maximum_terminal_difference_f32,
        1.0 / runtime_episode_length,
        deadband,
    )

    if sim_real == "real":
        # Match runtime float32 association at the four interval corners.
        # Rows are ambient extrema; columns are zero/full commands.
        with np.errstate(
            over="ignore", divide="ignore", invalid="ignore"
        ):
            minimum_ambient_temperature = np.float32(
                np.float32(beta) * np.float32(indoor_min)
                + np.float32(alpha) * np.float32(OUTDOOR_TEMP_MIN_C)
            )
            maximum_ambient_temperature = np.float32(
                np.float32(beta) * np.float32(indoor_max)
                + np.float32(alpha) * np.float32(OUTDOOR_TEMP_MAX_C)
            )
            ambient_extrema = np.asarray(
                [
                    minimum_ambient_temperature,
                    maximum_ambient_temperature,
                ],
                dtype=np.float32,
            )[:, None]
            command_extrema = np.asarray(
                [0.0, maximum_heating_delta], dtype=np.float32
            )[None, :]
            minimum_realised_delta = (
                np.float32(indoor_min) - ambient_extrema
            )
            maximum_realised_delta = (
                np.float32(indoor_max) - ambient_extrema
            )
            realised_delta_extrema = np.clip(
                command_extrema,
                minimum_realised_delta,
                maximum_realised_delta,
            )
            actual_power_extrema = (
                realised_delta_extrema / power_to_temperature
            )
            maximum_realised_delta = float(
                np.max(np.abs(realised_delta_extrema))
            )
            realised_delta_bound = _float32_upper_bound(
                maximum_realised_delta + recurrence_error,
                "heat-pump maximum reachable temperature delta",
            )
            maximum_actual_power = _float32_division_upper_bound(
                float(realised_delta_bound),
                float(power_to_temperature),
                "heat-pump maximum reachable actual power",
            )
        for name, values in (
            (
                "heat-pump ambient temperature extrema",
                ambient_extrema,
            ),
            (
                "heat-pump realised temperature-delta extrema",
                realised_delta_extrema,
            ),
            (
                "heat-pump actual-power extrema",
                actual_power_extrema,
            ),
        ):
            if not np.isfinite(values).all():
                raise ValueError(
                    f"{name} must remain finite in float32."
                )
    else:
        maximum_actual_power = p_rated
    maximum_actual_power = _float32_upper_bound(
        float(maximum_actual_power),
        "heat-pump maximum reachable actual power",
    )
    _float32_product_upper_bound(
        "heat-pump maximum local cost",
        maximum_actual_power,
        deg_cost_coeff,
        runtime_dt,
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
        max_actual_power=jnp.asarray(
            maximum_actual_power, dtype=jnp.float32
        ),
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
        action_nbins=action_nbins,
        action_type=action_type,
        sim_real=sim_real,
    )
