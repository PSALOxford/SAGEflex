"""Shared feeder measurement interpretation for grid environments.

The distribution and coupled transmission-distribution environments both need
the same three-phase feeder voltage semantics, but they hold their feeder
backend differently: one *is* the backend, the other nests it inside a coupled
backend.

Every function here therefore takes the feeder backend as an explicit argument
rather than reading it from ``self``. That is what lets the two environments be
true siblings: neither has to inherit from the other to reuse this code.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import chex
import jax.numpy as jnp
import numpy as np

from .logic import NetworkOutput, NetworkStateUpdate
from .networks.api import (
    NetworkStep,
    require_normal_float32,
    require_positive_float,
)
from .numerics import (
    float32_division_upper_bound as _float32_division_upper_bound,
    float32_reduction_upper_bound as _float32_reduction_bound,
)


if TYPE_CHECKING:  # pragma: no cover - typing only
    from .grid_env import GridEnv
    from .networks.distribution import DistributionBackend


AUTO_CAPACITY_SCALERS = {
    ("ieee13", 0.97, "default"): 60,
    ("ieee13", 0.95, "default"): 80,
    ("eulv_reduced", 0.97, "default"): 0.40,
    ("eulv_reduced", 0.95, "default"): 0.60,
    ("eulv_reduced", 0.95, "1000_plus"): 0.09,
    ("ieee123", 0.95, "default"): 15,
    ("ieee123", 0.95, "1000_plus"): 1.5,
}


def resolve_capacity_scaler(
    env_params: Any,
    network_name: str,
    num_controllable_devices: int,
) -> Any:
    """Select a tested feeder scale unless the config provides one."""
    capacity_scaler = env_params.capacity_scaler
    if capacity_scaler is None:
        voltage_key = round(float(env_params.v_min), 2)
        device_group = (
            "1000_plus" if num_controllable_devices >= 1000 else "default"
        )
        capacity_scaler = AUTO_CAPACITY_SCALERS.get(
            (network_name, voltage_key, device_group)
        )
        if capacity_scaler is None:
            capacity_scaler = AUTO_CAPACITY_SCALERS.get(
                (network_name, voltage_key, "default")
            )
        if capacity_scaler is None:
            raise ValueError(
                "No automatic capacity_scaler for "
                f"network_name={network_name!r}, "
                f"v_min={float(env_params.v_min):.3f}, "
                f"num_devices={num_controllable_devices}. Set "
                "EnvParams(capacity_scaler=...) explicitly."
            )
    return env_params.replace(
        capacity_scaler=require_positive_float(
            capacity_scaler,
            "capacity_scaler",
        )
    )


def voltage_constraint_scale(
    env: GridEnv,
    backend: DistributionBackend,
) -> chex.Array:
    """Return the finite float32 scale used by the feeder voltage constraint."""
    network = backend.network
    normalisation = require_normal_float32(
        (network.v_max - network.v_min) / 2.0 * env.episode_length,
        "distribution voltage constraint normalisation",
    )
    try:
        voltage_bound = env.network_numeric_bounds.voltage_abs_pu
        voltage_reference = np.float32(
            max(abs(network.v_min), abs(network.v_max), 1.0)
        )
        one_sided_margin_bound = _float32_reduction_bound(
            np.asarray([voltage_bound, voltage_reference], dtype=np.float32),
            "Maximum one-sided distribution voltage margin",
        )
        margin_bound = _float32_reduction_bound(
            np.asarray(
                [one_sided_margin_bound, one_sided_margin_bound],
                dtype=np.float32,
            ),
            "Maximum two-sided distribution voltage violation",
        )
        observation_denominator = require_normal_float32(
            max((env.env_params.v_max - env.env_params.v_min) / 2.0, 1.0e-6),
            "distribution voltage observation normalisation",
        )
        observation_numerator = _float32_reduction_bound(
            np.asarray([voltage_bound, 1.0], dtype=np.float32),
            "Maximum distribution voltage observation numerator",
        )
        _float32_division_upper_bound(
            float(margin_bound),
            float(normalisation),
            "Maximum normalised distribution voltage margin",
        )
        _float32_division_upper_bound(
            float(observation_numerator),
            float(observation_denominator),
            "Maximum normalised distribution voltage observation",
        )
    except ValueError as exc:
        raise ValueError(
            "Distribution voltage constraints and observations must remain "
            "finite in float32 over the backend output domain."
        ) from exc
    return jnp.asarray(normalisation, dtype=jnp.float32)


def interpret_feeder_step(
    env: GridEnv,
    backend_step: NetworkStep,
    backend: DistributionBackend,
    normalisation: chex.Array,
) -> NetworkOutput:
    """Interpret typed feeder measurements as voltage constraints.

    ``backend`` is explicit so a coupled environment can pass its nested feeder
    without inheriting from the distribution environment.
    """
    from .networks.distribution import DistributionMeasurements

    measurements = backend_step.measurements
    if not isinstance(measurements, DistributionMeasurements):
        raise TypeError(
            "Distribution feeder logic requires DistributionMeasurements."
        )
    network = backend.network
    num_phases = int(network.base_sl.shape[0])
    num_lines = int(network.pf_model.line_Yseries.shape[0])
    env._require_float32_shape(
        measurements.bus_voltage_pu,
        "distribution bus_voltage_pu",
        (num_phases,),
    )
    env._require_float32_shape(
        measurements.line_current_A,
        "distribution line_current_A",
        (num_lines, 3),
    )
    env._require_float32_shape(
        measurements.meter_voltage_pu,
        "distribution meter_voltage_pu",
        (env.num_agents,),
    )
    measurement_domain_valid = jnp.all(
        jnp.stack(
            (
                jnp.all(
                    jnp.abs(measurements.bus_voltage_pu)
                    <= env.network_numeric_bounds.voltage_abs_pu
                ),
                jnp.all(
                    jnp.abs(measurements.meter_voltage_pu)
                    <= env.network_numeric_bounds.voltage_abs_pu
                ),
                jnp.all(
                    jnp.abs(measurements.line_current_A)
                    <= env.network_numeric_bounds.line_current_abs_A
                ),
            )
        )
    )
    backend_step = backend_step.replace(
        status=backend_step.status.replace(
            converged=jnp.logical_and(
                backend_step.status.converged,
                measurement_domain_valid,
            )
        )
    )
    v_mag = measurements.bus_voltage_pu
    v_local_obs = measurements.meter_voltage_pu[env.device_to_agent]
    max_line_loading = jnp.max(measurements.line_current_A)
    # Restrict summaries to valid phases; absent phases are ignored by NaN
    # reductions exactly as in the original feeder implementation.
    v_valid = v_mag[network.non_zero_idx]
    v_A = jnp.where(network.non_zero_idx % 3 == 0, v_valid, jnp.nan)
    v_B = jnp.where(network.non_zero_idx % 3 == 1, v_valid, jnp.nan)
    v_C = jnp.where(network.non_zero_idx % 3 == 2, v_valid, jnp.nan)
    lower_margin = jnp.max(network.v_min - v_valid)
    upper_margin = jnp.max(v_valid - network.v_max)
    raw_violation, raw_margin = env._two_sided_constraint(
        lower_margin, upper_margin
    )
    converged = backend_step.status.converged
    failure_violation, failure_margin = env._solver_failure_constraint(
        converged
    )
    dtype = jnp.float32
    return NetworkOutput(
        backend_step=backend_step,
        state_update=NetworkStateUpdate(
            substation_power=backend_step.substation_p_kW,
            v_min_A=jnp.asarray(jnp.nanmin(v_A), dtype=dtype),
            v_max_A=jnp.asarray(jnp.nanmax(v_A), dtype=dtype),
            v_min_B=jnp.asarray(jnp.nanmin(v_B), dtype=dtype),
            v_max_B=jnp.asarray(jnp.nanmax(v_B), dtype=dtype),
            v_min_C=jnp.asarray(jnp.nanmin(v_C), dtype=dtype),
            v_max_C=jnp.asarray(jnp.nanmax(v_C), dtype=dtype),
            max_line_loading=jnp.asarray(max_line_loading, dtype=dtype),
        ),
        voltage_observation=jnp.asarray(v_local_obs, dtype=dtype),
        normalised_constraints={
            "voltage": jnp.asarray(raw_violation / normalisation, dtype=dtype),
            "network_failure": failure_violation,
        },
        raw_constraints={
            "voltage_pu": jnp.asarray(raw_violation, dtype=dtype),
            "network_failure_flag": failure_violation,
        },
        normalised_constraint_margins={
            "voltage": jnp.asarray(raw_margin / normalisation, dtype=dtype),
            "network_failure": failure_margin,
        },
        raw_constraint_margins={
            "voltage_pu": jnp.asarray(raw_margin, dtype=dtype),
            "network_failure_flag": failure_margin,
        },
        constraint_applicability={
            "voltage": converged,
            "network_failure": jnp.asarray(True, dtype=jnp.bool_),
        },
        telemetry={},
    )
