"""Build-time checks and typed measurement support for feeder environments.

The scientific state, observation, and constraint equations stay in the
concrete environment modules. This file owns repeated parameter validation,
float32 bounds, and typed feeder measurement checks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import chex
import jax.numpy as jnp
import numpy as np

from ..networks.api import (
    NetworkStep,
    require_non_negative_float,
    require_normal_float32,
    require_positive_float,
)
from ..numerics import (
    float32_division_upper_bound as _float32_division_upper_bound,
    float32_reduction_upper_bound as _float32_reduction_bound,
)


if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..grid_env import GridEnv
    from ..networks.distribution import (
        DistributionBackend,
        DistributionMeasurements,
    )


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


def resolve_distribution_env_params(
    env: GridEnv,
    env_params: Any,
    network_name: str,
) -> Any:
    """Validate and resolve distribution parameters before device build."""
    from ..networks.distribution import require_distribution_pf_mode

    env_params = env._validate_grid_params(env_params)
    env_params = env_params.replace(
        feeder_base_load_scale=require_non_negative_float(
            env_params.feeder_base_load_scale,
            "feeder_base_load_scale",
        ),
        distribution_pf_mode=require_distribution_pf_mode(
            env_params.distribution_pf_mode
        ),
    )
    return resolve_capacity_scaler(
        env_params,
        network_name,
        env.num_controllable_devices,
    )


def require_distribution_backend(
    network_backend: Any,
    env_params: Any,
) -> DistributionBackend:
    """Require an injected feeder to match recorded experiment parameters."""
    from ..networks.distribution import DistributionBackend

    if not isinstance(network_backend, DistributionBackend):
        raise TypeError(
            "Distribution environments require a DistributionBackend."
        )
    if (
        network_backend.network.feeder_base_load_scale
        != env_params.feeder_base_load_scale
    ):
        raise ValueError(
            "Injected DistributionBackend feeder_base_load_scale must match "
            "the environment parameters."
        )
    if network_backend.distribution_pf_mode != env_params.distribution_pf_mode:
        raise ValueError(
            "Injected DistributionBackend distribution_pf_mode must match "
            "the environment parameters."
        )
    return network_backend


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


class ValidatedFeederStep(NamedTuple):
    """Checked physical arrays consumed by concrete environment equations."""

    backend_step: NetworkStep
    measurements: DistributionMeasurements
    valid_bus_voltage_pu: chex.Array  # float32 (N_energised,)
    phase_a_voltage_pu: chex.Array
    phase_b_voltage_pu: chex.Array
    phase_c_voltage_pu: chex.Array


def validate_feeder_step(
    env: GridEnv,
    backend_step: NetworkStep,
    backend: DistributionBackend,
) -> ValidatedFeederStep:
    """Validate feeder measurements and extract shared physical state."""
    from ..networks.distribution import DistributionMeasurements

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
    bus_voltage = measurements.bus_voltage_pu
    # Restrict summaries to valid phases; absent phases are ignored by NaN
    # reductions exactly as in the original feeder implementation.
    valid_bus_voltage = bus_voltage[network.non_zero_idx]
    phase_a_voltage = jnp.where(
        network.non_zero_idx % 3 == 0,
        valid_bus_voltage,
        jnp.nan,
    )
    phase_b_voltage = jnp.where(
        network.non_zero_idx % 3 == 1,
        valid_bus_voltage,
        jnp.nan,
    )
    phase_c_voltage = jnp.where(
        network.non_zero_idx % 3 == 2,
        valid_bus_voltage,
        jnp.nan,
    )
    return ValidatedFeederStep(
        backend_step=backend_step,
        measurements=measurements,
        valid_bus_voltage_pu=valid_bus_voltage,
        phase_a_voltage_pu=phase_a_voltage,
        phase_b_voltage_pu=phase_b_voltage,
        phase_c_voltage_pu=phase_c_voltage,
    )
