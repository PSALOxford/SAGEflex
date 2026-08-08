"""Build-time parameter and numerical validation for ``HEMS``."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from .grid_validation import validate_grid_params
from .network_validation import (
    require_non_negative_float,
    require_normal_float32,
    require_positive_float,
)
from .numerics import (
    float32_division_upper_bound as _float32_division_upper_bound,
    float32_reduction_upper_bound as _float32_reduction_bound,
)


def resolve_hems_params(env_params):
    """Resolve shared grid limits and the static device-capacity scale."""
    env_params = validate_grid_params(env_params)
    capacity_scaler = (
        1.0
        if env_params.capacity_scaler is None
        else require_positive_float(
            env_params.capacity_scaler,
            "capacity_scaler",
        )
    )
    return env_params.replace(
        capacity_scaler=capacity_scaler,
        substation_cap=require_non_negative_float(
            env_params.substation_cap,
            "substation_cap",
        ),
        substation_cap_reverse=require_non_negative_float(
            env_params.substation_cap_reverse,
            "substation_cap_reverse",
        ),
    )


def copper_plate_constraint_scale(env, network) -> jnp.ndarray:
    """Validate HEMS network capacities and return its constraint scale."""
    required_capacities = ("substation_cap_kW", "substation_reverse_cap_kW")
    if any(not hasattr(network, name) for name in required_capacities):
        raise TypeError(
            "HEMS default logic requires a network with finite "
            "substation_cap_kW and substation_reverse_cap_kW values."
        )
    cap_scale = max(
        network.substation_cap_kW,
        network.substation_reverse_cap_kW,
        1.0e-6,
    )
    normalisation = require_normal_float32(
        cap_scale * env.episode_length,
        "HEMS substation constraint normalisation",
    )
    margin_bound = _float32_reduction_bound(
        np.asarray(
            [
                env.network_numeric_bounds.substation_p_abs_kW,
                max(
                    network.substation_cap_kW,
                    network.substation_reverse_cap_kW,
                ),
            ],
            dtype=np.float32,
        ),
        "Maximum HEMS substation margin",
    )
    try:
        _float32_division_upper_bound(
            float(margin_bound),
            float(normalisation),
            "Maximum normalised HEMS substation margin",
        )
    except ValueError as exc:
        raise ValueError(
            "Maximum normalised HEMS substation constraint must remain "
            "finite in float32."
        ) from exc
    return jnp.asarray(normalisation, dtype=jnp.float32)
