"""Build-time parameter and numerical validation for ``HEMS``."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from .grid_validation import validate_grid_parameters
from .network_validation import (
    require_non_negative_float,
    require_normal_float32,
    require_positive_float,
)
from .numerics import (
    float32_division_upper_bound as _float32_division_upper_bound,
    float32_reduction_upper_bound as _float32_reduction_bound,
)


def resolve_hems_parameters(environment_parameters):
    """Resolve shared grid limits and the static device-capacity scale."""
    environment_parameters = validate_grid_parameters(environment_parameters)
    capacity_scale = (
        1.0
        if environment_parameters.capacity_scale is None
        else require_positive_float(
            environment_parameters.capacity_scale,
            "capacity_scale",
        )
    )
    return environment_parameters.replace(
        capacity_scale=capacity_scale,
        substation_import_limit=require_non_negative_float(
            environment_parameters.substation_import_limit,
            "substation_import_limit",
        ),
        substation_export_limit=require_non_negative_float(
            environment_parameters.substation_export_limit,
            "substation_export_limit",
        ),
    )


def copper_plate_constraint_scale(env, network) -> jnp.ndarray:
    """Validate HEMS network capacities and return its constraint scale."""
    required_limits = ("substation_import_limit_kW", "substation_export_limit_kW")
    if any(not hasattr(network, name) for name in required_limits):
        raise TypeError(
            "HEMS default logic requires a network with finite "
            "substation_import_limit_kW and substation_export_limit_kW values."
        )
    constraint_scale = max(
        network.substation_import_limit_kW,
        network.substation_export_limit_kW,
        1.0e-6,
    )
    normalisation = require_normal_float32(
        constraint_scale * env.episode_length,
        "HEMS substation constraint normalisation",
    )
    margin_bound = _float32_reduction_bound(
        np.asarray(
            [
                env.network_numeric_bounds.substation_p_abs_kW,
                max(
                    network.substation_import_limit_kW,
                    network.substation_export_limit_kW,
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
