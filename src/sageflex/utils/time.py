"""Shared host-side validation for regular experiment horizons."""

from __future__ import annotations

import math
from numbers import Real

import numpy as np


def resolve_regular_horizon(
    hours: object,
    dt: object,
) -> tuple[float, float, int]:
    """Return validated hours, timestep hours, and their exact step count."""
    validated: list[float] = []
    for value, name in ((hours, "hours"), (dt, "dt")):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a finite positive real scalar.")
        scalar = float(value)
        float32_value = np.float32(scalar)
        if (
            not math.isfinite(scalar)
            or scalar <= 0.0
            or not np.isfinite(float32_value)
            or float32_value <= 0.0
        ):
            raise ValueError(f"{name} must remain finite and positive in float32.")
        validated.append(scalar)

    ratio = validated[0] / validated[1]
    episode_length = round(ratio)
    tolerance = min(
        1.0e-6,
        max(1.0e-12, 8.0 * math.ulp(ratio)),
    )
    if not math.isclose(
        ratio,
        episode_length,
        rel_tol=0.0,
        abs_tol=tolerance,
    ):
        raise ValueError("hours / dt must be a positive integer.")
    if not 0 < episode_length <= np.iinfo(np.int32).max:
        raise ValueError("hours / dt must fit in a positive int32 horizon.")
    return validated[0], validated[1], int(episode_length)
