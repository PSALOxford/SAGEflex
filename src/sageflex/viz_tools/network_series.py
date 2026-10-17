"""Prepare physical network measurements for host-side plots."""

from collections.abc import Mapping
from typing import Any

import numpy as np


def substation_power_series(telemetry: Mapping[str, Any]) -> np.ndarray:
    """Return float32 ``(T,)`` feeder power, with NaN for failed feeder solves."""
    power = np.asarray(telemetry["substation_power_kW"], dtype=np.float32)
    network_converged = telemetry.get(
        "network_solver_converged",
        np.ones(power.shape, dtype=bool),
    )
    distribution_converged = np.asarray(
        telemetry.get("distribution_power_flow_converged", network_converged),
        dtype=bool,
    )
    # This exchange belongs to distribution substations. A transmission-only
    # failure does not invalidate the recorded feeder power.
    return np.where(distribution_converged, power, np.nan)
