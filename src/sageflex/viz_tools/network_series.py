"""Prepare physical network measurements for host-side plots."""

from collections.abc import Mapping
from typing import Any

import numpy as np


def slack_power_series(telemetry: Mapping[str, Any]) -> np.ndarray:
    """Return float32 ``(T,)`` slack power, with NaN for failed source solves."""
    power = np.asarray(telemetry["slack_power_kW"], dtype=np.float32)
    network_converged = telemetry.get(
        "network_solver_converged",
        np.ones(power.shape, dtype=bool),
    )
    distribution_converged = np.asarray(
        telemetry.get("distribution_power_flow_converged", network_converged),
        dtype=bool,
    )
    # Coupled networks report distribution imports even if only transmission fails.
    return np.where(distribution_converged, power, np.nan)
