"""Environment-facing network blocks, loaded on demand.

Blocks map agent meter injections to physical buses and return measurements
and solver status. The power-flow equations live in ``sageflex.networks``;
that lower layer does not define agent rewards or observations.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any


_EXPORT_MODULES = {
    "NetworkBlock": ".api",
    "NetworkNumericBounds": ".api",
    "NetworkNumericPrecision": ".api",
    "NetworkStep": ".api",
    "SolverStatus": ".api",
    "StatelessNetworkState": ".api",
    "CopperPlateNetwork": ".copper_plate",
    "CopperPlateMeasurements": ".copper_plate",
    "DistributionNetwork": ".distribution",
    "DistributionMeasurements": ".distribution",
    "TransmissionDistributionNetwork": ".transmission_distribution",
    "TransmissionDistributionMeasurements": ".transmission_distribution",
    "TransmissionDistributionState": ".transmission_distribution",
    "TransmissionMeasurements": ".transmission_distribution",
}

__all__ = tuple(_EXPORT_MODULES)


def __getattr__(name: str) -> Any:
    """Load only the numerical network explicitly requested by the caller."""
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(name)
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value
