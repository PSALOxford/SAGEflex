"""Public environment exports loaded without importing numerical solvers."""

from __future__ import annotations

from importlib import import_module
from typing import Any


_EXPORT_MODULES = {
    "AgentSpec": ".device_catalog",
    "AgentDeviceMapping": ".tools.layout",
    "ArraySpec": ".types",
    "ConstraintSpec": ".device_catalog",
    "ConstraintNumericBounds": ".env_blocks",
    "ConstraintValues": ".types",
    "CopperPlateNetwork": ".networks",
    "CoreTransition": ".tools.transition",
    "DeviceSpec": ".device_catalog",
    "DeviceNumericBounds": ".env_blocks",
    "DistNetEnv": ".distnet_env",
    "EnvInterfaceError": ".tools.interface",
    "EnvState": ".types",
    "GridEnv": ".grid_env",
    "HEMS": ".hems",
    "NetworkBlock": ".networks",
    "NetworkNumericBounds": ".networks",
    "NetworkOutput": ".tools.transition",
    "NetworkStateUpdate": ".tools.transition",
    "NetworkStep": ".networks",
    "ProfileTelemetry": ".device_catalog",
    "ProfileValues": ".types",
    "SAGEflexBase": ".tools.env_base",
    "SAGEflexEnv": ".tools.interface",
    "SolverStatus": ".networks",
    "StateTelemetry": ".device_catalog",
    "StepCosts": ".types",
    "TelemetryField": ".tools.transition",
    "TimeStep": ".types",
    "TransDistNetEnv": ".trans_distnet_env",
    "TransitionContext": ".tools.transition",
    "array_spec": ".types",
    "build_profile_requirements": ".device_catalog",
    "gather_profile_values": ".tools.env_base",
    "build_environment": ".tools.construction",
    "tree_specs": ".types",
    "validate_env": ".tools.interface",
}

__all__ = tuple(_EXPORT_MODULES)


def __getattr__(name: str) -> Any:
    """Resolve one public symbol and cache it after the first access."""
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(name)
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value
