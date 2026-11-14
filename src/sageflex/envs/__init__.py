"""Public environment exports loaded without importing numerical solvers."""

from __future__ import annotations

from importlib import import_module
from typing import Any


_EXPORT_MODULES = {
    "AgentSpec": "..agents.agent",
    "AgentDeviceMapping": "..agents.agent",
    "ArraySpec": ".types",
    "ArrayTimeStep": ".types",
    "ConstraintSpec": "..devices.types",
    "ConstraintNumericBounds": "..devices.types",
    "ConstraintValues": ".types",
    "CopperPlateNetwork": "..networks",
    "CoreTransition": "..env_tools.telemetry",
    "DeviceSpec": "..devices.types",
    "DeviceNumericBounds": "..devices.types",
    "DistNetEnv": ".distnet_env",
    "EnvInterfaceError": "..env_tools.interface",
    "EnvState": ".types",
    "GridEnv": ".grid_env",
    "HEMS": ".hems",
    "NetworkBlock": "..networks",
    "NetworkNumericBounds": "..networks",
    "PowerFlowOutput": "..networks",
    "ProfileTelemetry": "..devices.types",
    "ProfileValues": ".types",
    "SAGEflexEnv": "..env_tools.interface",
    "SolverStatus": "..networks",
    "StateTelemetry": "..devices.types",
    "StepCosts": ".types",
    "TelemetryField": "..env_tools.telemetry",
    "TimeStep": ".types",
    "TransDistNetEnv": ".trans_distnet_env",
    "TransitionContext": "..env_tools.telemetry",
    "array_spec": ".types",
    "build_profile_requirements": "..data.assignments",
    "gather_profile_values": "..data.assignments",
    "build_environment": "..api",
    "tree_specs": ".types",
    "validate_env": "..env_tools.interface",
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
