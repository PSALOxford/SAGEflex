"""Public environment exports loaded without importing numerical solvers."""

from __future__ import annotations

from importlib import import_module
from typing import Any


_EXPORT_MODULES = {
    "AccountingOutput": ".logic",
    "AgentSpec": ".device_catalog",
    "AgentDeviceMapping": ".layout",
    "ArraySpec": ".types",
    "BUILTIN_ENVS": ".registry",
    "ConstraintSpec": ".device_catalog",
    "ConstraintNumericBounds": ".env_blocks",
    "ConstraintValues": ".types",
    "CopperPlateBackend": ".networks",
    "CoreTransition": ".logic",
    "DEFAULT_ENV_LOGIC": ".logic",
    "DISTNET_V0_DIFFERENTIABILITY": ".differentiability",
    "DeviceSpec": ".device_catalog",
    "DeviceNumericBounds": ".env_blocks",
    "DifferentiabilitySignature": ".differentiability",
    "DistNetEnv": ".distnet_env",
    "EnvInterfaceError": ".interface",
    "EnvLogic": ".logic",
    "EnvState": ".types",
    "GridEnv": ".grid_env",
    "HEMS": ".hems",
    "HEMS_COPPER_PLATE_ACTION_DIFFERENTIABILITY": ".differentiability",
    "NetworkBackend": ".networks",
    "NetworkNumericBounds": ".networks",
    "NetworkOutput": ".logic",
    "NetworkStateUpdate": ".logic",
    "NetworkStep": ".networks",
    "ProfileTelemetry": ".device_catalog",
    "ProfileValues": ".types",
    "SAGEflexBase": ".env_base",
    "SAGEflexEnv": ".interface",
    "SolverStatus": ".networks",
    "StateTelemetry": ".device_catalog",
    "StepCosts": ".types",
    "TRANSDISTNET_V0_DIFFERENTIABILITY": ".differentiability",
    "TelemetryField": ".logic",
    "TimeStep": ".types",
    "TransDistNetEnv": ".trans_distnet_env",
    "TransitionContext": ".logic",
    "array_spec": ".types",
    "build_profile_requirements": ".device_catalog",
    "gather_profile_values": ".env_base",
    "make_env": ".registry",
    "tree_specs": ".types",
    "validate_env": ".interface",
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
