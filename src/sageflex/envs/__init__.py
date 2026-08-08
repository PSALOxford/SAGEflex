"""Public environment exports loaded without importing numerical solvers."""

from __future__ import annotations

from importlib import import_module
from typing import Any


_EXPORT_MODULES = {
    "AccountingOutput": ".tools.logic",
    "AgentSpec": ".device_catalog",
    "AgentDeviceMapping": ".tools.layout",
    "ArraySpec": ".types",
    "BUILTIN_ENVS": ".tools.registry",
    "ConstraintSpec": ".device_catalog",
    "ConstraintNumericBounds": ".env_blocks",
    "ConstraintValues": ".types",
    "CopperPlateNetwork": ".networks",
    "CoreTransition": ".tools.logic",
    "DEFAULT_ENV_LOGIC": ".tools.logic",
    "DISTNET_V0_DIFFERENTIABILITY": ".tools.differentiability",
    "DeviceSpec": ".device_catalog",
    "DeviceNumericBounds": ".env_blocks",
    "DifferentiabilitySignature": ".tools.differentiability",
    "DistNetEnv": ".distnet_env",
    "EnvInterfaceError": ".tools.interface",
    "EnvLogic": ".tools.logic",
    "EnvState": ".types",
    "GridEnv": ".grid_env",
    "HEMS": ".hems",
    "HEMS_COPPER_PLATE_ACTION_DIFFERENTIABILITY": ".tools.differentiability",
    "NetworkBlock": ".networks",
    "NetworkNumericBounds": ".networks",
    "NetworkOutput": ".tools.logic",
    "NetworkStateUpdate": ".tools.logic",
    "NetworkStep": ".networks",
    "ProfileTelemetry": ".device_catalog",
    "ProfileValues": ".types",
    "SAGEflexBase": ".tools.env_base",
    "SAGEflexEnv": ".tools.interface",
    "SolverStatus": ".networks",
    "StateTelemetry": ".device_catalog",
    "StepCosts": ".types",
    "TRANSDISTNET_V0_DIFFERENTIABILITY": ".tools.differentiability",
    "TelemetryField": ".tools.logic",
    "TimeStep": ".types",
    "TransDistNetEnv": ".trans_distnet_env",
    "TransitionContext": ".tools.logic",
    "array_spec": ".types",
    "build_profile_requirements": ".device_catalog",
    "gather_profile_values": ".tools.env_base",
    "make_env": ".tools.registry",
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
