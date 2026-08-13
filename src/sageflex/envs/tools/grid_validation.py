"""Build-time validation shared by researcher-facing grid environments."""

from __future__ import annotations

from typing import Any

from .network_validation import (
    require_non_negative_float,
    require_positive_float,
    require_voltage_bounds,
)


def validate_grid_parameters(environment_parameters: Any) -> Any:
    """Validate parameters shared by the built-in grid problems."""
    v_min, v_max = require_voltage_bounds(
        environment_parameters.v_min,
        environment_parameters.v_max,
        "distribution voltage bounds",
    )
    return environment_parameters.replace(
        solver_failure_penalty=require_non_negative_float(
            environment_parameters.solver_failure_penalty,
            "solver_failure_penalty",
        ),
        v_min=v_min,
        v_max=v_max,
        line_amp_limit=require_positive_float(
            environment_parameters.line_amp_limit,
            "line_amp_limit",
        ),
    )


def meter_bus_assignments(env) -> list[int | None]:
    """Resolve one requested network location per logical agent meter."""
    assignments: list[int | None] = []
    for agent, device_indices in zip(
        env.agents,
        env.agent_device_indices,
        strict=True,
    ):
        requested = {
            env.requested_device_net_indices[device_index]
            for device_index in device_indices
            if env.requested_device_net_indices[device_index] is not None
        }
        if len(requested) > 1:
            raise ValueError(
                f"Agent {agent!r} requests several network locations "
                f"{tuple(sorted(requested))}; one logical meter must map "
                "to exactly one network bus."
            )
        assignments.append(next(iter(requested), None))
    return assignments
