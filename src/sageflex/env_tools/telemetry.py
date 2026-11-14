"""Typed values shared by environment transitions and telemetry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import chex

from sageflex.networks.api import PowerFlowOutput
from sageflex.envs.types import ConstraintValues, EnvState, StepCosts
import jax.numpy as jnp


class TransitionContext(NamedTuple):
    """Physical intermediates retained only for telemetry."""

    key: chex.PRNGKey
    previous_state: Any
    actions: dict[str, chex.Array]
    device_output: Any
    agent_metrics: Any
    power_flow_output: PowerFlowOutput
    next_profile_values: Any


class CoreTransition(NamedTuple):
    """Transition result before the base class applies the episode boundary."""

    next_state: Any
    observations: dict[str, chex.Array]
    rewards: dict[str, chex.Array]
    costs: StepCosts
    constraints: ConstraintValues
    terminated: chex.Array  # bool scalar: task termination only
    telemetry_context: Any


@dataclass(frozen=True, slots=True)
class TelemetryField:
    """One named telemetry leaf with a fixed axis contract and physical unit."""

    name: str
    shape: tuple[int | str, ...]
    unit: str
    dtype: str = "float32"


def device_profile_values(
    env,
    state: EnvState,
    device_type: str,
    signal_name: str,
) -> jnp.ndarray:
    """Read a configured device profile using its exact-size axis."""
    if env.device_type_counts.get(device_type, 0) == 0:
        return jnp.empty((0,), dtype=jnp.float32)
    schema = env.device_specs_by_type[device_type].profile_schema

    return env.profile_signal_values(state, schema, signal_name)


def grid_telemetry_schema(env) -> tuple[TelemetryField, ...]:
    """Describe physical and learning signals for grid diagnostics."""
    fields = (
        TelemetryField("device_action_power_kW", ("device",), "kW"),
        TelemetryField("agent_action_power_kW", ("agent",), "kW"),
        TelemetryField("device_net_load_kW", ("device",), "kW"),
        TelemetryField("agent_net_load_kW", ("agent",), "kW"),
        *(
            TelemetryField(
                spec.state_telemetry.name,
                ("device",),
                spec.state_telemetry.unit,
            )
            for spec in env.device_specs
            if spec.state_telemetry is not None
        ),
        *(
            TelemetryField(
                spec.profile_telemetry.name,
                (env.device_type_counts.get(spec.type_name, 0),),
                spec.profile_telemetry.unit,
            )
            for spec in env.device_specs
            if spec.profile_telemetry is not None
        ),
        TelemetryField("import_price_GBP_per_kWh", ("agent",), "GBP/kWh"),
        TelemetryField("export_price_GBP_per_kWh", ("agent",), "GBP/kWh"),
        TelemetryField("reward", ("agent",), "normalised"),
        TelemetryField("agent_cost_GBP", ("agent",), "GBP"),
        TelemetryField("substation_power_kW", (), "kW"),
        TelemetryField("substation_reactive_power_kVAr", (), "kVAr"),
        TelemetryField("network_solver_converged", (), "bool", "bool"),
        TelemetryField("network_solver_residual", (), "solver residual"),
        TelemetryField("network_solver_iterations", (), "count", "int32"),
        TelemetryField("v_min_A_pu", (), "pu"),
        TelemetryField("v_max_A_pu", (), "pu"),
        TelemetryField("v_min_B_pu", (), "pu"),
        TelemetryField("v_max_B_pu", (), "pu"),
        TelemetryField("v_min_C_pu", (), "pu"),
        TelemetryField("v_max_C_pu", (), "pu"),
    )
    return fields + env._network_telemetry_schema()


def grid_telemetry(
    env,
    transition: CoreTransition,
) -> dict[str, chex.Array]:
    """Build telemetry from the already-computed grid transition."""
    context = transition.telemetry_context

    next_state = transition.next_state
    buffers = context.device_output.buffers
    agent_schema = env.agent_spec.profile_schema
    telemetry = {
        "device_action_power_kW": buffers.actual_power,
        "agent_action_power_kW": env.mapping.sum_device_values_to_agents(
            buffers.actual_power
        ),
        "device_net_load_kW": buffers.net_load_contributions,
        "agent_net_load_kW": context.agent_metrics.net_load,
        **{
            spec.state_telemetry.name: getattr(next_state, spec.state_field)
            for spec in env.device_specs
            if spec.state_telemetry is not None
        },
        **{
            spec.profile_telemetry.name: device_profile_values(
                env,
                context.previous_state,
                spec.type_name,
                spec.profile_telemetry.signal,
            )
            for spec in env.device_specs
            if spec.profile_telemetry is not None
        },
        "import_price_GBP_per_kWh": env.profile_signal_values(
            context.previous_state, agent_schema, "import_price"
        ),
        "export_price_GBP_per_kWh": env.profile_signal_values(
            context.previous_state, agent_schema, "export_price"
        ),
        "reward": jnp.stack([transition.rewards[agent] for agent in env.agents]),
        "agent_cost_GBP": transition.costs.raw_agent,
        "substation_power_kW": next_state.substation_p_kW,
        "substation_reactive_power_kVAr": (context.power_flow_output.substation_q_kVAr),
        "network_solver_converged": (context.power_flow_output.status.converged),
        "network_solver_residual": (context.power_flow_output.status.residual),
        "network_solver_iterations": (context.power_flow_output.status.iterations),
        "v_min_A_pu": next_state.v_min_A,
        "v_max_A_pu": next_state.v_max_A,
        "v_min_B_pu": next_state.v_min_B,
        "v_max_B_pu": next_state.v_max_B,
        "v_min_C_pu": next_state.v_min_C,
        "v_max_C_pu": next_state.v_max_C,
    }
    return {**telemetry, **env.network_telemetry(context.power_flow_output)}
