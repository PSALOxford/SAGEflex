"""Grid-specific execution and telemetry tools."""

from __future__ import annotations

from sageflex.envs.tools import device_execution, env_validation

import chex
import jax
import jax.numpy as jnp

from ...jaxmarl_util.spaces import Box, Discrete, MultiDiscrete, Space
from .transition import (
    CoreTransition,
    TelemetryField,
    TransitionContext,
)
from ..types import (
    AgentStepMetrics,
    EnvState,
    StepBuffers,
)


def define_grid_action_spaces(env) -> dict[str, Space]:
    """Flatten each agent's configured device-action vectors in device order."""
    action_spaces: dict[str, Space] = {}
    for agent_index, agent in enumerate(env.agents):
        component_spaces = tuple(
            env.controllable_action_spaces[int(position)]
            for position in env.mapping.agent_controllable_positions[agent_index]
        )
        if env.action_type == "continuous":
            action_spaces[agent] = Box(
                -1.0,
                1.0,
                (env.agent_action_dims[agent_index],),
                dtype=jnp.float32,
            )
        elif env.action_type == "discrete":
            category_counts: list[int] = []
            for space in component_spaces:
                if isinstance(space, Discrete):
                    category_counts.append(int(space.n))
                elif isinstance(space, MultiDiscrete):
                    category_counts.extend(
                        int(value) for value in space.num_categories.tolist()
                    )
                else:  # Construction validates every device space first.
                    raise TypeError(
                        f"Device action space for {agent!r} is not categorical."
                    )
            action_spaces[agent] = MultiDiscrete(
                tuple(category_counts)
            )
        else:
            raise ValueError(
                f"Unsupported environment action_type={env.action_type!r}."
            )
    return action_spaces


def broadcast_agent_commands(
    env,
    actions: dict[str, chex.Array],
) -> jnp.ndarray:
    """Repeat one float32 scalar agent command over its physical components."""
    commands = env.mapping.stack_agent_dict(actions)
    expected_shape = (env.num_agents, 1)
    if commands.shape != expected_shape:
        raise ValueError(
            "Each agent command must have shape (1,); stacked shape must be "
            f"{expected_shape}, received {commands.shape}."
        )
    return commands[:, 0][env.action_component_to_agent]


def aggregate_agent_metrics(
    env,
    state: EnvState,
    buffers: StepBuffers,
) -> AgentStepMetrics:
    """Aggregate device accounting and apply the meter import/export tariff."""
    device_metrics = jnp.concatenate(
        [
            buffers.net_load_contributions[:, None],
            buffers.local_raw_cost[:, None],
            buffers.raw_constraints,
            buffers.normalised_constraints,
        ],
        axis=1,
    )
    metrics = env.mapping.sum_device_values_to_agents(device_metrics)
    constraint_start = 2
    normalised_start = constraint_start + env.num_agent_constraints
    agent_net_load = metrics[:, 0]
    agent_schema = env.agent_spec.profile_schema
    import_price = env.profile_signal_values(state, agent_schema, "import_price")
    export_price = env.profile_signal_values(state, agent_schema, "export_price")
    energy_cost = (
        jax.nn.relu(agent_net_load) * import_price
        - jax.nn.relu(-agent_net_load) * export_price
    ) * env.dt

    # A constraint owned by several devices uses the worst signed margin.
    margin_shape = (env.num_agents, env.num_agent_constraints)
    missing_margins = jnp.full(margin_shape, -jnp.inf, dtype=jnp.float32)
    raw_margins = missing_margins.at[env.device_to_agent].max(
        buffers.raw_constraint_margins
    )
    normalised_margins = missing_margins.at[env.device_to_agent].max(
        buffers.normalised_constraint_margins
    )
    # Ownership is static; a terminal target is checked only at the horizon.
    terminal_constraints = jnp.asarray(
        [constraint.terminal for constraint in env.agent_constraint_specs],
        dtype=jnp.bool_,
    )
    is_final_transition = state.t >= env.episode_length - 1
    applicability = env.agent_constraint_applicability & (
        ~terminal_constraints | is_final_transition
    )
    return AgentStepMetrics(
        net_load=agent_net_load.astype(jnp.float32),
        raw_cost=(metrics[:, 1] + energy_cost).astype(jnp.float32),
        raw_constraints=metrics[:, constraint_start:normalised_start].astype(
            jnp.float32
        ),
        normalised_constraints=metrics[:, normalised_start:].astype(jnp.float32),
        raw_constraint_margins=jnp.where(
            applicability, raw_margins, 0.0
        ).astype(jnp.float32),
        normalised_constraint_margins=jnp.where(
            applicability, normalised_margins, 0.0
        ).astype(jnp.float32),
        constraint_applicability=applicability,
    )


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
    if schema is None:
        raise ValueError(
            f"Built-in device {device_type!r} has no profile schema."
        )
    return env.profile_signal_values(state, schema, signal_name)


def aggregate_agent_net_demand(env, state: EnvState) -> jnp.ndarray:
    """Aggregate passive demand/generation profiles by owning agent."""
    agent_net_demand = jnp.zeros((env.num_agents,), dtype=jnp.float32)
    for spec in env.device_specs:
        telemetry = spec.profile_telemetry
        if telemetry is None or telemetry.net_demand_sign == 0.0:
            continue
        device_type = spec.type_name
        if env.device_type_counts.get(device_type, 0) == 0:
            continue
        schema = spec.profile_schema
        if schema is None:
            raise ValueError(
                f"Built-in device {device_type!r} has no profile schema."
            )
        values = env.profile_signal_values(
            state,
            schema,
            telemetry.signal,
        )
        owners = jnp.asarray(
            env.episode_provider.profile_plan.group(
                schema.group
            ).owner_indices,
            dtype=jnp.int32,
        )
        agent_net_demand = agent_net_demand.at[owners].add(
            telemetry.net_demand_sign * values
        )
    return agent_net_demand.astype(jnp.float32)


def device_observation_features(
    env,
    state: EnvState,
    remaining_episode_fraction: chex.Array,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Return resource, urgency and weather, each shaped (controllable devices,).

    The time input is a fraction of the episode, not a count of steps. Typed
    device batches run independently; their outputs return to control order.
    """
    observation_positions: list[jnp.ndarray] = []
    typed_observations: list[jnp.ndarray] = []
    for plan in env.controllable_device_batch_plans:
        resource, urgency = jax.vmap(
            plan.spec.block_class.observe,
            in_axes=(0, None, 0, None, 0),
        )(
            plan.batched_blocks,
            state,
            plan.device_indices,
            remaining_episode_fraction,
            device_execution.batch_profile_values(state, plan),
        )
        batch_size = int(plan.device_indices.shape[0])
        resource = env_validation.require_float32_batch(
            resource,
            f"{plan.spec.type_name}.observe resource",
            batch_size,
        )
        urgency = env_validation.require_float32_batch(
            urgency,
            f"{plan.spec.type_name}.observe urgency",
            batch_size,
        )
        observation_positions.append(plan.control_positions)
        typed_observations.append(jnp.stack([resource, urgency], axis=1))
    resource_and_urgency = jnp.zeros(
        (env.num_controllable_devices, 2), dtype=jnp.float32
    ).at[jnp.concatenate(observation_positions)].set(
        jnp.concatenate(typed_observations, axis=0)
    )

    outdoor_temperature = _normalised_outdoor_temperature(env, state)
    return (
        resource_and_urgency[:, 0],
        resource_and_urgency[:, 1],
        outdoor_temperature,
    )


def _normalised_outdoor_temperature(env, state: EnvState) -> jnp.ndarray:
    """Place heat-pump weather in control order; other device rows are zero."""
    outdoor_temperature = jnp.zeros(
        (env.num_controllable_devices,), dtype=jnp.float32
    )
    for plan in env.device_plans_by_type.get("heat_pump", ()):
        outdoor_temp = device_execution.batch_profile_values(state, plan)["outdoor_temp"]
        target_rows = plan.profile_target_rows
        normalised = (
            outdoor_temp - env.outdoor_temp_min[target_rows]
        ) / env.outdoor_temp_normalisation[target_rows]
        outdoor_temperature = outdoor_temperature.at[
            plan.control_positions
        ].set(normalised)
    return outdoor_temperature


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
    if not isinstance(context, TransitionContext):
        raise TypeError(
            "telemetry requires the standard TransitionContext; "
            "a custom transition must also define its telemetry builder."
        )
    next_state = transition.next_state
    buffers = context.device_step.buffers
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
        "reward": jnp.stack(
            [transition.rewards[agent] for agent in env.agents]
        ),
        "agent_cost_GBP": transition.costs.raw_agent,
        "substation_power_kW": next_state.substation_power,
        "substation_reactive_power_kVAr": (
            context.network_step.substation_q_kVAr
        ),
        "network_solver_converged": (
            context.network_step.status.converged
        ),
        "network_solver_residual": (
            context.network_step.status.residual
        ),
        "network_solver_iterations": (
            context.network_step.status.iterations
        ),
        "v_min_A_pu": next_state.v_min_A,
        "v_max_A_pu": next_state.v_max_A,
        "v_min_B_pu": next_state.v_min_B,
        "v_max_B_pu": next_state.v_max_B,
        "v_min_C_pu": next_state.v_min_C,
        "v_max_C_pu": next_state.v_max_C,
    }
    return {**telemetry, **env.network_telemetry(context.network_step)}
