"""Research-facing template for device-based grid-control environments."""

from __future__ import annotations

from typing import Any

import chex
from flax import struct
import jax
import jax.numpy as jnp

from ..jaxmarl_util.spaces import Box, Discrete, MultiDiscrete, Space
from .env_base import SAGEflexBase, gather_profile_values
from .logic import (
    AccountingOutput,
    CoreTransition,
    DEFAULT_ENV_LOGIC,
    NetworkOutput,
    TelemetryField,
    TransitionContext,
)
from .networks.api import (
    NetworkBackend,
    NetworkStep,
    require_non_negative_float,
    require_positive_float,
    require_voltage_bounds,
)
from .types import (
    AgentStepMetrics,
    ConstraintValues,
    DeviceStep,
    EnvState,
    EpisodeStep,
    ProfileValues,
    StepBuffers,
    StepCosts,
)


@struct.dataclass
class State(EnvState):
    """Fixed-shape physical and network state for grid-control problems."""

    substation_power: chex.Array  # float32 scalar, kW
    v_min_A: chex.Array  # float32 scalar, pu
    v_max_A: chex.Array  # float32 scalar, pu
    v_min_B: chex.Array  # float32 scalar, pu
    v_max_B: chex.Array  # float32 scalar, pu
    v_min_C: chex.Array  # float32 scalar, pu
    v_max_C: chex.Array  # float32 scalar, pu
    max_line_loading: chex.Array  # float32 scalar, backend-defined loading unit
    network_state: Any  # backend-specific fixed-shape PyTree


class GridEnv(SAGEflexBase):
    """Readable RL formulation shared by the built-in grid environments.

    A new grid experiment normally overrides one of the methods in this class.
    Construction, batching, JIT boundaries, horizon handling, validation, and
    public ``TimeStep`` construction remain in ``SAGEflexBase``.
    """

    State = State

    @staticmethod
    def _validate_grid_params(env_params: Any) -> Any:
        """Validate parameters shared by the built-in grid problems."""
        v_min, v_max = require_voltage_bounds(
            env_params.v_min,
            env_params.v_max,
            "distribution voltage bounds",
        )
        return env_params.replace(
            solver_failure_penalty=require_non_negative_float(
                env_params.solver_failure_penalty,
                "solver_failure_penalty",
            ),
            v_min=v_min,
            v_max=v_max,
            line_amp_limit=require_positive_float(
                env_params.line_amp_limit,
                "line_amp_limit",
            ),
        )

    # 1. State ---------------------------------------------------------------
    def build_state(
        self,
        t: chex.Array,
        soc: chex.Array,
        indoor_temp: chex.Array,
        gen_p_prev: chex.Array,
        profile_values: ProfileValues,
        substation_power: chex.Array,
        v_min_A: chex.Array,
        v_max_A: chex.Array,
        v_min_B: chex.Array,
        v_max_B: chex.Array,
        v_min_C: chex.Array,
        v_max_C: chex.Array,
        max_line_loading: chex.Array,
        user_state: Any,
        network_state: Any,
    ) -> State:
        """Build the fixed-shape state carried by reset and transition."""
        dtype = jnp.float32
        return self.State(
            t=jnp.asarray(t, dtype=jnp.int32),
            soc=jnp.asarray(soc, dtype=dtype),
            indoor_temp=jnp.asarray(indoor_temp, dtype=dtype),
            gen_p_prev=jnp.asarray(gen_p_prev, dtype=dtype),
            profile_values=profile_values,
            substation_power=jnp.asarray(substation_power, dtype=dtype),
            v_min_A=jnp.asarray(v_min_A, dtype=dtype),
            v_max_A=jnp.asarray(v_max_A, dtype=dtype),
            v_min_B=jnp.asarray(v_min_B, dtype=dtype),
            v_max_B=jnp.asarray(v_max_B, dtype=dtype),
            v_min_C=jnp.asarray(v_min_C, dtype=dtype),
            v_max_C=jnp.asarray(v_max_C, dtype=dtype),
            max_line_loading=jnp.asarray(max_line_loading, dtype=dtype),
            user_state=user_state,
            network_state=network_state,
        )

    def initial_user_state(
        self,
        key: chex.PRNGKey,
        state: EnvState,
    ) -> Any:
        """Create optional fixed-structure research state at reset."""
        del key, state
        return ()

    def update_user_state(
        self,
        key: chex.PRNGKey,
        previous_state: EnvState,
        actions: dict[str, chex.Array],
        provisional_next_state: EnvState,
    ) -> Any:
        """Advance optional research state after the physical transition."""
        del key, actions, provisional_next_state
        return previous_state.user_state

    # 2. Actions -------------------------------------------------------------
    def define_action_spaces(self) -> dict[str, Space]:
        """Expose one scalar control per controllable device owned by an agent."""
        action_spaces: dict[str, Space] = {}
        for agent_idx, agent in enumerate(self.agents):
            component_spaces = tuple(
                self.all_device_instances[device_idx].get_action_space()
                for device_idx in self.agent_controllable_device_indices[agent_idx]
            )
            if self.action_type == "continuous":
                if any(
                    not isinstance(space, Box)
                    or space.shape != (1,)
                    or jnp.dtype(space.dtype) != jnp.float32
                    or space.low != -1.0
                    or space.high != 1.0
                    for space in component_spaces
                ):
                    raise TypeError(
                        "Continuous grid control requires one float32 "
                        "Box[-1, 1] scalar per controllable device owned by "
                        f"{agent!r}."
                    )
                action_spaces[agent] = Box(
                    -1.0,
                    1.0,
                    (len(component_spaces),),
                    dtype=jnp.float32,
                )
            elif self.action_type == "discrete":
                if any(
                    not isinstance(space, Discrete)
                    for space in component_spaces
                ):
                    raise TypeError(
                        "Discrete grid control requires one categorical "
                        f"scalar per controllable device owned by {agent!r}."
                    )
                action_spaces[agent] = MultiDiscrete(
                    tuple(int(space.n) for space in component_spaces)
                )
            else:
                raise ValueError(
                    f"Unsupported environment action_type={self.action_type!r}."
                )
        return action_spaces

    def apply_actions(
        self,
        actions: dict[str, chex.Array],
    ) -> jnp.ndarray:
        """Place grouped agent controls into the physical ``(D, 1)`` buffer."""
        grouped = [actions[agent].astype(jnp.float32) for agent in self.agents]
        controllable = jnp.concatenate(grouped, axis=0)[:, None]
        return self.mapping.controllable_actions_to_device_buffer(controllable)

    # 3. Observation ---------------------------------------------------------
    def observe(
        self,
        state: EnvState,
        voltage_observation: chex.Array,
    ) -> dict[str, chex.Array]:
        """Build time/resource/load/price/weather/urgency/voltage features."""
        t_safe = jnp.minimum(state.t, self.episode_length - 1)
        remaining_steps = (
            jnp.maximum(
                jnp.asarray(1.0, dtype=jnp.float32),
                jnp.asarray(self.episode_length - t_safe, dtype=jnp.float32),
            )
            * self.inverse_episode_length
        )

        observation_positions: list[jnp.ndarray] = []
        typed_observations: list[jnp.ndarray] = []
        for plan in self.controllable_device_batch_plans:
            resource, urgency = jax.vmap(
                plan.spec.block_cls.observe,
                in_axes=(0, None, 0, None, 0),
            )(
                plan.batched_blocks,
                state,
                plan.device_indices,
                remaining_steps,
                self._batch_profile_values(state, plan),
            )
            batch_size = int(plan.device_indices.shape[0])
            resource = self._require_float32_batch(
                resource,
                f"{plan.spec.type_name}.observe resource",
                batch_size,
            )
            urgency = self._require_float32_batch(
                urgency,
                f"{plan.spec.type_name}.observe urgency",
                batch_size,
            )
            observation_positions.append(plan.control_positions)
            typed_observations.append(jnp.stack([resource, urgency], axis=1))
        resource_and_urgency = jnp.zeros(
            (self.num_controllable_devices, 2), dtype=jnp.float32
        ).at[jnp.concatenate(observation_positions)].set(
            jnp.concatenate(typed_observations, axis=0)
        )

        agent_net_demand = self._agent_net_demand(state)
        agent_net_demand_norm = (
            agent_net_demand - self.net_demand_min
        ) / self.net_demand_normalisation
        agent_schema = self.agent_spec.profile_schema
        import_price = self.profile_signal_values(
            state, agent_schema, "import_price"
        )
        export_price = self.profile_signal_values(
            state, agent_schema, "export_price"
        )
        agent_import_norm = (
            import_price - self.import_price_min
        ) / self.import_price_normalisation
        agent_export_norm = (
            export_price - self.export_price_min
        ) / self.export_price_normalisation
        control_indices = self.controllable_indices
        control_owners = self.mapping.controllable_to_agent
        outdoor_temp_norm = jnp.zeros(
            (self.num_controllable_devices,), dtype=jnp.float32
        )
        for plan in self.device_plans_by_type.get("heat_pump", ()):
            outdoor_temp = self._batch_profile_values(
                state, plan
            )["outdoor_temp"]
            target_rows = plan.profile_target_rows
            normalised = (
                outdoor_temp - self.outdoor_temp_min[target_rows]
            ) / self.outdoor_temp_normalisation[target_rows]
            outdoor_temp_norm = outdoor_temp_norm.at[
                plan.control_positions
            ].set(normalised)
        t_norm = jnp.full(
            (self.num_controllable_devices,),
            jnp.asarray(t_safe, dtype=jnp.float32)
            * self.inverse_episode_length,
            dtype=jnp.float32,
        )
        voltage_half_band = jnp.maximum(
            jnp.asarray(
                (self.env_params.v_max - self.env_params.v_min) / 2.0,
                dtype=jnp.float32,
            ),
            jnp.asarray(1e-6, dtype=jnp.float32),
        )
        voltage_norm = (
            jnp.asarray(voltage_observation, dtype=jnp.float32)[control_indices]
            - 1.0
        ) / voltage_half_band

        observations = jnp.stack(
            [
                t_norm,
                resource_and_urgency[:, 0],
                agent_net_demand_norm[control_owners],
                agent_import_norm[control_owners],
                agent_export_norm[control_owners],
                outdoor_temp_norm,
                resource_and_urgency[:, 1],
                voltage_norm,
            ],
            axis=1,
        ).astype(jnp.float32)
        grouped = self._build_agent_obs(observations)
        return {agent: grouped[index] for index, agent in enumerate(self.agents)}

    def _agent_net_demand(self, state: EnvState) -> jnp.ndarray:
        """Aggregate passive demand/generation profiles by owning agent."""
        agent_net_demand = jnp.zeros((self.num_agents,), dtype=jnp.float32)
        for spec in self.device_specs:
            telemetry = spec.profile_telemetry
            if telemetry is None or telemetry.net_demand_sign == 0.0:
                continue
            device_type = spec.type_name
            if self.device_type_counts.get(device_type, 0) == 0:
                continue
            schema = spec.profile_schema
            if schema is None:
                raise ValueError(
                    f"Built-in device {device_type!r} has no profile schema."
                )
            values = self.profile_signal_values(
                state,
                schema,
                telemetry.signal,
            )
            owners = jnp.asarray(
                self.episode_provider.profile_plan.group(
                    schema.group
                ).owner_indices,
                dtype=jnp.int32,
            )
            agent_net_demand = agent_net_demand.at[owners].add(
                telemetry.net_demand_sign * values
            )
        return agent_net_demand.astype(jnp.float32)

    # 4. Network physics -----------------------------------------------------
    def build_network(
        self,
        *,
        network_name: str,
        network_seed: int,
        hours: int,
        dt: float,
        env_params: Any,
        network_backend: NetworkBackend | None,
    ) -> None:
        """Build and install the physical network selected by a subclass."""
        raise NotImplementedError(
            "A GridEnv subclass must implement build_network()."
        )

    def interpret_network_step(
        self,
        backend_step: NetworkStep,
    ) -> NetworkOutput:
        """Turn solved physics into state, observations, and constraints."""
        raise NotImplementedError(
            "A GridEnv subclass must implement interpret_network_step()."
        )

    def _meter_bus_assignments(self) -> list[int | None]:
        """Resolve one requested network bus for each logical agent meter."""
        assignments: list[int | None] = []
        for agent, device_indices in zip(
            self.agents,
            self.agent_device_indices,
            strict=True,
        ):
            requested = {
                self.requested_device_net_indices[device_index]
                for device_index in device_indices
                if self.requested_device_net_indices[device_index] is not None
            }
            if len(requested) > 1:
                raise ValueError(
                    f"Agent {agent!r} requests several network locations "
                    f"{tuple(sorted(requested))}; one logical meter must map "
                    "to exactly one network bus."
                )
            assignments.append(next(iter(requested), None))
        return assignments

    # 5. Costs, constraints, and rewards ------------------------------------
    @staticmethod
    def _solver_failure_constraint(
        converged: chex.Array,
    ) -> tuple[chex.Array, chex.Array]:
        """Return violation and signed margin for solver convergence."""
        violation = jnp.logical_not(converged).astype(jnp.float32)
        margin = jnp.where(converged, -1.0, 1.0).astype(jnp.float32)
        return violation, margin

    @staticmethod
    def _two_sided_constraint(
        lower_margin: chex.Array,
        upper_margin: chex.Array,
    ) -> tuple[chex.Array, chex.Array]:
        """Return violation and worst signed margin for a bounded quantity."""
        violation = (
            jax.nn.relu(lower_margin) + jax.nn.relu(upper_margin)
        ).astype(jnp.float32)
        margin = jnp.where(
            jnp.logical_or(lower_margin > 0.0, upper_margin > 0.0),
            violation,
            jnp.maximum(lower_margin, upper_margin),
        ).astype(jnp.float32)
        return violation, margin

    def _aggregate_agent_metrics(
        self,
        state: EnvState,
        buffers: StepBuffers,
    ) -> AgentStepMetrics:
        """Aggregate device outputs and apply the import/export tariff."""
        device_metrics = jnp.concatenate(
            [
                buffers.net_load_contribs[:, None],
                buffers.local_raw_cost[:, None],
                buffers.raw_constraints,
                buffers.normalised_constraints,
            ],
            axis=1,
        )
        agent_metrics = self.mapping.sum_device_values_to_agents(device_metrics)
        constraint_start = 2
        normalised_start = constraint_start + self.num_agent_constraints
        agent_net_load = agent_metrics[:, 0]
        agent_schema = self.agent_spec.profile_schema
        import_price = self.profile_signal_values(
            state, agent_schema, "import_price"
        )
        export_price = self.profile_signal_values(
            state, agent_schema, "export_price"
        )
        energy_cost = (
            jax.nn.relu(agent_net_load) * import_price
            - jax.nn.relu(-agent_net_load) * export_price
        ) * self.dt

        # A constraint owned by several devices uses the worst signed margin.
        # Inapplicable pairs stay -inf internally and become masked zeros here.
        margin_shape = (self.num_agents, self.num_agent_constraints)
        missing_margins = jnp.full(
            margin_shape,
            -jnp.inf,
            dtype=jnp.float32,
        )
        raw_margins = missing_margins.at[self.device_to_agent].max(
            buffers.raw_constraint_margins
        )
        normalised_margins = missing_margins.at[self.device_to_agent].max(
            buffers.normalised_constraint_margins
        )
        applicability = self.agent_constraint_applicability
        return AgentStepMetrics(
            net_load=agent_net_load.astype(jnp.float32),
            raw_cost=(agent_metrics[:, 1] + energy_cost).astype(jnp.float32),
            raw_constraints=agent_metrics[
                :, constraint_start:normalised_start
            ].astype(jnp.float32),
            normalised_constraints=agent_metrics[:, normalised_start:].astype(
                jnp.float32
            ),
            raw_constraint_margins=jnp.where(
                applicability, raw_margins, 0.0
            ).astype(jnp.float32),
            normalised_constraint_margins=jnp.where(
                applicability, normalised_margins, 0.0
            ).astype(jnp.float32),
            constraint_applicability=applicability,
        )

    def costs(
        self,
        previous_state: EnvState,
        actions: dict[str, chex.Array],
        device_step: DeviceStep,
        agent_metrics: AgentStepMetrics,
        network_step: NetworkOutput,
        next_state: EnvState,
    ) -> StepCosts:
        """Return normalized and physical operating costs for this step."""
        del previous_state, actions, device_step, next_state
        normalised_agent = (
            agent_metrics.raw_cost / self.mean_power_scale * 200
        ).astype(jnp.float32)
        network_failure = jnp.logical_not(
            network_step.backend_step.status.converged
        ).astype(jnp.float32)
        failure_penalty = (
            network_failure * self.env_params.solver_failure_penalty
        ).astype(jnp.float32)
        return StepCosts(
            normalised_agent=normalised_agent,
            original_agent=agent_metrics.raw_cost.astype(jnp.float32),
            normalised_global_extra=failure_penalty,
            original_global_extra=failure_penalty,
        )

    def constraints(
        self,
        previous_state: EnvState,
        actions: dict[str, chex.Array],
        device_step: DeviceStep,
        agent_metrics: AgentStepMetrics,
        network_step: NetworkOutput,
        next_state: EnvState,
    ) -> ConstraintValues:
        """Return named device and network violations, margins, and masks."""
        del previous_state, actions, device_step, next_state
        normalised_violations, raw_violations = self._agent_constraint_infos(
            agent_metrics
        )
        normalised_margins, raw_margins, applicability = (
            self._agent_margin_infos(agent_metrics)
        )
        return ConstraintValues(
            normalised_agent_violations=normalised_violations,
            raw_agent_violations=raw_violations,
            normalised_global_violations=network_step.normalised_constraints,
            raw_global_violations=network_step.raw_constraints,
            normalised_agent_margins=normalised_margins,
            raw_agent_margins=raw_margins,
            normalised_global_margins=(
                network_step.normalised_constraint_margins
            ),
            raw_global_margins=network_step.raw_constraint_margins,
            agent_applicability=applicability,
            global_applicability=network_step.constraint_applicability,
        )

    def rewards(
        self,
        previous_state: EnvState,
        actions: dict[str, chex.Array],
        device_step: DeviceStep,
        agent_metrics: AgentStepMetrics,
        network_step: NetworkOutput,
        next_state: EnvState,
        costs: StepCosts,
        constraints: ConstraintValues,
    ) -> dict[str, chex.Array]:
        """Reward low operating cost and penalize failed network solves.

        Constraint signals remain separate for soft- or hard-constrained
        learners; the built-in reward is ``-cost / 1000 - failure_penalty``.
        """
        del (
            previous_state,
            actions,
            device_step,
            agent_metrics,
            network_step,
            next_state,
            constraints,
        )
        values = (
            -costs.normalised_agent / 1000.0
            - costs.normalised_global_extra
        ).astype(jnp.float32)
        return {
            agent: values[index]
            for index, agent in enumerate(self.agents)
        }

    # 6. Transition ----------------------------------------------------------
    def termination(
        self,
        previous_state: EnvState,
        next_state: EnvState,
        accounting: AccountingOutput,
    ) -> chex.Array:
        """Default grid episodes stop after a failed network solve."""
        del previous_state, next_state
        return jnp.logical_not(accounting.network_converged)

    def transition(
        self,
        key: chex.PRNGKey,
        state: EnvState,
        actions: dict[str, chex.Array],
        next_episode_step: EpisodeStep,
    ) -> CoreTransition:
        """Run action → devices → network → state → signals → observation."""
        device_step = self._step_devices(state, actions)
        agent_metrics = self._aggregate_agent_metrics(
            state, device_step.buffers
        )
        network_step = self._step_network(state, device_step, agent_metrics)
        self._validate_network_step(network_step)
        next_profiles = gather_profile_values(
            next_episode_step,
            self.episode_provider.profile_plan,
        )
        provisional_state = self._build_next_state(
            state,
            device_step,
            network_step,
            next_profiles,
        )
        if (
            self.env_logic.update_user_state
            is DEFAULT_ENV_LOGIC.update_user_state
        ):
            user_state = self.update_user_state(
                key,
                state,
                actions,
                provisional_state,
            )
        else:
            user_state = self.env_logic.update_user_state(
                self,
                key,
                state,
                actions,
                provisional_state,
            )
        self._validate_user_state_update(state.user_state, user_state)
        next_state = provisional_state.replace(user_state=user_state)

        if self.env_logic.accounting is DEFAULT_ENV_LOGIC.accounting:
            costs = self.costs(
                state,
                actions,
                device_step,
                agent_metrics,
                network_step,
                next_state,
            )
            constraints = self.constraints(
                state,
                actions,
                device_step,
                agent_metrics,
                network_step,
                next_state,
            )
            rewards = self.rewards(
                state,
                actions,
                device_step,
                agent_metrics,
                network_step,
                next_state,
                costs,
                constraints,
            )
            accounting = self._accounting_from_signals(
                rewards,
                costs,
                constraints,
                network_step,
            )
        else:
            accounting = self.env_logic.accounting(
                self,
                state,
                actions,
                device_step,
                agent_metrics,
                network_step,
                next_state,
            )
            costs = StepCosts(
                normalised_agent=accounting.normalised_agent_costs,
                original_agent=accounting.raw_agent_costs,
                normalised_global_extra=(
                    accounting.normalised_global_cost_extra
                ),
                original_global_extra=accounting.raw_global_cost_extra,
            )
            constraints = self._build_constraint_values(
                accounting,
                agent_metrics,
                network_step,
            )
            rewards = {
                agent: accounting.rewards[index]
                for index, agent in enumerate(self.agents)
            }
        self._validate_accounting(accounting)
        if self.env_logic.termination is DEFAULT_ENV_LOGIC.termination:
            terminated = self.termination(state, next_state, accounting)
        else:
            terminated = self.env_logic.termination(
                self,
                state,
                next_state,
                accounting,
            )
        self._require_bool_shape(terminated, "termination() result", ())
        observations = self._validated_observations(
            next_state,
            network_step.voltage_observation,
        )
        return CoreTransition(
            next_state=next_state,
            observations=observations,
            rewards=rewards,
            costs=costs,
            constraints=constraints,
            terminated=terminated,
            telemetry_context=TransitionContext(
                key=key,
                previous_state=state,
                actions=actions,
                device_step=device_step,
                agent_metrics=agent_metrics,
                network_step=network_step,
                next_profile_values=next_profiles,
            ),
        )

    # 7. Evaluation telemetry -----------------------------------------------
    def telemetry_schema(self) -> tuple[TelemetryField, ...]:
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
                for spec in self.device_specs
                if spec.state_telemetry is not None
            ),
            *(
                TelemetryField(
                    spec.profile_telemetry.name,
                    (self.device_type_counts.get(spec.type_name, 0),),
                    spec.profile_telemetry.unit,
                )
                for spec in self.device_specs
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
        return fields + self._network_telemetry_schema()

    def _network_telemetry_schema(self) -> tuple[TelemetryField, ...]:
        """Return network-specific diagnostics beyond the shared grid state."""
        return ()

    def telemetry(
        self,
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
        agent_schema = self.agent_spec.profile_schema
        telemetry = {
            "device_action_power_kW": buffers.actual_power,
            "agent_action_power_kW": self.mapping.sum_device_values_to_agents(
                buffers.actual_power
            ),
            "device_net_load_kW": buffers.net_load_contribs,
            "agent_net_load_kW": context.agent_metrics.net_load,
            **{
                spec.state_telemetry.name: getattr(next_state, spec.state_field)
                for spec in self.device_specs
                if spec.state_telemetry is not None
            },
            **{
                spec.profile_telemetry.name: self._device_profile_values(
                    context.previous_state,
                    spec.type_name,
                    spec.profile_telemetry.signal,
                )
                for spec in self.device_specs
                if spec.profile_telemetry is not None
            },
            "import_price_GBP_per_kWh": self.profile_signal_values(
                context.previous_state, agent_schema, "import_price"
            ),
            "export_price_GBP_per_kWh": self.profile_signal_values(
                context.previous_state, agent_schema, "export_price"
            ),
            "reward": jnp.stack(
                [transition.rewards[agent] for agent in self.agents]
            ),
            "agent_cost_GBP": transition.costs.original_agent,
            "substation_power_kW": next_state.substation_power,
            "substation_reactive_power_kVAr": (
                context.network_step.backend_step.substation_q_kVAr
            ),
            "network_solver_converged": (
                context.network_step.backend_step.status.converged
            ),
            "network_solver_residual": (
                context.network_step.backend_step.status.residual
            ),
            "network_solver_iterations": (
                context.network_step.backend_step.status.iterations
            ),
            "v_min_A_pu": next_state.v_min_A,
            "v_max_A_pu": next_state.v_max_A,
            "v_min_B_pu": next_state.v_min_B,
            "v_max_B_pu": next_state.v_max_B,
            "v_min_C_pu": next_state.v_min_C,
            "v_max_C_pu": next_state.v_max_C,
        }
        return {**telemetry, **context.network_step.telemetry}

    def _device_profile_values(
        self,
        state: EnvState,
        device_type: str,
        signal_name: str,
    ) -> jnp.ndarray:
        """Read a configured device profile using its exact-size axis."""
        if self.device_type_counts.get(device_type, 0) == 0:
            return jnp.empty((0,), dtype=jnp.float32)
        schema = self.device_specs_by_type[device_type].profile_schema
        if schema is None:
            raise ValueError(
                f"Built-in device {device_type!r} has no profile schema."
            )
        return self.profile_signal_values(state, schema, signal_name)

    # Legacy EnvLogic callbacks use these names to compose with the unchanged
    # GridEnv formulation. New subclasses override the direct methods above.
    standard_action_spaces = define_action_spaces
    standard_map_actions = apply_actions
    standard_observation = observe

    def standard_network_output(
        self,
        backend_step: NetworkStep,
    ) -> NetworkOutput:
        """Run the concrete network interpreter for a legacy callback."""
        return self.interpret_network_step(backend_step)

    standard_termination = termination
    standard_transition = transition
    standard_telemetry_schema = telemetry_schema
    standard_telemetry = telemetry


__all__ = ("GridEnv", "State")
