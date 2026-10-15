"""Research-facing template for device-based grid-control environments."""

from __future__ import annotations

from functools import partial
from typing import Any

import chex
from flax import struct
import jax
import jax.numpy as jnp

from ..jaxmarl_util.spaces import Space
from .device_catalog import AGENT_SPEC, DEVICE_SPECS
from .tools.env_base import SAGEflexBase, gather_profile_values
from .tools.grid_runtime import (
    aggregate_agent_metrics,
    aggregate_agent_net_demand,
    broadcast_agent_commands as broadcast_grid_agent_commands,
    define_grid_action_spaces,
    device_observation_features,
    grid_telemetry,
    grid_telemetry_schema,
)
from .tools.grid_validation import meter_bus_assignments, validate_grid_parameters
from .tools.transition import (
    CoreTransition,
    NetworkOutput,
    TelemetryField,
    TransitionContext,
)
from .networks.api import (
    NetworkBlock,
    NetworkStep,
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
    TimeStep,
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
    max_line_loading: chex.Array  # float32 scalar, network-defined loading unit
    network_state: Any  # network-specific fixed-shape PyTree


class GridEnv(SAGEflexBase):
    """Readable RL formulation shared by the built-in grid environments.

    A new grid experiment normally overrides one of the methods in this class.
    Construction, batching, JIT boundaries, horizon handling, validation, and
    public ``TimeStep`` construction remain in ``SAGEflexBase``.
    """

    State = State
    agent_spec = AGENT_SPEC
    device_specs = DEVICE_SPECS

    @staticmethod
    def _validate_grid_parameters(environment_parameters: Any) -> Any:
        """Validate parameters shared by the built-in grid problems."""
        return validate_grid_parameters(environment_parameters)

    # 1. State ---------------------------------------------------------------
    def build_state(
        self,
        t: chex.Array,
        soc: chex.Array,
        indoor_temp: chex.Array,
        previous_generator_power: chex.Array,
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
            previous_generator_power=jnp.asarray(previous_generator_power, dtype=dtype),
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
        """Define one flat action vector for each agent's controllable devices."""
        return define_grid_action_spaces(self)

    def apply_actions(
        self,
        actions: dict[str, chex.Array],
    ) -> jnp.ndarray:
        """Arrange agent actions in the configured controllable-device order."""
        return jnp.concatenate(
            [actions[agent].astype(jnp.float32) for agent in self.agents],
            axis=0,
        )

    def broadcast_agent_commands(
        self,
        actions: dict[str, chex.Array],
    ) -> jnp.ndarray:
        """Repeat one scalar command per agent across all owned components."""
        return broadcast_grid_agent_commands(self, actions)

    # 3. Observation ---------------------------------------------------------
    def observe(
        self,
        state: EnvState,
        voltage_observation: chex.Array,
    ) -> dict[str, chex.Array]:
        """Return one flat float32 observation vector per agent.

        Each controllable device contributes eight columns in the stack below.
        Device rows follow controllable-device order; agent-owned devices are
        flattened together at the end. Demand, tariff and weather scales use
        training profiles; time, resource and voltage scales use model limits.
        """
        observation_time = jnp.minimum(state.t, self.episode_length - 1)
        remaining_episode_fraction = (
            jnp.maximum(
                jnp.asarray(1.0, dtype=jnp.float32),
                jnp.asarray(self.episode_length - observation_time, dtype=jnp.float32),
            )
            * self.inverse_episode_length
        )

        resource, urgency, outdoor_temperature = device_observation_features(
            self,
            state,
            remaining_episode_fraction,
        )

        net_demand = aggregate_agent_net_demand(self, state)
        net_demand_normalised = (
            net_demand - self.net_demand_min
        ) / self.net_demand_normalisation
        agent_schema = self.agent_spec.profile_schema
        import_price = self.profile_signal_values(
            state, agent_schema, "import_price"
        )
        export_price = self.profile_signal_values(
            state, agent_schema, "export_price"
        )
        normalised_import_price = (
            import_price - self.import_price_min
        ) / self.import_price_normalisation
        normalised_export_price = (
            export_price - self.export_price_min
        ) / self.export_price_normalisation
        controlled_device_indices = self.controllable_indices
        controlling_agents = self.mapping.controllable_to_agent
        elapsed_episode_fraction = jnp.full(
            (self.num_controllable_devices,),
            jnp.asarray(observation_time, dtype=jnp.float32)
            * self.inverse_episode_length,
            dtype=jnp.float32,
        )
        voltage_half_band = jnp.maximum(
            jnp.asarray(
                (self.environment_parameters.v_max - self.environment_parameters.v_min) / 2.0,
                dtype=jnp.float32,
            ),
            jnp.asarray(1e-6, dtype=jnp.float32),
        )
        normalised_voltage = (
            jnp.asarray(voltage_observation, dtype=jnp.float32)[controlled_device_indices]
            - 1.0
        ) / voltage_half_band

        # (controllable device, feature); shared meter features repeat by owner.
        observations = jnp.stack(
            [
                elapsed_episode_fraction,
                resource,
                net_demand_normalised[controlling_agents],
                normalised_import_price[controlling_agents],
                normalised_export_price[controlling_agents],
                outdoor_temperature,
                urgency,
                normalised_voltage,
            ],
            axis=1,
        ).astype(jnp.float32)
        grouped = self._build_agent_obs(observations)
        return {agent: grouped[index] for index, agent in enumerate(self.agents)}

    def observe_global(
        self,
        state: EnvState,
        observations: dict[str, chex.Array],
    ) -> chex.Array:
        """Return the global observation as a float32 array of shape ``(S,)``.

        The default concatenates local observations in agent order. Override
        this method to expose critic-only state without changing actor inputs.
        ``S`` must remain fixed across reset and every transition.
        """
        del state
        return jnp.concatenate(tuple(observations[agent] for agent in self.agents))

    # 4. Network physics -----------------------------------------------------
    def build_network(
        self,
        *,
        network_name: str,
        network_seed: int,
        hours: int,
        dt: float,
        environment_parameters: Any,
        network: NetworkBlock | None,
    ) -> None:
        """Build and install the physical network selected by a subclass."""
        raise NotImplementedError(
            "A GridEnv subclass must implement build_network()."
        )

    def interpret_network_step(
        self,
        network_step: NetworkStep,
    ) -> NetworkOutput:
        """Turn solved physics into state, observations, and constraints."""
        raise NotImplementedError(
            "A GridEnv subclass must implement interpret_network_step()."
        )

    def _meter_bus_assignments(self) -> list[int | None]:
        """Resolve one requested network bus for each logical agent meter."""
        return meter_bus_assignments(self)

    # 5. Costs, constraints, and rewards ------------------------------------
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
        return aggregate_agent_metrics(self, state, buffers)

    def costs(
        self,
        previous_state: EnvState,
        actions: dict[str, chex.Array],
        device_step: DeviceStep,
        agent_metrics: AgentStepMetrics,
        network_output: NetworkOutput,
        next_state: EnvState,
    ) -> StepCosts:
        """Return normalized and physical operating costs for this step.

        The learner scale is raw cost / mean controllable-device power * 200.
        It is a fixed objective scale, not a currency conversion or a statistic
        fitted to costs. rewards() applies the separate divisor of 1000.
        """
        del previous_state, actions, device_step, next_state
        normalised_agent = (
            agent_metrics.raw_cost / self.mean_power_scale * 200
        ).astype(jnp.float32)
        has_solver_failure = jnp.logical_not(
            network_output.network_step.status.converged
        ).astype(jnp.float32)
        failure_penalty = (
            has_solver_failure
            * self.environment_parameters.solver_failure_penalty
        ).astype(jnp.float32)
        return StepCosts(
            normalised_agent=normalised_agent,
            raw_agent=agent_metrics.raw_cost.astype(jnp.float32),
            normalised_global_extra=failure_penalty,
            # The optional failure penalty is dimensionless. It affects reward
            # but must not be reported as physical/economic cost.
            raw_global_extra=jnp.asarray(0.0, dtype=jnp.float32),
        )

    def constraints(
        self,
        previous_state: EnvState,
        actions: dict[str, chex.Array],
        device_step: DeviceStep,
        agent_metrics: AgentStepMetrics,
        network_output: NetworkOutput,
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
            normalised_global_violations=network_output.normalised_constraints,
            raw_global_violations=network_output.raw_constraints,
            normalised_agent_margins=normalised_margins,
            raw_agent_margins=raw_margins,
            normalised_global_margins=(
                network_output.normalised_constraint_margins
            ),
            raw_global_margins=network_output.raw_constraint_margins,
            agent_applicability=applicability,
            global_applicability=network_output.constraint_applicability,
        )

    def rewards(
        self,
        previous_state: EnvState,
        actions: dict[str, chex.Array],
        device_step: DeviceStep,
        agent_metrics: AgentStepMetrics,
        network_output: NetworkOutput,
        next_state: EnvState,
        costs: StepCosts,
        constraints: ConstraintValues,
    ) -> dict[str, chex.Array]:
        """Reward low operating cost and optionally penalize failed solves.

        Constraint signals remain separate for soft- or hard-constrained
        learners. The reward is ``-cost / 1000 - failure_penalty``.
        The built-in failure penalty defaults to zero. Set a nonzero penalty
        explicitly in the experiment configuration.
        """
        del (
            previous_state,
            actions,
            device_step,
            agent_metrics,
            network_output,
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
        rewards: dict[str, chex.Array],
        costs: StepCosts,
        constraints: ConstraintValues,
        network_output: NetworkOutput,
    ) -> chex.Array:
        """Default grid episodes stop after a failed network solve."""
        del previous_state, next_state, rewards, costs, constraints
        return jnp.logical_not(network_output.network_step.status.converged)

    def transition(
        self,
        key: chex.PRNGKey,
        state: EnvState,
        actions: dict[str, chex.Array],
        next_episode_step: EpisodeStep,
        *,
        requested_power_kW: chex.Array | None = None,
    ) -> CoreTransition:
        """Run action → devices → network → state → signals → observation."""
        if requested_power_kW is None:
            device_step = self._step_devices(state, actions)
        else:
            device_step = self._step_devices_from_requested_power(
                state,
                requested_power_kW,
            )
        agent_metrics = self._aggregate_agent_metrics(
            state, device_step.buffers
        )
        network_output = self._step_network(state, device_step, agent_metrics)
        self._validate_network_output(network_output)

        next_profiles = gather_profile_values(
            next_episode_step,
            self.episode_provider.profile_plan,
        )
        provisional_state = self._build_next_state(
            state,
            device_step,
            network_output,
            next_profiles,
        )
        user_state = self.update_user_state(
            key,
            state,
            actions,
            provisional_state,
        )
        self._validate_user_state_update(state.user_state, user_state)
        next_state = provisional_state.replace(user_state=user_state)

        costs = self.costs(
            state,
            actions,
            device_step,
            agent_metrics,
            network_output,
            next_state,
        )
        constraints = self.constraints(
            state,
            actions,
            device_step,
            agent_metrics,
            network_output,
            next_state,
        )
        rewards = self.rewards(
            state,
            actions,
            device_step,
            agent_metrics,
            network_output,
            next_state,
            costs,
            constraints,
        )
        terminated = self.termination(
            state,
            next_state,
            rewards,
            costs,
            constraints,
            network_output,
        )
        self._require_bool_shape(terminated, "termination() result", ())
        observations = self._validated_observations(
            next_state,
            network_output.voltage_observation,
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
                network_output=network_output,
                next_profile_values=next_profiles,
            ),
        )

    def _transition_from_requested_power(
        self,
        key: chex.PRNGKey,
        state: EnvState,
        requested_power_kW: chex.Array,
        next_episode_step: EpisodeStep,
        policy_actions: dict[str, chex.Array] | None,
    ) -> CoreTransition:
        """Build one finalized transition from decoded device power in kW."""
        requested_power_kW = self._require_requested_power(requested_power_kW)
        transition = self.transition(
            key,
            state,
            {} if policy_actions is None else policy_actions,
            next_episode_step,
            requested_power_kW=requested_power_kW,
        )
        return self._finalize_transition(state, transition)

    @partial(jax.jit, static_argnums=(0,))
    def step_from_requested_power(
        self,
        key: chex.PRNGKey,
        state: EnvState,
        requested_power_kW: chex.Array,
        next_episode_step: EpisodeStep,
        *,
        policy_actions: dict[str, chex.Array] | None = None,
    ) -> tuple[EnvState, TimeStep]:
        """Execute one built-in transition from decoded device power in kW.

        Hooks receive ``policy_actions`` unchanged. If these actions are omitted,
        hooks receive an empty mapping for the built-in action-independent
        signals. Power in kW does not replace policy commands.
        A custom hook that depends on actions requires the policy commands:
        clipping prevents reconstruction of the original commands.
        """
        transition = self._transition_from_requested_power(
            key,
            state,
            requested_power_kW,
            next_episode_step,
            policy_actions,
        )
        return transition.next_state, self._time_step_from_transition(
            state,
            transition,
        )

    @partial(jax.jit, static_argnums=(0,))
    def step_from_requested_power_with_solver_status(
        self,
        key: chex.PRNGKey,
        state: EnvState,
        requested_power_kW: chex.Array,
        next_episode_step: EpisodeStep,
        *,
        policy_actions: dict[str, chex.Array] | None = None,
    ) -> tuple[EnvState, TimeStep, chex.Array]:
        """Execute a physical step and also return network convergence."""
        transition = self._transition_from_requested_power(
            key,
            state,
            requested_power_kW,
            next_episode_step,
            policy_actions,
        )
        network_solver_converged = (
            transition.telemetry_context.network_output.network_step.status.converged
        )
        return (
            transition.next_state,
            self._time_step_from_transition(state, transition),
            network_solver_converged,
        )

    @partial(jax.jit, static_argnums=(0,))
    def step_with_solver_status(
        self,
        key: chex.PRNGKey,
        state: EnvState,
        actions: dict[str, chex.Array],
        next_episode_step: EpisodeStep,
    ) -> tuple[EnvState, TimeStep, chex.Array]:
        """Run the ordinary policy-action transition and expose convergence.

        Gradient learners differentiate this complete composition, including
        action decoding and any custom action-dependent scientific hooks.
        """
        transition = self.transition(key, state, actions, next_episode_step)
        transition = self._finalize_transition(state, transition)
        return (
            transition.next_state,
            self._time_step_from_transition(state, transition),
            transition.telemetry_context.network_output.network_step.status.converged,
        )

    # 7. Evaluation telemetry -----------------------------------------------
    def telemetry_schema(self) -> tuple[TelemetryField, ...]:
        """Describe physical and learning signals for grid diagnostics."""
        return grid_telemetry_schema(self)

    def _network_telemetry_schema(self) -> tuple[TelemetryField, ...]:
        """Return network-specific diagnostics beyond the shared grid state."""
        return ()

    def telemetry(
        self,
        transition: CoreTransition,
    ) -> dict[str, chex.Array]:
        """Build telemetry from the already-computed grid transition."""
        return grid_telemetry(self, transition)

__all__ = ("GridEnv", "State")
