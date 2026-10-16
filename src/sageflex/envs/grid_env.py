"""Research-facing template for device-based grid-control environments."""

from __future__ import annotations

from functools import partial
from typing import Any

from ..data.providers import BaseEpisodeProvider
from ..data.profile_schema import ProfileRequirement, ProfileSchema
from .types import ArraySpec

import chex
from flax import struct
import jax
import jax.numpy as jnp

from ..jaxmarl_util.spaces import Space
from .device_catalog import AGENT_SPEC, DEVICE_SPECS
from .tools.env_runtime import gather_profile_values
from .tools.numeric_bounds import validate_network_numeric_bounds
from .tools import builder, device_execution, env_runtime, env_validation
from .tools.grid_runtime import (
    aggregate_agent_metrics,
    aggregate_agent_net_demand,
    broadcast_agent_commands as broadcast_grid_agent_commands,
    define_grid_action_spaces,
    device_observation_features,
    grid_telemetry,
    grid_telemetry_schema,
)
from .tools.transition import (
    CoreTransition,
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


class GridEnv:
    """Readable RL formulation shared by the built-in grid environments.

    A new grid experiment normally overrides one of the methods in this class.
    Construction, batching, JIT boundaries, horizon handling, validation, and
    public ``TimeStep`` construction remain in ``GridEnv``.
    """

    State = State
    agent_spec = AGENT_SPEC
    device_specs = DEVICE_SPECS
    episode_length: int

    # Construction
    def __init__(
        self,
        agent_configs: list[dict[str, Any]] | None = None,
        hours: int = 24,
        dt: float = 0.25,
        data_split: str = "train",
        network_seed: int = 42,
        network_name: str = "ieee13",
        environment_parameters: Any = None,
        action_type: str = "continuous",
        discrete_action_bins: int = 5,
        episode_provider: BaseEpisodeProvider | None = None,
        network: NetworkBlock | None = None,
    ):
        """Resolve configuration once before reset or JAX tracing."""
        builder.initialize_environment(
            self,
            agent_configs=agent_configs,
            hours=hours,
            dt=dt,
            data_split=data_split,
            network_seed=network_seed,
            network_name=network_name,
            environment_parameters=environment_parameters,
            action_type=action_type,
            discrete_action_bins=discrete_action_bins,
            episode_provider=episode_provider,
            network=network,
        )

    @classmethod
    def network_profile_requirements(
        cls,
        config: Any,
    ) -> tuple[ProfileRequirement, ...]:
        """Declare network-owned data needed before environment construction."""
        del config
        raise NotImplementedError(
            f"Environment class {cls.__module__}:{cls.__qualname__} must "
            "implement network_profile_requirements(config), or inherit it "
            "from HEMS, DistNetEnv, or TransDistNetEnv."
        )

    def _resolve_environment_parameters(
        self, environment_parameters: Any, network_name: str
    ) -> Any:
        """Resolve construction parameters needed before device batching."""
        del network_name
        return environment_parameters

    # State and reset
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

    def reset_env(
        self,
        key: chex.PRNGKey,
        episode_step: EpisodeStep,
        init_state_arrays: tuple[chex.Array, ...] | None = None,
    ) -> tuple[EnvState, TimeStep]:
        """Implement reset once for both compiled execution and static specs."""
        user_state_key, init_state_key = jax.random.split(key)
        if init_state_arrays is None:
            init_state_arrays = env_runtime.default_init_state_arrays(
                self, key=init_state_key
            )
        if len(init_state_arrays) != len(self.physical_state_fields):
            raise ValueError(
                f"init_state_arrays must contain {len(self.physical_state_fields)} "
                f"arrays in field order {self.physical_state_fields}."
            )
        physical_state = {
            field: env_validation.require_float32_batch(
                values,
                f"init_state_arrays[{field!r}]",
                self.num_devices,
            )
            for field, values in zip(
                self.physical_state_fields,
                init_state_arrays,
            )
        }
        profile_values = gather_profile_values(
            episode_step,
            self.episode_provider.profile_plan,
        )
        state = self.build_state(
            t=0,
            soc=physical_state["soc"],
            indoor_temp=physical_state["indoor_temp"],
            previous_generator_power=physical_state["previous_generator_power"],
            profile_values=profile_values,
            substation_power=0.0,
            v_min_A=1.0,
            v_max_A=1.0,
            v_min_B=1.0,
            v_max_B=1.0,
            v_min_C=1.0,
            v_max_C=1.0,
            max_line_loading=0.0,
            user_state=(),
            network_state=self.network.initial_state(),
        )
        user_state = self.initial_user_state(user_state_key, state)
        env_validation.tree_signature(user_state, "initial user_state")
        state = state.replace(user_state=user_state)
        voltage = jnp.ones((self.num_devices,), dtype=jnp.float32)
        observations = env_validation.validated_observations(self, state, voltage)
        agent_zeros = jnp.zeros((self.num_agents,), dtype=jnp.float32)
        time_step = TimeStep(
            observations=observations,
            global_observation=env_validation.validated_global_observation(
                self, state, observations
            ),
            rewards={
                agent: agent_zeros[agent_index]
                for agent_index, agent in enumerate(self.agents)
            },
            first=jnp.asarray(True, dtype=jnp.bool_),
            terminated=jnp.asarray(False, dtype=jnp.bool_),
            truncated=jnp.asarray(False, dtype=jnp.bool_),
            discount=jnp.asarray(1.0, dtype=jnp.float32),
            costs=StepCosts(
                normalised_agent=agent_zeros,
                raw_agent=agent_zeros,
                normalised_global_extra=jnp.asarray(0.0, dtype=jnp.float32),
                raw_global_extra=jnp.asarray(0.0, dtype=jnp.float32),
            ),
            constraints=env_runtime.zero_constraint_values(self),
        )
        return state, time_step

    @partial(jax.jit, static_argnums=(0,))
    def reset(
        self,
        key: chex.PRNGKey,
        episode_step: EpisodeStep,
    ) -> tuple[EnvState, TimeStep]:
        """Build a JIT-compatible sampled ``x_0`` and zero-valued first step."""
        return self.reset_env(key, episode_step)

    def reset_from_state(
        self,
        key: chex.PRNGKey,
        episode_step: EpisodeStep,
        init_state_arrays: tuple[chex.Array, ...],
    ) -> tuple[EnvState, TimeStep]:
        """Validate an explicit host ``x_0`` before environment arithmetic."""
        validated = env_validation.validate_initial_state_arrays(
            self, init_state_arrays
        )
        return self.reset_env(key, episode_step, validated)

    # Actions and device physics
    def define_action_spaces(self) -> dict[str, Space]:
        """Define one flat action vector for each agent's controllable devices."""
        return define_grid_action_spaces(self)

    def action_space(self, agent: str) -> Any:
        return self.action_spaces[agent]

    def action_spec(self) -> dict[str, ArraySpec]:
        """Describe each public action array in configured agent order."""
        specs: dict[str, ArraySpec] = {}
        for agent in self.agents:
            space = self.action_spaces[agent]
            if not isinstance(space.shape, tuple) or any(
                type(size) is not int or size < 0 for size in space.shape
            ):
                raise TypeError(
                    f"Action space for {agent!r} must expose a tuple of "
                    "non-negative integer dimensions."
                )
            if not hasattr(space, "dtype"):
                raise TypeError(
                    f"Action space for {agent!r} must expose an explicit dtype."
                )
            specs[agent] = ArraySpec(
                shape=space.shape,
                dtype=jnp.dtype(space.dtype),
            )
        return specs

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

    def decode_actions_to_requested_power(
        self,
        actions: dict[str, chex.Array],
    ) -> jnp.ndarray:
        """Decode policy actions to flat requested device power in kW.

        The result is float32 ``(K,)`` in configured controllable-device and
        component order. This separates policy encoding from the physical
        device equations used in numerical derivative checks.
        """
        action_components = device_execution.agent_actions_to_control_components(
            self, actions
        )
        requested_power_kW = jnp.zeros((self.num_action_components,), dtype=jnp.float32)
        for plan in self.controllable_device_batch_plans:
            decoded_power_kW = jax.vmap(
                plan.spec.block_class.decode_action,
                in_axes=(0, 0),
            )(
                plan.batched_blocks,
                action_components[plan.action_positions],
            )
            expected_shape = tuple(plan.action_positions.shape)
            if (
                decoded_power_kW.dtype != jnp.float32
                or decoded_power_kW.shape != expected_shape
            ):
                raise ValueError(
                    f"{plan.spec.type_name}.decode_action() must return "
                    f"float32 with shape {expected_shape}; received "
                    f"{decoded_power_kW.dtype} {decoded_power_kW.shape}."
                )
            requested_power_kW = requested_power_kW.at[plan.action_positions].set(
                decoded_power_kW
            )
        return requested_power_kW

    def device_step(
        self,
        state: EnvState,
        actions: dict[str, chex.Array],
    ) -> DeviceStep:
        """Execute passive then controllable batches in catalog protocol order."""
        buffers = device_execution.run_non_controllable_blocks(self, state)
        action_components = device_execution.agent_actions_to_control_components(
            self, actions
        )
        return device_execution.run_controllable_blocks(
            self, state, action_components, buffers
        )

    def device_step_from_requested_power(
        self,
        state: EnvState,
        requested_power_kW: chex.Array,
    ) -> DeviceStep:
        """Execute device physics from decoded requested powers in kW."""
        buffers = device_execution.run_non_controllable_blocks(self, state)
        requested_power_kW = env_validation.require_requested_power(
            self, requested_power_kW
        )
        return device_execution.run_controllable_blocks(
            self,
            state,
            requested_power_kW,
            buffers,
            uses_requested_power=True,
        )

    # Observations
    def get_obs(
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
        import_price = self.profile_signal_values(state, agent_schema, "import_price")
        export_price = self.profile_signal_values(state, agent_schema, "export_price")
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
                (self.environment_parameters.v_max - self.environment_parameters.v_min)
                / 2.0,
                dtype=jnp.float32,
            ),
            jnp.asarray(1e-6, dtype=jnp.float32),
        )
        normalised_voltage = (
            jnp.asarray(voltage_observation, dtype=jnp.float32)[
                controlled_device_indices
            ]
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
        grouped = env_runtime.build_agent_obs(self, observations)
        return {agent: grouped[index] for index, agent in enumerate(self.agents)}

    def get_global_state(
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

    def observation_spec(self) -> dict[str, ArraySpec]:
        """Return reset-derived local observation specs in agent order."""
        return dict(env_runtime.get_protocol_specs(self)[0])

    def state_spec(self) -> Any:
        """Return the reset-derived state PyTree with ``ArraySpec`` leaves."""
        return env_runtime.get_protocol_specs(self)[1]

    def time_step_spec(self) -> TimeStep:
        """Return the reset-derived ``TimeStep`` tree with ``ArraySpec`` leaves."""
        return env_runtime.get_protocol_specs(self)[2]

    @staticmethod
    def profile_signal_values(
        state: EnvState,
        schema: ProfileSchema,
        signal_name: str,
    ) -> jnp.ndarray:
        """Read one schema-declared exact-size ``float32 (N_target,)`` leaf."""
        if signal_name not in schema.signal_names:
            raise KeyError(
                f"Profile schema {schema.group!r} does not declare "
                f"signal {signal_name!r}."
            )
        return jnp.asarray(
            state.profile_values[schema.group][signal_name],
            dtype=jnp.float32,
        )

    # Network physics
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
        raise NotImplementedError("A GridEnv subclass must implement build_network().")

    def set_network(self, network: NetworkBlock) -> None:
        """Set and validate the network built by ``build_network``."""
        network_requirements = getattr(network, "profile_requirements", None)
        if not isinstance(network_requirements, tuple):
            raise TypeError(
                "NetworkBlock.profile_requirements must be an explicit tuple."
            )
        provider_requirements = tuple(
            group.requirement
            for group in self.episode_provider.profile_plan.groups
            if group.requirement.target_kind == "network"
        )
        if provider_requirements != network_requirements:
            raise ValueError(
                "EpisodeProvider network profile requirements do not match "
                "the installed NetworkBlock."
            )
        self.network = network
        validate_network_numeric_bounds(self)

    def network_step(self, state, meter_p_kW, meter_q_kVAr):
        """Return updated network fields, the solve, and device observation voltages."""
        raise NotImplementedError("Define network_step() for the selected network.")

    # Costs, constraints, reward and termination
    @staticmethod
    def _two_sided_constraint(
        lower_margin: chex.Array,
        upper_margin: chex.Array,
    ) -> tuple[chex.Array, chex.Array]:
        """Return violation and worst signed margin for a bounded quantity."""
        violation = (jax.nn.relu(lower_margin) + jax.nn.relu(upper_margin)).astype(
            jnp.float32
        )
        margin = jnp.where(
            jnp.logical_or(lower_margin > 0.0, upper_margin > 0.0),
            violation,
            jnp.maximum(lower_margin, upper_margin),
        ).astype(jnp.float32)
        return violation, margin

    def costs(
        self,
        previous_state: EnvState,
        actions: dict[str, chex.Array],
        device_step: DeviceStep,
        agent_metrics: AgentStepMetrics,
        network_step: NetworkStep,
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
        has_solver_failure = jnp.logical_not(network_step.status.converged).astype(
            jnp.float32
        )
        failure_penalty = (
            has_solver_failure * self.environment_parameters.solver_failure_penalty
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
        network_step: NetworkStep,
        next_state: EnvState,
    ) -> ConstraintValues:
        """Return named device and network violations, margins, and masks."""
        del previous_state, actions, device_step, next_state
        normalised_violations, raw_violations = env_runtime.agent_constraint_infos(
            self, agent_metrics
        )
        normalised_margins, raw_margins, applicability = env_runtime.agent_margin_infos(
            self, agent_metrics
        )
        return ConstraintValues(
            normalised_agent_violations=normalised_violations,
            raw_agent_violations=raw_violations,
            normalised_global_violations={},
            raw_global_violations={},
            normalised_agent_margins=normalised_margins,
            raw_agent_margins=raw_margins,
            normalised_global_margins={},
            raw_global_margins={},
            agent_applicability=applicability,
            global_applicability={},
        )

    def rewards(
        self,
        previous_state: EnvState,
        actions: dict[str, chex.Array],
        device_step: DeviceStep,
        agent_metrics: AgentStepMetrics,
        network_step: NetworkStep,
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
            network_step,
            next_state,
            constraints,
        )
        values = (
            -costs.normalised_agent / 1000.0 - costs.normalised_global_extra
        ).astype(jnp.float32)
        return {agent: values[index] for index, agent in enumerate(self.agents)}

    def termination(
        self,
        previous_state: EnvState,
        next_state: EnvState,
        rewards: dict[str, chex.Array],
        costs: StepCosts,
        constraints: ConstraintValues,
        network_step: NetworkStep,
    ) -> chex.Array:
        """Default grid episodes stop after a failed network solve."""
        del previous_state, next_state, rewards, costs, constraints
        return jnp.logical_not(network_step.status.converged)

    # One environment step
    def step_env(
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
            device_step = self.device_step(state, actions)
        else:
            device_step = self.device_step_from_requested_power(
                state,
                requested_power_kW,
            )
        agent_metrics = aggregate_agent_metrics(self, state, device_step.buffers)
        meter_q_kVAr = self.mapping.sum_device_values_to_agents(
            self.device_q_over_p * device_step.buffers.net_load_contributions
        ).astype(jnp.float32)
        state_after_network, network_step, voltage_observation = self.network_step(
            state,
            agent_metrics.net_load.astype(jnp.float32),
            meter_q_kVAr,
        )
        env_validation.require_float32_shape(
            voltage_observation,
            "network voltage_observation",
            (self.num_devices,),
        )

        next_profiles = gather_profile_values(
            next_episode_step,
            self.episode_provider.profile_plan,
        )
        provisional_state = self.build_state(
            t=state.t + 1,
            soc=device_step.state_updates["soc"],
            indoor_temp=device_step.state_updates["indoor_temp"],
            previous_generator_power=device_step.state_updates["previous_generator_power"],
            profile_values=next_profiles,
            substation_power=state_after_network.substation_power,
            v_min_A=state_after_network.v_min_A,
            v_max_A=state_after_network.v_max_A,
            v_min_B=state_after_network.v_min_B,
            v_max_B=state_after_network.v_max_B,
            v_min_C=state_after_network.v_min_C,
            v_max_C=state_after_network.v_max_C,
            max_line_loading=state_after_network.max_line_loading,
            user_state=state.user_state,
            network_state=network_step.state,
        )
        user_state = self.update_user_state(
            key,
            state,
            actions,
            provisional_state,
        )
        env_validation.validate_user_state_update(self, state.user_state, user_state)
        next_state = provisional_state.replace(user_state=user_state)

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
        terminated = self.termination(
            state,
            next_state,
            rewards,
            costs,
            constraints,
            network_step,
        )
        env_validation.require_bool_shape(terminated, "termination() result", ())
        observations = env_validation.validated_observations(
            self,
            next_state,
            voltage_observation,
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

    @partial(jax.jit, static_argnums=(0,))
    def step(
        self,
        key: chex.PRNGKey,
        state: EnvState,
        actions: dict[str, chex.Array],
        next_episode_step: EpisodeStep,
    ) -> tuple[EnvState, TimeStep]:
        """Execute one transition without automatic reset or telemetry."""
        transition = self.step_env(key, state, actions, next_episode_step)
        transition = env_runtime.finalize_transition(self, state, transition)
        return transition.next_state, env_runtime.time_step_from_transition(
            self, state, transition
        )

    @partial(jax.jit, static_argnums=(0,))
    def step_with_telemetry(
        self,
        key: chex.PRNGKey,
        state: EnvState,
        actions: dict[str, chex.Array],
        next_episode_step: EpisodeStep,
    ) -> tuple[EnvState, TimeStep, dict[str, chex.Array]]:
        """Execute one transition and create its declared telemetry once."""
        transition = self.step_env(key, state, actions, next_episode_step)
        transition = env_runtime.finalize_transition(self, state, transition)
        telemetry = self.telemetry(transition)
        env_validation.validate_telemetry(self, telemetry)
        time_step = env_runtime.time_step_from_transition(self, state, transition)
        return transition.next_state, time_step, telemetry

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
        transition = self.step_env(key, state, actions, next_episode_step)
        transition = env_runtime.finalize_transition(self, state, transition)
        return (
            transition.next_state,
            env_runtime.time_step_from_transition(self, state, transition),
            transition.telemetry_context.network_step.status.converged,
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
        requested_power_kW = env_validation.require_requested_power(
            self, requested_power_kW
        )
        transition = self.step_env(
            key,
            state,
            {} if policy_actions is None else policy_actions,
            next_episode_step,
            requested_power_kW=requested_power_kW,
        )
        return env_runtime.finalize_transition(self, state, transition)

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
        return transition.next_state, env_runtime.time_step_from_transition(
            self,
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
            transition.telemetry_context.network_step.status.converged
        )
        return (
            transition.next_state,
            env_runtime.time_step_from_transition(self, state, transition),
            network_solver_converged,
        )

    # Optional telemetry
    def telemetry_schema(self) -> tuple[TelemetryField, ...]:
        """Describe physical and learning signals for grid diagnostics."""
        return grid_telemetry_schema(self)

    def _network_telemetry_schema(self) -> tuple[TelemetryField, ...]:
        """Return network-specific diagnostics beyond the shared grid state."""
        return ()

    def network_telemetry(self, network_step: NetworkStep) -> dict[str, chex.Array]:
        """Return measurements specific to this network without a new solve."""
        return {}

    def telemetry(
        self,
        transition: CoreTransition,
    ) -> dict[str, chex.Array]:
        """Build telemetry from the already-computed grid transition."""
        return grid_telemetry(self, transition)


__all__ = ("GridEnv", "State")
