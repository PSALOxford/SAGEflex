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

from sageflex.env_tools.spaces import Box, Discrete, MultiDiscrete, Space
from sageflex.agents.agent import AGENT_SPEC
from sageflex.devices import DEVICE_SPECS
from sageflex.data.assignments import gather_profile_values
from sageflex.env_tools.numeric_bounds import initialize_network_numeric_bounds
from sageflex.env_tools import builder, device_batching

from sageflex.env_tools.telemetry import (
    grid_telemetry,
    grid_telemetry_schema,
    CoreTransition,
    TelemetryField,
    TransitionContext,
)
from sageflex.networks.api import (
    NetworkBlock,
    PowerFlowOutput,
)
from .types import (
    ArrayTimeStep,
    tree_specs,
    AgentStepMetrics,
    ConstraintValues,
    DeviceOutput,
    EnvState,
    EpisodeStep,
    ProfileValues,
    StepCosts,
    StepBuffers,
    TimeStep,
)


@struct.dataclass
class State(EnvState):
    """Fixed-shape physical and network state for grid-control problems."""

    substation_p_kW: chex.Array  # float32 scalar, kW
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
        """Construct a fixed-layout grid environment on the Python host.

        Parameters
        ----------
        agent_configs : list of dict, optional
            Ordered agents and their devices. Controls meter ownership,
            device parameters and per-agent observation/action widths.
        hours : int, default 24
            Physical duration of one episode in hours.
        dt : float, default 0.25
            Duration of one transition in hours. ``hours / dt`` is the fixed
            episode length and must match the verified profile resolution.
        data_split : str, default 'train'
            Provider split used by the environment, normally train or test.
        network_seed : int, default 42
            Build-time seed for unspecified meter placement, not reset or
            policy-sampling randomness.
        network_name : str, default 'ieee13'
            Case chosen by the concrete environment; HEMS uses ``'hems'``.
        environment_parameters : object, optional
            Concrete environment's ``EnvironmentParameters`` with capacities,
            constraint references and solver choices.
        action_type : {'continuous', 'discrete'}, default 'continuous'
            Policy-facing action representation.
        discrete_action_bins : int, default 5
            Categories per built-in controllable-device component in discrete
            mode. Ignored for continuous actions.
        episode_provider : BaseEpisodeProvider
            Required prepared profile provider. Direct construction does not
            create data or own the provider's lifetime.
        network : NetworkBlock, optional
            Injected physical model. ``None`` builds the concrete environment's
            configured network.

        Notes
        -----
        Instantiate a concrete subclass: HEMS, DistNetEnv or TransDistNetEnv.
        Use ``sageflex.build_experiment`` to manage a provider. Construction
        resolves arrays, shapes, scaling and network files outside ``jit``;
        the resulting ``reset`` and ``step`` operations are compiled.
        """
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
        stored_energy_kWh: chex.Array,
        indoor_temperature_degC: chex.Array,
        previous_generator_power_kW: chex.Array,
        profile_values: ProfileValues,
        substation_p_kW: chex.Array,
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
            stored_energy_kWh=jnp.asarray(stored_energy_kWh, dtype=dtype),
            indoor_temperature_degC=jnp.asarray(indoor_temperature_degC, dtype=dtype),
            previous_generator_power_kW=jnp.asarray(
                previous_generator_power_kW, dtype=dtype
            ),
            profile_values=profile_values,
            substation_p_kW=jnp.asarray(substation_p_kW, dtype=dtype),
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
        actions: chex.Array,
        provisional_next_state: EnvState,
    ) -> Any:
        """Advance optional research state after the physical transition."""
        del key, actions, provisional_next_state
        return previous_state.user_state

    def initial_state_arrays(
        self,
        use_random_perturbation: bool = True,
        key: chex.PRNGKey | None = None,
    ) -> tuple[jnp.ndarray, ...]:
        """Return one float32 ``(D,)`` initial array per physical state field.

        Device initial_state_bounds() supplies initial, lower, upper and
        perturbation_scale. Construction stores the scaled span
        (upper - lower) * perturbation_scale. Reset returns
        clip(initial + Uniform(-0.5, 0.8) * scaled_span, lower, upper).
        Keys split in physical_state_fields order. This sampling rule belongs
        to reset, not to the learner's exploration policy.
        """
        if key is None:
            key = jax.random.PRNGKey(self.network_seed)
        keys = jax.random.split(key, len(self.physical_state_fields))
        values: list[jnp.ndarray] = []
        for field, field_key in zip(self.physical_state_fields, keys):
            initial = self.initial_state_values[field]
            if use_random_perturbation:
                random_offset = jax.random.uniform(
                    field_key,
                    shape=(self.num_devices,),
                    minval=-0.5,
                    maxval=0.8,
                    dtype=jnp.float32,
                )
                initial = initial + (
                    random_offset * self.state_perturbation_spans[field]
                )
                initial = jnp.clip(
                    initial,
                    self.state_lower_bounds[field],
                    self.state_upper_bounds[field],
                )
            values.append(jnp.asarray(initial, dtype=jnp.float32))
        return tuple(values)

    def reset_env(
        self,
        key: chex.PRNGKey,
        episode_step: EpisodeStep,
        init_state_arrays: tuple[chex.Array, ...] | None = None,
    ) -> tuple[EnvState, ArrayTimeStep]:
        """Reset physical state and return the numerical ``ArrayTimeStep``.

        ``episode_step`` has the public reset profile layout. Optional initial
        state arrays follow ``physical_state_fields`` order, each float32
        ``(D,)``. Observations are float32 ``(sum(O_agent),)`` and rewards are
        float32 ``(A,)`` in configured agent order. Other fields have the public
        timestep semantics. Pure JAX; supports eager calls, JIT and vmap.
        """
        user_state_key, init_state_key = jax.random.split(key)
        if init_state_arrays is None:
            init_state_arrays = self.initial_state_arrays(key=init_state_key)
        physical_state = {
            field: values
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
            stored_energy_kWh=physical_state["stored_energy_kWh"],
            indoor_temperature_degC=physical_state["indoor_temperature_degC"],
            previous_generator_power_kW=physical_state["previous_generator_power_kW"],
            profile_values=profile_values,
            substation_p_kW=0.0,
            v_min_A=1.0,
            v_max_A=1.0,
            v_min_B=1.0,
            v_max_B=1.0,
            v_min_C=1.0,
            v_max_C=1.0,
            max_line_loading=0.0,
            user_state=(),
            network_state=self.network.initial_solver_state(),
        )
        user_state = self.initial_user_state(user_state_key, state)
        state = state.replace(user_state=user_state)
        voltage = jnp.ones((self.num_devices,), dtype=jnp.float32)
        observations = self.get_obs(state, voltage)
        agent_zeros = jnp.zeros((self.num_agents,), dtype=jnp.float32)
        scalar_zero = jnp.asarray(0.0, dtype=jnp.float32)
        agent_false = jnp.zeros((self.num_agents,), dtype=jnp.bool_)
        scalar_false = jnp.asarray(False, dtype=jnp.bool_)
        normalised_agent = {name: agent_zeros for name in self.agent_constraint_names}
        raw_agent = {
            constraint.raw_name: agent_zeros
            for constraint in self.agent_constraint_specs
        }
        normalised_global = {name: scalar_zero for name in self.global_constraint_names}
        raw_global = {
            raw_name: scalar_zero
            for raw_name in self.global_constraint_raw_names.values()
        }
        constraints = ConstraintValues(
            normalised_agent_violations=normalised_agent,
            raw_agent_violations=raw_agent,
            normalised_global_violations=normalised_global,
            raw_global_violations=raw_global,
            normalised_agent_margins=normalised_agent,
            raw_agent_margins=raw_agent,
            normalised_global_margins=normalised_global,
            raw_global_margins=raw_global,
            agent_applicability={
                name: agent_false for name in self.agent_constraint_names
            },
            global_applicability={
                name: scalar_false for name in self.global_constraint_names
            },
        )
        time_step = ArrayTimeStep(
            observations=observations,
            global_observation=self.get_global_state(state, observations),
            rewards=agent_zeros,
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
            constraints=constraints,
        )
        return state, time_step

    @partial(jax.jit, static_argnums=(0,))
    def reset(
        self,
        key: chex.PRNGKey,
        episode_step: EpisodeStep,
    ) -> tuple[EnvState, TimeStep]:
        """Sample physical initial state and return the episode's first timestep.

        Parameters
        ----------
        key : JAX PRNG key
            Explicit key for physical reset randomness. Split a new key for
            each independent reset.
        episode_step : mapping of str to mapping of str to array
            First profile row of the episode. Each float32 leaf has shape
            ``(P_group,)`` in the provider's source-profile order. The
            environment gathers those values for its assigned targets.

        Returns
        -------
        state : EnvState
            Fixed-shape physical PyTree at time index zero. Built-in physical
            arrays use float32; the clock uses int32.
        time_step : TimeStep
            Per-agent observations with shape ``(O_agent,)`` and float32 dtype.
            Rewards, costs and violations are zero; ``first=True``, both ending
            flags are false, and ``discount=1``.

        Notes
        -----
        Automatically JIT-compiled with the environment static. Supports
        ``vmap`` over keys and matching profile rows. Reads no files and does
        not mutate the environment or provider. See Tutorial 2 for a complete
        reset/step example.
        """
        state, time_step = self.reset_env(key, episode_step)
        return state, self._agent_time_step(time_step)

    def reset_from_state(
        self,
        key: chex.PRNGKey,
        episode_step: EpisodeStep,
        init_state_arrays: tuple[chex.Array, ...],
    ) -> tuple[EnvState, TimeStep]:
        """Reset from explicit arrays in physical_state_fields order."""
        initial_state = tuple(
            jnp.asarray(array, dtype=jnp.float32) for array in init_state_arrays
        )
        state, time_step = self.reset_env(key, episode_step, initial_state)
        return state, self._agent_time_step(time_step)

    # Actions and device physics
    def define_action_spaces(self) -> dict[str, Space]:
        """Flatten each agent's configured device-action vectors in device order."""
        action_spaces: dict[str, Space] = {}
        for agent_index, agent in enumerate(self.agents):
            component_spaces = tuple(
                self.controllable_action_spaces[int(position)]
                for position in self.mapping.agent_controllable_positions[agent_index]
            )
            if self.action_type == "continuous":
                action_spaces[agent] = Box(
                    -1.0,
                    1.0,
                    (self.agent_action_dims[agent_index],),
                    dtype=jnp.float32,
                )
            elif self.action_type == "discrete":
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
                action_spaces[agent] = MultiDiscrete(tuple(category_counts))
            else:
                raise ValueError(
                    f"Unsupported environment action_type={self.action_type!r}."
                )
        return action_spaces

    def action_space(self, agent: str) -> Any:
        return self.action_spaces[agent]

    def action_spec(self) -> dict[str, ArraySpec]:
        """Describe the action vector expected for each configured agent.

        Returns
        -------
        specs : dict of str to ArraySpec
            Keys follow agent order. Each spec has shape ``(U_agent,)`` and
            dtype float32 for continuous commands or int32 for discrete ones.
            Call on the host before constructing a batched policy.
        """
        specs: dict[str, ArraySpec] = {}
        for agent in self.agents:
            space = self.action_spaces[agent]
            specs[agent] = ArraySpec(
                shape=space.shape,
                dtype=jnp.dtype(space.dtype),
            )
        return specs

    def apply_actions(
        self,
        actions: chex.Array,
    ) -> jnp.ndarray:
        """Arrange agent actions in the configured controllable-device order."""
        return actions.astype(jnp.float32)

    def broadcast_agent_commands(
        self,
        actions: chex.Array,
    ) -> jnp.ndarray:
        """Repeat one scalar command per agent across all owned components."""
        return actions[self.action_component_to_agent].astype(jnp.float32)

    def decode_actions_to_requested_power(
        self,
        actions: dict[str, chex.Array],
    ) -> jnp.ndarray:
        """Decode policy actions to flat requested device power in kW.

        The result is float32 ``(K,)`` in configured controllable-device and
        component order. This separates policy encoding from the physical
        device equations used in numerical derivative checks.
        """
        action_components = self.apply_actions(self._flat_agent_actions(actions))
        requested_power_kW = jnp.zeros((self.num_action_components,), dtype=jnp.float32)
        for plan in self.controllable_device_batch_plans:
            decoded_power_kW = jax.vmap(
                plan.spec.block_class.decode_action,
                in_axes=(0, 0),
            )(
                plan.batched_blocks,
                action_components[plan.action_positions],
            )
            requested_power_kW = requested_power_kW.at[plan.action_positions].set(
                decoded_power_kW
            )
        return requested_power_kW

    def device_step(
        self,
        state: EnvState,
        actions: chex.Array,
    ) -> DeviceOutput:
        """Execute passive then controllable batches in catalog protocol order."""
        buffers = device_batching.run_non_controllable_blocks(self, state)
        action_components = self.apply_actions(actions)
        return device_batching.run_controllable_blocks(
            self, state, action_components, buffers
        )

    def device_step_from_requested_power(
        self,
        state: EnvState,
        requested_power_kW: chex.Array,
    ) -> DeviceOutput:
        """Execute device physics from decoded requested powers in kW."""
        buffers = device_batching.run_non_controllable_blocks(self, state)

        return device_batching.run_controllable_blocks(
            self,
            state,
            requested_power_kW,
            buffers,
            uses_requested_power=True,
        )

    def aggregate_agent_metrics(
        self,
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
        metrics = self.mapping.sum_device_values_to_agents(device_metrics)
        constraint_start = 2
        normalised_start = constraint_start + self.num_agent_constraints
        agent_net_load = metrics[:, 0]
        agent_schema = self.agent_spec.profile_schema
        import_price = self.profile_signal_values(state, agent_schema, "import_price")
        export_price = self.profile_signal_values(state, agent_schema, "export_price")
        energy_cost = (
            jax.nn.relu(agent_net_load) * import_price
            - jax.nn.relu(-agent_net_load) * export_price
        ) * self.dt

        # A constraint owned by several devices uses the worst signed margin.
        margin_shape = (self.num_agents, self.num_agent_constraints)
        missing_margins = jnp.full(margin_shape, -jnp.inf, dtype=jnp.float32)
        raw_margins = missing_margins.at[self.device_to_agent].max(
            buffers.raw_constraint_margins
        )
        normalised_margins = missing_margins.at[self.device_to_agent].max(
            buffers.normalised_constraint_margins
        )
        # Ownership is static; a terminal target is checked only at the horizon.
        terminal_constraints = jnp.asarray(
            [constraint.terminal for constraint in self.agent_constraint_specs],
            dtype=jnp.bool_,
        )
        is_final_transition = state.t >= self.episode_length - 1
        applicability = self.agent_constraint_applicability & (
            ~terminal_constraints | is_final_transition
        )
        return AgentStepMetrics(
            net_load=agent_net_load.astype(jnp.float32),
            raw_cost=(metrics[:, 1] + energy_cost).astype(jnp.float32),
            raw_constraints=metrics[:, constraint_start:normalised_start].astype(
                jnp.float32
            ),
            normalised_constraints=metrics[:, normalised_start:].astype(jnp.float32),
            raw_constraint_margins=jnp.where(applicability, raw_margins, 0.0).astype(
                jnp.float32
            ),
            normalised_constraint_margins=jnp.where(
                applicability, normalised_margins, 0.0
            ).astype(jnp.float32),
            constraint_applicability=applicability,
        )

    # Observations
    def get_obs(
        self,
        state: EnvState,
        voltage_observation: chex.Array,
    ) -> chex.Array:
        """Construct each agent's local observation from the completed state.

        Parameters
        ----------
        state : EnvState
            Current physical state and gathered profile values.
        voltage_observation : float32 array, shape (num_devices,)
            Device-location voltage magnitudes in pu, in physical device order.
            HEMS supplies unit voltage.

        Returns
        -------
        observations : float32 array, shape (sum(O_agent),)
            Unpadded agent vectors concatenated in ``self.agents`` order. Each
            device contributes elapsed episode fraction, resource level,
            passive meter demand, import price, export price, outdoor
            temperature, urgency and voltage, in that order.

        Notes
        -----
        Demand, tariff and weather scales use training profiles; time, resource
        and voltage scales use model limits. Devices are concatenated in the
        configured controllable-device order. Values are normalized, not raw
        physical units. Pure array operations compose with JAX transforms.
        """
        observation_time = jnp.minimum(state.t, self.episode_length - 1)
        remaining_episode_fraction = (
            jnp.maximum(
                jnp.asarray(1.0, dtype=jnp.float32),
                jnp.asarray(self.episode_length - observation_time, dtype=jnp.float32),
            )
            * self.inverse_episode_length
        )

        resource, urgency, outdoor_temperature = (
            device_batching.device_observation_features(
                self,
                state,
                remaining_episode_fraction,
            )
        )

        net_demand = jnp.zeros((self.num_agents,), dtype=jnp.float32)
        for spec in self.device_specs:
            telemetry = spec.profile_telemetry
            if telemetry is None or telemetry.net_demand_sign == 0.0:
                continue
            device_type = spec.type_name
            if self.device_type_counts.get(device_type, 0) == 0:
                continue
            schema = spec.profile_schema

            values = self.profile_signal_values(
                state,
                schema,
                telemetry.signal,
            )
            owners = jnp.asarray(
                self.episode_provider.profile_plan.group(schema.group).owner_indices,
                dtype=jnp.int32,
            )
            net_demand = net_demand.at[owners].add(telemetry.net_demand_sign * values)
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
        return observations.reshape(-1)

    def get_global_state(
        self,
        state: EnvState,
        observations: chex.Array,
    ) -> chex.Array:
        """Construct the centralized critic's input without changing actor inputs.

        Parameters
        ----------
        state : EnvState
            Current state; unused by the default concatenation.
        observations : float32 array, shape (sum(O_agent),)
            Local observations concatenated in configured agent order.

        Returns
        -------
        global_observation : float32 array, shape (S,)
            Local observations concatenated in ``self.agents`` order, where
            ``S`` is their total width. An override may expose critic-only
            state, but its width and dtype must remain fixed.

        Notes
        -----
        Called at reset and after each transition. Uses pure JAX operations;
        does not mutate state or make future profile values available.
        """
        del state
        return observations

    def _specs(
        self,
    ) -> tuple[dict[str, ArraySpec], Any, TimeStep]:
        """Infer reset shapes without executing physics or per-agent JAX slices."""
        if self._protocol_specs is None:
            episode_step = {
                group.group: {
                    signal_name: jnp.zeros(
                        (len(group.source_ids),),
                        dtype=jnp.float32,
                    )
                    for signal_name in group.signal_names
                }
                for group in self.episode_provider.profile_plan.groups
            }
            initial_state = self.initial_state_arrays(use_random_perturbation=False)
            state, time_step = jax.eval_shape(
                self.reset_env,
                jax.random.PRNGKey(0),
                episode_step,
                initial_state,
            )
            numeric_specs = tree_specs(time_step)
            observation_specs = self.observation_spec()
            self._protocol_specs = (
                observation_specs,
                tree_specs(state),
                TimeStep(
                    observations=observation_specs,
                    global_observation=numeric_specs.global_observation,
                    rewards={
                        agent: ArraySpec((), numeric_specs.rewards.dtype)
                        for agent in self.agents
                    },
                    first=numeric_specs.first,
                    terminated=numeric_specs.terminated,
                    truncated=numeric_specs.truncated,
                    discount=numeric_specs.discount,
                    costs=numeric_specs.costs,
                    constraints=numeric_specs.constraints,
                ),
            )
        return self._protocol_specs

    def observation_spec(self) -> dict[str, ArraySpec]:
        """Describe each agent's local observation vector.

        Returns
        -------
        specs : dict of str to ArraySpec
            Static ``(O_agent,)`` float32 specs in agent order. Widths may
            differ. Override this method when ``get_obs`` changes widths.
        """
        return {
            agent: ArraySpec((8 * count,), jnp.dtype(jnp.float32))
            for agent, count in zip(self.agents, self.agent_controllable_device_counts)
        }

    def state_spec(self) -> Any:
        """Describe the environment state without sampling a real episode.

        Returns
        -------
        specs : PyTree of ArraySpec
            Reset-derived state structure. Each leaf records shape and dtype,
            not a numerical value. Derived and custom state fields are included.
            Host inspection caches the specs; call before tracing a learner.
        """
        return self._specs()[1]

    def time_step_spec(self) -> TimeStep:
        """Describe observations, rewards, costs, constraints and episode flags.

        Returns
        -------
        specs : TimeStep
            Reset-derived structure with ``ArraySpec`` leaves. Local
            observations use ``(O_agent,)``; rewards and flags are scalars;
            agent constraint arrays use ``(num_agents,)``. Host inspection
            caches this structure; call before tracing a learner.
        """
        return self._specs()[2]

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
        initialize_network_numeric_bounds(self)

    def network_step(self, state, meter_p_kW, meter_q_kVAr, *, adjoint_diagnostic=None):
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
        actions: chex.Array,
        device_output: DeviceOutput,
        agent_metrics: AgentStepMetrics,
        power_flow_output: PowerFlowOutput,
        next_state: EnvState,
    ) -> StepCosts:
        """Return normalized and physical operating costs for this step.

        The learner scale is raw cost / mean controllable-device power * 200.
        It is a fixed objective scale, not a currency conversion or a statistic
        fitted to costs. rewards() applies the separate divisor of 1000.
        """
        del previous_state, actions, device_output, next_state
        normalised_agent = (
            agent_metrics.raw_cost / self.mean_power_scale * 200
        ).astype(jnp.float32)
        has_solver_failure = jnp.logical_not(power_flow_output.status.converged).astype(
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
        actions: chex.Array,
        device_output: DeviceOutput,
        agent_metrics: AgentStepMetrics,
        power_flow_output: PowerFlowOutput,
        next_state: EnvState,
    ) -> ConstraintValues:
        """Return named device and network violations, margins, and masks."""
        del previous_state, actions, device_output, next_state
        normalised_violations = {
            constraint.name: agent_metrics.normalised_constraints[:, constraint_index]
            for constraint_index, constraint in enumerate(self.agent_constraint_specs)
        }
        raw_violations = {
            constraint.raw_name: agent_metrics.raw_constraints[:, constraint_index]
            for constraint_index, constraint in enumerate(self.agent_constraint_specs)
        }
        normalised_margins = {
            constraint.name: agent_metrics.normalised_constraint_margins[
                :, constraint_index
            ]
            for constraint_index, constraint in enumerate(self.agent_constraint_specs)
        }
        raw_margins = {
            constraint.raw_name: agent_metrics.raw_constraint_margins[
                :, constraint_index
            ]
            for constraint_index, constraint in enumerate(self.agent_constraint_specs)
        }
        applicability = {
            constraint.name: agent_metrics.constraint_applicability[:, constraint_index]
            for constraint_index, constraint in enumerate(self.agent_constraint_specs)
        }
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
        actions: chex.Array,
        device_output: DeviceOutput,
        agent_metrics: AgentStepMetrics,
        power_flow_output: PowerFlowOutput,
        next_state: EnvState,
        costs: StepCosts,
        constraints: ConstraintValues,
    ) -> chex.Array:
        """Reward low operating cost and optionally penalize failed solves.

        Constraint signals remain separate for soft- or hard-constrained
        learners. The reward is ``-cost / 1000 - failure_penalty``.
        The built-in failure penalty defaults to zero. Set a nonzero penalty
        explicitly in the experiment configuration.
        """
        del (
            previous_state,
            actions,
            device_output,
            agent_metrics,
            power_flow_output,
            next_state,
            constraints,
        )
        values = (
            -costs.normalised_agent / 1000.0 - costs.normalised_global_extra
        ).astype(jnp.float32)
        return values

    def termination(
        self,
        previous_state: EnvState,
        next_state: EnvState,
        rewards: chex.Array,
        costs: StepCosts,
        constraints: ConstraintValues,
        power_flow_output: PowerFlowOutput,
    ) -> chex.Array:
        """Default grid episodes stop after a failed network solve."""
        del previous_state, next_state, rewards, costs, constraints
        return jnp.logical_not(power_flow_output.status.converged)

    # One environment step
    def step_env(
        self,
        key: chex.PRNGKey,
        state: EnvState,
        actions: chex.Array,
        next_episode_step: EpisodeStep,
        *,
        requested_power_kW: chex.Array | None = None,
        adjoint_diagnostic: chex.Array | None = None,
    ) -> CoreTransition:
        """Run action → devices → network → state → signals → observation."""
        if requested_power_kW is None:
            device_output = self.device_step(state, actions)
        else:
            device_output = self.device_step_from_requested_power(
                state,
                requested_power_kW,
            )
        agent_metrics = self.aggregate_agent_metrics(state, device_output.buffers)
        meter_q_kVAr = self.mapping.sum_device_values_to_agents(
            self.device_q_over_p * device_output.buffers.net_load_contributions
        ).astype(jnp.float32)
        state_after_network, power_flow_output, voltage_observation = self.network_step(
            state,
            agent_metrics.net_load.astype(jnp.float32),
            meter_q_kVAr,
            **({} if adjoint_diagnostic is None else {"adjoint_diagnostic": adjoint_diagnostic}),
        )

        next_profiles = gather_profile_values(
            next_episode_step,
            self.episode_provider.profile_plan,
        )
        provisional_state = self.build_state(
            t=state.t + 1,
            stored_energy_kWh=device_output.state_updates["stored_energy_kWh"],
            indoor_temperature_degC=device_output.state_updates[
                "indoor_temperature_degC"
            ],
            previous_generator_power_kW=device_output.state_updates[
                "previous_generator_power_kW"
            ],
            profile_values=next_profiles,
            substation_p_kW=state_after_network.substation_p_kW,
            v_min_A=state_after_network.v_min_A,
            v_max_A=state_after_network.v_max_A,
            v_min_B=state_after_network.v_min_B,
            v_max_B=state_after_network.v_max_B,
            v_min_C=state_after_network.v_min_C,
            v_max_C=state_after_network.v_max_C,
            max_line_loading=state_after_network.max_line_loading,
            user_state=state.user_state,
            network_state=power_flow_output.solver_state,
        )
        user_state = self.update_user_state(
            key,
            state,
            actions,
            provisional_state,
        )
        next_state = provisional_state.replace(user_state=user_state)

        costs = self.costs(
            state,
            actions,
            device_output,
            agent_metrics,
            power_flow_output,
            next_state,
        )
        constraints = self.constraints(
            state,
            actions,
            device_output,
            agent_metrics,
            power_flow_output,
            next_state,
        )
        rewards = self.rewards(
            state,
            actions,
            device_output,
            agent_metrics,
            power_flow_output,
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
            power_flow_output,
        )
        observations = self.get_obs(next_state, voltage_observation)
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
                device_output=device_output,
                agent_metrics=agent_metrics,
                power_flow_output=power_flow_output,
                next_profile_values=next_profiles,
            ),
        )

    def _complete_transition(
        self,
        previous_state: EnvState,
        transition: CoreTransition,
    ) -> tuple[CoreTransition, ArrayTimeStep]:
        """Apply the shared clock and episode boundary."""
        next_t = previous_state.t + jnp.asarray(1, dtype=jnp.int32)
        # Time is an environment-boundary value, not a custom logic output.
        transition = transition._replace(
            next_state=transition.next_state.replace(t=next_t)
        )
        truncated = jnp.asarray(next_t >= self.episode_length, dtype=jnp.bool_)
        ended = jnp.logical_or(transition.terminated, truncated)
        time_step = ArrayTimeStep(
            observations=transition.observations,
            global_observation=self.get_global_state(
                transition.next_state, transition.observations
            ),
            rewards=transition.rewards,
            first=jnp.asarray(False, dtype=jnp.bool_),
            terminated=transition.terminated,
            truncated=truncated,
            discount=jnp.where(ended, 0.0, 1.0).astype(jnp.float32),
            costs=transition.costs,
            constraints=transition.constraints,
        )
        return transition, time_step

    def _flat_agent_actions(self, actions: dict[str, chex.Array]) -> chex.Array:
        return jnp.concatenate(tuple(actions[agent] for agent in self.agents))

    def _agent_time_step(self, time_step: ArrayTimeStep) -> TimeStep:
        """Format arrays only at the public agent-dictionary boundary."""
        observations = {}
        start = 0
        specs = self.observation_spec()
        for agent in self.agents:
            end = start + specs[agent].shape[0]
            observations[agent] = time_step.observations[start:end]
            start = end
        return TimeStep(
            observations=observations,
            global_observation=time_step.global_observation,
            rewards={agent: time_step.rewards[i] for i, agent in enumerate(self.agents)},
            first=time_step.first,
            terminated=time_step.terminated,
            truncated=time_step.truncated,
            discount=time_step.discount,
            costs=time_step.costs,
            constraints=time_step.constraints,
        )

    @partial(jax.jit, static_argnums=(0,))
    def step_arrays(
        self,
        key: chex.PRNGKey,
        state: EnvState,
        actions: chex.Array,
        next_episode_step: EpisodeStep,
        adjoint_diagnostic: chex.Array | None = None,
    ) -> tuple[EnvState, ArrayTimeStep, chex.Array]:
        """Advance the same physics as ``step`` without agent dictionaries.

        Parameters
        ----------
        key : JAX PRNG key
            Explicit transition randomness.
        state : EnvState
            Current physical state PyTree.
        actions : array, shape (sum(U_agent),)
            Commands concatenated in configured agent order, then local
            component order. Float32 continuous or int32 discrete commands.
        next_episode_step : mapping
            Next profile row, with the public ``step`` layout.
        adjoint_diagnostic : float32 scalar, optional
            Zero first-order diagnostic probe, separate from physical actions.
            Gradient learners use its cotangent to report adjoint clearing.

        Returns
        -------
        next_state : EnvState
            Updated physical state, without auto-reset.
        time_step : ArrayTimeStep
            Flat float32 observations and agent-order rewards. Costs,
            constraints and episode flags match public ``TimeStep``.
        converged : bool scalar
            Status of the current network solve.

        Notes
        -----
        Automatically JIT-compiled; supports vmap and the derivatives supplied
        by the configured device and network models. No file I/O or mutation.
        """
        transition = self.step_env(key, state, actions, next_episode_step,
            **({} if adjoint_diagnostic is None else {"adjoint_diagnostic": adjoint_diagnostic}))
        transition, time_step = self._complete_transition(state, transition)
        return (
            transition.next_state,
            time_step,
            transition.telemetry_context.power_flow_output.status.converged,
        )

    @partial(jax.jit, static_argnums=(0,))
    def step(
        self,
        key: chex.PRNGKey,
        state: EnvState,
        actions: dict[str, chex.Array],
        next_episode_step: EpisodeStep,
    ) -> tuple[EnvState, TimeStep]:
        """Advance device and network physics by one configured timestep.

        Parameters
        ----------
        key : JAX PRNG key
            Explicit transition key for stochastic environment equations.
        state : EnvState
            State returned by reset or the previous step, with unchanged
            PyTree structure, shapes and dtypes.
        actions : dict of str to array
            Per-agent ``(U_agent,)`` vectors in controllable-device order.
            Continuous commands are float32 with nominal range ``[-1, 1]``;
            discrete commands are int32 categorical indices. Built-in devices
            clip/decode execution commands. Scientific hooks receive the original
            values concatenated in agent order, before device clipping.
        next_episode_step : mapping of str to mapping of str to array
            Profile row for the next observation, with the same structure as
            reset's ``episode_step``. Physics uses the current state's row.

        Returns
        -------
        next_state : EnvState
            Updated physical/network state at the next interval boundary.
        time_step : TimeStep
            Float32 local observations/rewards, typed costs and constraints,
            global observation, and scalar boundary flags. ``terminated`` is
            task-defined (normally solver failure); ``truncated`` marks the
            fixed horizon. Either sets ``discount=0``. ``first`` is false.

        Notes
        -----
        Automatically JIT-compiled. Devices step first, then the network;
        state, costs, constraints, rewards and observations follow. Physical
        units are defined in the environment/device reference. Does not read
        files, mutate inputs, emit telemetry or auto-reset. The caller stops
        at an episode boundary. Batch independent states with ``vmap``.
        """
        next_state, time_step, _ = self.step_arrays(
            key, state, self._flat_agent_actions(actions), next_episode_step
        )
        return next_state, self._agent_time_step(time_step)

    @partial(jax.jit, static_argnums=(0,))
    def step_with_telemetry(
        self,
        key: chex.PRNGKey,
        state: EnvState,
        actions: dict[str, chex.Array],
        next_episode_step: EpisodeStep,
    ) -> tuple[EnvState, TimeStep, dict[str, chex.Array]]:
        """Advance one step and also return physical diagnostic arrays.

        Parameters
        ----------
        key, state, actions, next_episode_step
            Same inputs, units and profile alignment as :meth:`step`.

        Returns
        -------
        next_state : EnvState
            Same physical transition as ``step``.
        time_step : TimeStep
            Same learning signals and episode flags as ``step``.
        telemetry : dict of str to array
            Named physical measurements. ``telemetry_schema()`` declares each
            leaf's shape, dtype and unit. Constructed from this transition;
            no second device step or power-flow solve is performed.

        Notes
        -----
        JIT-compiled and compatible with batched replay. Use ``step`` when
        these extra diagnostics are not needed.
        """
        next_state, time_step, telemetry = self.step_arrays_with_telemetry(
            key, state, self._flat_agent_actions(actions), next_episode_step
        )
        return next_state, self._agent_time_step(time_step), telemetry

    @partial(jax.jit, static_argnums=(0,))
    def step_arrays_with_telemetry(
        self,
        key: chex.PRNGKey,
        state: EnvState,
        actions: chex.Array,
        next_episode_step: EpisodeStep,
    ) -> tuple[EnvState, ArrayTimeStep, dict[str, chex.Array]]:
        """Step flat agent-order actions and report the same solve's telemetry.

        This is the numerical form of ``step_with_telemetry``. Actions have
        shape ``(sum(U_agent),)``; observations remain flat, rewards are ``(A,)``.
        All physical equations and episode boundaries are shared with ``step``.
        """
        transition = self.step_env(key, state, actions, next_episode_step)
        transition, time_step = self._complete_transition(state, transition)
        return transition.next_state, time_step, self.telemetry(transition)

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
        next_state, time_step, converged = self.step_arrays(
            key, state, self._flat_agent_actions(actions), next_episode_step
        )
        return (
            next_state,
            self._agent_time_step(time_step),
            converged,
        )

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

        Hooks receive ``policy_actions`` concatenated in agent order. If omitted,
        they receive an empty float32 vector for built-in action-independent
        signals. Power in kW does not replace policy commands.
        A custom hook that depends on actions requires the policy commands:
        clipping prevents reconstruction of the original commands.
        """

        actions = (
            jnp.empty((0,), dtype=jnp.float32)
            if policy_actions is None
            else self._flat_agent_actions(policy_actions)
        )
        transition = self.step_env(
            key,
            state,
            actions,
            next_episode_step,
            requested_power_kW=requested_power_kW,
        )
        transition, time_step = self._complete_transition(state, transition)
        return transition.next_state, self._agent_time_step(time_step)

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

        actions = (
            jnp.empty((0,), dtype=jnp.float32)
            if policy_actions is None
            else self._flat_agent_actions(policy_actions)
        )
        transition = self.step_env(
            key,
            state,
            actions,
            next_episode_step,
            requested_power_kW=requested_power_kW,
        )
        transition, time_step = self._complete_transition(state, transition)
        network_solver_converged = (
            transition.telemetry_context.power_flow_output.status.converged
        )
        return (
            transition.next_state,
            self._agent_time_step(time_step),
            network_solver_converged,
        )

    # Optional telemetry
    def telemetry_schema(self) -> tuple[TelemetryField, ...]:
        """Describe physical and learning signals for grid diagnostics."""
        return grid_telemetry_schema(self)

    def _network_telemetry_schema(self) -> tuple[TelemetryField, ...]:
        """Return network-specific diagnostics beyond the shared grid state."""
        return ()

    def network_telemetry(self, power_flow_output: PowerFlowOutput) -> dict[str, chex.Array]:
        """Return measurements specific to this network without a new solve."""
        return {}

    def telemetry(
        self,
        transition: CoreTransition,
    ) -> dict[str, chex.Array]:
        """Build telemetry from the already-computed grid transition."""
        return grid_telemetry(self, transition)


__all__ = ("GridEnv", "State")
