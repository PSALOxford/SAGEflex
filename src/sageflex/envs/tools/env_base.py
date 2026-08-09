"""Validated execution and protocol tools for SAGEflex environments."""

from __future__ import annotations

from functools import partial
from typing import Any

import chex
from flax.core import FrozenDict, freeze
import jax
import jax.numpy as jnp
import numpy as np

from ...data.profile_schema import (
    ProfileRequirement,
    ProfileSchema,
    ResolvedProfilePlan,
)
from .builder import EnvironmentBuilder
from ..device_catalog import DeviceSpec
from .layout import DeviceBatchPlan
from .logic import (
    AccountingOutput,
    CoreTransition,
    DEFAULT_ENV_LOGIC,
    NetworkOutput,
    NetworkStateUpdate,
    TelemetryField,
)
from ..networks.api import NetworkBlock, NetworkStep, SolverStatus
from ..types import (
    AgentStepMetrics,
    ArraySpec,
    ConstraintValues,
    DeviceStep,
    EnvState,
    EpisodeStep,
    ProfileValues,
    StepBuffers,
    StepCosts,
    TimeStep,
    array_spec,
    tree_specs,
)


def gather_profile_values(
    episode_step: EpisodeStep,
    profile_plan: ResolvedProfilePlan,
) -> ProfileValues:
    """Gather compact source rows into exact-size immutable profile leaves.

    Input leaves are ``float32 (P_group,)``. Output leaves are
    ``float32 (N_target,)`` in the target order fixed by ``profile_plan``.
    No signal is expanded to the global physical-device axis ``(D,)``.
    """
    expected_groups = {group.group for group in profile_plan.groups}
    if set(episode_step) != expected_groups:
        raise ValueError(
            "EpisodeStep profile groups must match the resolved plan exactly; "
            f"expected {tuple(sorted(expected_groups))}, received "
            f"{tuple(sorted(episode_step))}."
        )
    groups: dict[str, FrozenDict[str, chex.Array]] = {}
    for group in profile_plan.groups:
        group_values = episode_step[group.group]
        expected_signals = set(group.signal_names)
        if set(group_values) != expected_signals:
            raise ValueError(
                f"EpisodeStep group {group.group!r} signals must match the "
                f"resolved schema exactly; expected "
                f"{tuple(sorted(expected_signals))}, received "
                f"{tuple(sorted(group_values))}."
            )
        source_rows = jnp.asarray(group.source_rows, dtype=jnp.int32)
        scales = jnp.asarray(group.scales, dtype=jnp.float32)
        expected_source_shape = (len(group.source_ids),)
        signal_values: dict[str, chex.Array] = {}
        for signal_name in group.signal_names:
            raw_values = group_values[signal_name]
            dtype = getattr(raw_values, "dtype", None)
            shape = getattr(raw_values, "shape", None)
            if dtype != jnp.float32 or shape != expected_source_shape:
                raise ValueError(
                    f"{group.group}.{signal_name} must be float32 with shape "
                    f"{expected_source_shape}; received {dtype} {shape}."
                )
            source_values = jnp.asarray(raw_values)
            signal_values[signal_name] = (
                source_values[source_rows] * scales
            ).astype(jnp.float32)
        groups[group.group] = freeze(signal_values)
    return freeze(groups)


class SAGEflexBase(EnvironmentBuilder):
    """Validated fixed-shape execution tools for researcher-facing environments."""

    State = None
    agent_spec = None
    device_specs = None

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

    # Research-facing problem definition. Concrete environments define these
    # methods; the base only supplies validated numerical helpers.
    def build_network(
        self,
        *,
        network_name: str,
        network_seed: int,
        hours: int,
        dt: float,
        env_params: Any,
        network: NetworkBlock | None,
    ) -> None:
        """Build, install, and validate the problem's physical network."""
        raise NotImplementedError(
            "A concrete SAGEflexBase subclass must implement "
            "build_network()."
        )

    def define_action_spaces(self) -> dict[str, Any]:
        """Declare the policy-facing action space for every agent."""
        raise NotImplementedError(
            "A concrete SAGEflexBase subclass must implement "
            "define_action_spaces()."
        )

    def apply_actions(
        self,
        actions: dict[str, chex.Array],
    ) -> jnp.ndarray:
        """Map policy actions to the flat physical action-component vector."""
        raise NotImplementedError(
            "A concrete SAGEflexBase subclass must implement apply_actions()."
        )

    def observe(
        self,
        state: EnvState,
        network_observation: chex.Array,
    ) -> dict[str, chex.Array]:
        """Return the local observation seen by each agent."""
        raise NotImplementedError(
            "A concrete SAGEflexBase subclass must implement observe()."
        )

    def costs(
        self,
        previous_state: EnvState,
        actions: dict[str, chex.Array],
        device_step: DeviceStep,
        agent_metrics: AgentStepMetrics,
        network_output: NetworkOutput,
        next_state: EnvState,
    ) -> StepCosts:
        """Return normalized and physical costs for one transition."""
        raise NotImplementedError(
            "A concrete SAGEflexBase subclass must implement costs()."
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
        """Return named constraint values for one transition."""
        raise NotImplementedError(
            "A concrete SAGEflexBase subclass must implement constraints()."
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
        """Return one scalar reward for every configured agent."""
        raise NotImplementedError(
            "A concrete SAGEflexBase subclass must implement rewards()."
        )

    def transition(
        self,
        key: chex.PRNGKey,
        state: EnvState,
        actions: dict[str, chex.Array],
        next_episode_step: EpisodeStep,
    ) -> CoreTransition:
        """Advance the problem by one action without applying the horizon."""
        raise NotImplementedError(
            "A concrete SAGEflexBase subclass must implement transition()."
        )

    def interpret_network_step(
        self,
        network_step: NetworkStep,
    ) -> NetworkOutput:
        """Interpret one solved network step for the RL problem."""
        raise NotImplementedError(
            "A concrete SAGEflexBase subclass must implement "
            "interpret_network_step()."
        )

    def initial_user_state(
        self,
        key: chex.PRNGKey,
        state: EnvState,
    ) -> Any:
        """Create optional fixed-structure research state at reset."""
        del key, state
        raise NotImplementedError(
            "A concrete SAGEflexBase subclass must implement "
            "initial_user_state()."
        )

    def update_user_state(
        self,
        key: chex.PRNGKey,
        previous_state: EnvState,
        actions: dict[str, chex.Array],
        provisional_next_state: EnvState,
    ) -> Any:
        """Advance optional research state within the transition."""
        del key, previous_state, actions, provisional_next_state
        raise NotImplementedError(
            "A concrete SAGEflexBase subclass must implement "
            "update_user_state()."
        )

    def termination(
        self,
        previous_state: EnvState,
        next_state: EnvState,
        accounting: AccountingOutput,
    ) -> chex.Array:
        """Return task termination; the base retains horizon truncation."""
        del previous_state, next_state, accounting
        raise NotImplementedError(
            "A concrete SAGEflexBase subclass must implement termination()."
        )

    def telemetry_schema(self) -> tuple[TelemetryField, ...]:
        """Declare optional diagnostics kept outside the RL timestep."""
        raise NotImplementedError(
            "A concrete SAGEflexBase subclass must implement telemetry_schema()."
        )

    def telemetry(self, transition: CoreTransition) -> dict[str, chex.Array]:
        """Materialise optional diagnostics for an explicit telemetry step."""
        del transition
        raise NotImplementedError(
            "A concrete SAGEflexBase subclass must implement telemetry()."
        )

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
    ) -> EnvState:
        """Build the fixed-shape state carried by reset and transition."""
        del (
            t,
            soc,
            indoor_temp,
            gen_p_prev,
            profile_values,
            substation_power,
            v_min_A,
            v_max_A,
            v_min_B,
            v_max_B,
            v_min_C,
            v_max_C,
            max_line_loading,
            user_state,
            network_state,
        )
        raise NotImplementedError(
            "A concrete SAGEflexBase subclass must implement build_state()."
        )

    # Network execution consumes already aggregated float32 meter injections.
    def _network_device_indices(self) -> chex.Array:
        """Expand the network's int32 ``(A,)`` meter map to device order."""
        meter_to_bus = self.network.meter_to_bus
        dtype, shape = self._array_metadata(
            meter_to_bus, "NetworkBlock.meter_to_bus"
        )
        if (
            dtype != jnp.int32
            or shape != (self.num_agents,)
        ):
            raise ValueError(
                "NetworkBlock.meter_to_bus must be int32 with shape "
                f"{(self.num_agents,)}, got {dtype} {shape}."
            )
        return meter_to_bus[self.device_to_agent]

    def _step_network(
        self,
        state: EnvState,
        device_step: DeviceStep,
        agent_metrics: AgentStepMetrics,
    ) -> NetworkOutput:
        """Run one typed network and the concrete environment interpreter."""
        meter_q_kVAr = self.mapping.sum_device_values_to_agents(
            self.device_q_over_p * device_step.buffers.net_load_contribs
        ).astype(jnp.float32)
        network_step = self.network.step(
            state.network_state,
            agent_metrics.net_load.astype(jnp.float32),
            meter_q_kVAr,
            state.profile_values,
        )
        self._validate_physical_network_step(state.network_state, network_step)
        output_domain_valid = jnp.logical_and(
            jnp.abs(network_step.substation_p_kW)
            <= self.network_numeric_bounds.substation_p_abs_kW,
            jnp.abs(network_step.substation_q_kVAr)
            <= self.network_numeric_bounds.substation_q_abs_kVAr,
        )
        network_step = network_step.replace(
            status=network_step.status.replace(
                converged=jnp.logical_and(
                    network_step.status.converged,
                    output_domain_valid,
                )
            )
        )
        if self.env_logic.network is not DEFAULT_ENV_LOGIC.network:
            return self.env_logic.network(self, network_step)
        return self.interpret_network_step(network_step)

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

    def _build_agent_obs(
        self,
        controllable_obs: chex.Array,
    ) -> tuple[chex.Array, ...]:
        """Group float32 ``(C, F)`` rows into one flat vector per agent."""
        observations: list[chex.Array] = []
        start = 0
        for device_count in self.agent_controllable_device_counts:
            end = start + device_count
            observations.append(jnp.reshape(controllable_obs[start:end], (-1,)))
            start = end
        return tuple(observations)

    def _agent_actions_to_control_components(
        self,
        actions: dict[str, chex.Array],
    ) -> jnp.ndarray:
        """Map public agent actions to the flat physical component layout."""
        if set(actions) != set(self.agents):
            raise ValueError(
                "Actions must have exactly the configured agent keys; "
                f"received {tuple(actions)}."
            )
        for agent, spec in self.action_spec().items():
            action = actions[agent]
            dtype = getattr(action, "dtype", None)
            shape = getattr(action, "shape", None)
            if dtype != spec.dtype or shape != spec.shape:
                raise ValueError(
                    f"Action for {agent!r} must have dtype {spec.dtype} and "
                    f"shape {spec.shape}; received {dtype} {shape}."
                )
        if self.env_logic.map_actions is DEFAULT_ENV_LOGIC.map_actions:
            action_components = self.apply_actions(actions)
        else:
            action_components = self.env_logic.map_actions(self, actions)
        expected_shape = (self.num_action_components,)
        if (
            action_components.shape != expected_shape
            or action_components.dtype != jnp.float32
        ):
            raise ValueError(
                "apply_actions() must return float32 with shape "
                f"{expected_shape}; received {action_components.dtype} "
                f"{action_components.shape}."
            )
        return action_components

    @staticmethod
    def _batch_profile_values(
        state: EnvState,
        plan: DeviceBatchPlan,
    ) -> FrozenDict[str, chex.Array]:
        """Return this batch's named ``float32 (N_batch,)`` profile leaves."""
        schema = plan.spec.profile_schema
        if schema is None:
            return freeze({})
        group_values = state.profile_values[schema.group]
        rows = plan.profile_target_rows
        return freeze(
            {
                signal.name: group_values[signal.name][rows]
                for signal in schema.signals
            }
        )

    @staticmethod
    def _require_float32_batch(
        values: chex.Array,
        value_name: str,
        batch_size: int,
    ) -> chex.Array:
        """Require one exact scalar-per-device result without coercion."""
        expected_shape = (batch_size,)
        dtype = getattr(values, "dtype", None)
        shape = getattr(values, "shape", None)
        if dtype != jnp.float32 or shape != expected_shape:
            raise ValueError(
                f"{value_name} must be float32 with shape {expected_shape}; "
                f"received {dtype} {shape}."
            )
        return values

    # Device execution uses static plans; no per-step type discovery occurs.
    def _run_non_controllable_blocks(self, state: EnvState) -> StepBuffers:
        """Run every passive plan and initialize float32 ``(D, ...)`` buffers."""
        net_load = jnp.zeros((self.num_devices,), dtype=jnp.float32)
        if self.passive_device_batch_plans:
            passive_indices = jnp.concatenate(
                [plan.device_indices for plan in self.passive_device_batch_plans]
            )
            passive_values = jnp.concatenate(
                [
                    self._require_float32_batch(
                        plan.spec.block_cls.step_batch(
                            plan.batched_blocks,
                            state,
                            plan.device_indices,
                            self._batch_profile_values(state, plan),
                        ),
                        f"{plan.spec.type_name}.step_batch result",
                        int(plan.device_indices.shape[0]),
                    )
                    for plan in self.passive_device_batch_plans
                ]
            )
            net_load = net_load.at[passive_indices].set(passive_values)

        constraint_shape = (self.num_devices, self.num_agent_constraints)
        missing_margin = jnp.full(
            constraint_shape,
            -jnp.inf,
            dtype=jnp.float32,
        )
        return StepBuffers(
            net_load_contribs=net_load,
            actual_power=jnp.zeros((self.num_devices,), dtype=jnp.float32),
            local_raw_cost=jnp.zeros((self.num_devices,), dtype=jnp.float32),
            raw_constraints=jnp.zeros(constraint_shape, dtype=jnp.float32),
            normalised_constraints=jnp.zeros(
                constraint_shape, dtype=jnp.float32
            ),
            raw_constraint_margins=missing_margin,
            normalised_constraint_margins=missing_margin,
        )

    def _constraint_rows(
        self,
        spec: DeviceSpec,
        result: Any,
        batch_size: int,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Pack violations and signed margins into float32 ``(N_batch, K)``."""
        fields = {constraint.name: constraint for constraint in spec.constraints}
        zero = jnp.zeros((batch_size,), dtype=jnp.float32)
        missing = jnp.full((batch_size,), -jnp.inf, dtype=jnp.float32)
        raw_columns: list[jnp.ndarray] = []
        normalised_columns: list[jnp.ndarray] = []
        raw_margin_columns: list[jnp.ndarray] = []
        normalised_margin_columns: list[jnp.ndarray] = []
        for constraint in self.agent_constraint_specs:
            binding = fields.get(constraint.name)
            if binding is None:
                raw_columns.append(zero)
                normalised_columns.append(zero)
                raw_margin_columns.append(missing)
                normalised_margin_columns.append(missing)
            else:
                raw_margin = self._require_float32_batch(
                    getattr(result, binding.raw_margin_result_field),
                    (
                        f"{spec.type_name}."
                        f"{binding.raw_margin_result_field}"
                    ),
                    batch_size,
                )
                normalised_margin = self._require_float32_batch(
                    getattr(
                        result,
                        binding.normalised_margin_result_field,
                    ),
                    (
                        f"{spec.type_name}."
                        f"{binding.normalised_margin_result_field}"
                    ),
                    batch_size,
                )
                # Violation is defined once, before owner aggregation, so slack
                # from another device can never cancel an active violation.
                raw_columns.append(jax.nn.relu(raw_margin))
                normalised_columns.append(jax.nn.relu(normalised_margin))
                raw_margin_columns.append(raw_margin)
                normalised_margin_columns.append(normalised_margin)
        if not raw_columns:
            empty = jnp.empty((batch_size, 0), dtype=jnp.float32)
            return empty, empty, empty, empty
        return (
            jnp.stack(raw_columns, axis=1),
            jnp.stack(normalised_columns, axis=1),
            jnp.stack(raw_margin_columns, axis=1),
            jnp.stack(normalised_margin_columns, axis=1),
        )

    def _run_controllable_blocks(
        self,
        state: EnvState,
        action_components: jnp.ndarray,
        buffers: StepBuffers,
    ) -> DeviceStep:
        """Run static typed batches; every block reads the same current state."""
        state_updates = {
            field: jnp.asarray(getattr(state, field), dtype=jnp.float32)
            for field in self.physical_state_fields
        }
        result_indices: list[jnp.ndarray] = []
        net_loads: list[jnp.ndarray] = []
        raw_costs: list[jnp.ndarray] = []
        actual_power: list[jnp.ndarray] = []
        raw_constraints: list[jnp.ndarray] = []
        normalised_constraints: list[jnp.ndarray] = []
        raw_constraint_margins: list[jnp.ndarray] = []
        normalised_constraint_margins: list[jnp.ndarray] = []

        for plan in self.controllable_device_batch_plans:
            batch_size = int(plan.device_indices.shape[0])
            result = jax.vmap(
                plan.spec.block_cls.step,
                in_axes=(0, None, 0, 0, 0),
            )(
                plan.batched_blocks,
                state,
                action_components[plan.action_positions],
                plan.device_indices,
                self._batch_profile_values(state, plan),
            )
            state_field = plan.spec.state_field
            if state_field is None:
                raise ValueError(
                    f"Controllable device {plan.spec.type_name!r} has no state field."
                )
            # Accumulate variant writes into the existing next-state array while
            # keeping all physics reads on the original synchronous state.
            state_updates[state_field] = state_updates[state_field].at[
                plan.device_indices
            ].set(
                self._require_float32_batch(
                    result.next_phys_state,
                    f"{plan.spec.type_name}.next_phys_state",
                    batch_size,
                )
            )
            (
                raw_rows,
                normalised_rows,
                raw_margin_rows,
                normalised_margin_rows,
            ) = self._constraint_rows(
                plan.spec,
                result,
                batch_size,
            )
            result_indices.append(plan.device_indices)
            net_loads.append(
                self._require_float32_batch(
                    result.net_load_contrib,
                    f"{plan.spec.type_name}.net_load_contrib",
                    batch_size,
                )
            )
            raw_costs.append(
                self._require_float32_batch(
                    result.raw_cost,
                    f"{plan.spec.type_name}.raw_cost",
                    batch_size,
                )
            )
            actual_power.append(
                self._require_float32_batch(
                    result.actual_power,
                    f"{plan.spec.type_name}.actual_power",
                    batch_size,
                )
            )
            raw_constraints.append(raw_rows)
            normalised_constraints.append(normalised_rows)
            raw_constraint_margins.append(raw_margin_rows)
            normalised_constraint_margins.append(normalised_margin_rows)

        indices = jnp.concatenate(result_indices)
        return DeviceStep(
            state_updates=state_updates,
            buffers=StepBuffers(
                net_load_contribs=buffers.net_load_contribs.at[indices].set(
                    jnp.concatenate(net_loads)
                ),
                actual_power=buffers.actual_power.at[indices].set(
                    jnp.concatenate(actual_power)
                ),
                local_raw_cost=buffers.local_raw_cost.at[indices].set(
                    jnp.concatenate(raw_costs)
                ),
                raw_constraints=buffers.raw_constraints.at[indices].set(
                    jnp.concatenate(raw_constraints, axis=0)
                ),
                normalised_constraints=buffers.normalised_constraints.at[
                    indices
                ].set(jnp.concatenate(normalised_constraints, axis=0)),
                raw_constraint_margins=buffers.raw_constraint_margins.at[
                    indices
                ].set(jnp.concatenate(raw_constraint_margins, axis=0)),
                normalised_constraint_margins=(
                    buffers.normalised_constraint_margins.at[indices].set(
                        jnp.concatenate(
                            normalised_constraint_margins,
                            axis=0,
                        )
                    )
                ),
            ),
        )

    def _step_devices(
        self,
        state: EnvState,
        actions: dict[str, chex.Array],
    ) -> DeviceStep:
        """Execute passive then controllable batches in catalog protocol order."""
        buffers = self._run_non_controllable_blocks(state)
        action_components = self._agent_actions_to_control_components(actions)
        return self._run_controllable_blocks(state, action_components, buffers)

    def _agent_constraint_infos(
        self,
        metrics: AgentStepMetrics,
    ) -> tuple[dict[str, jnp.ndarray], dict[str, jnp.ndarray]]:
        """Build trainer keys directly from the static constraint catalog."""
        normalised = {
            constraint.name: metrics.normalised_constraints[:, constraint_idx]
            for constraint_idx, constraint in enumerate(
                self.agent_constraint_specs
            )
        }
        original = {
            constraint.raw_name: metrics.raw_constraints[:, constraint_idx]
            for constraint_idx, constraint in enumerate(
                self.agent_constraint_specs
            )
        }
        return normalised, original

    def _agent_margin_infos(
        self,
        metrics: AgentStepMetrics,
    ) -> tuple[
        dict[str, jnp.ndarray],
        dict[str, jnp.ndarray],
        dict[str, jnp.ndarray],
    ]:
        """Expose owner-wise margins and their static applicability mask."""
        normalised = {
            constraint.name: metrics.normalised_constraint_margins[
                :, constraint_idx
            ]
            for constraint_idx, constraint in enumerate(
                self.agent_constraint_specs
            )
        }
        original = {
            constraint.raw_name: metrics.raw_constraint_margins[
                :, constraint_idx
            ]
            for constraint_idx, constraint in enumerate(
                self.agent_constraint_specs
            )
        }
        applicability = {
            constraint.name: metrics.constraint_applicability[:, constraint_idx]
            for constraint_idx, constraint in enumerate(
                self.agent_constraint_specs
            )
        }
        return normalised, original, applicability

    # Structural checks execute while tracing and reject malformed custom logic.
    @staticmethod
    def _array_metadata(
        value: Any,
        name: str,
    ) -> tuple[Any, tuple[int, ...]]:
        """Inspect an existing array without converting host values."""
        dtype = getattr(value, "dtype", None)
        shape = getattr(value, "shape", None)
        if dtype is None or shape is None:
            raise TypeError(
                f"{name} must be an array with explicit dtype and shape."
            )
        try:
            exact_shape = tuple(shape)
        except TypeError as error:
            raise TypeError(f"{name}.shape must be a tuple-like value.") from error
        return dtype, exact_shape

    @staticmethod
    def _tree_signature(tree: Any, name: str) -> tuple[Any, tuple[tuple, ...]]:
        """Return the exact PyTree, shape, and dtype signature used by JAX scans."""
        leaves, tree_def = jax.tree_util.tree_flatten(tree)
        signature: list[tuple[tuple[int, ...], str]] = []
        for leaf_idx, leaf in enumerate(leaves):
            dtype, shape = SAGEflexBase._array_metadata(
                leaf, f"{name} leaf {leaf_idx}"
            )
            signature.append((shape, str(dtype)))
        return tree_def, tuple(signature)

    def _validate_user_state_update(
        self,
        previous_user_state: Any,
        next_user_state: Any,
    ) -> None:
        """Require user state to remain an exact-shape, exact-dtype JAX PyTree."""
        previous_signature = self._tree_signature(
            previous_user_state, "previous user_state"
        )
        next_signature = self._tree_signature(next_user_state, "next user_state")
        if previous_signature != next_signature:
            raise ValueError(
                "update_user_state() changed the user_state "
                "PyTree, shape, or dtype. JAX scan carry structure must be fixed; "
                f"previous={previous_signature}, next={next_signature}."
            )

    @staticmethod
    def _require_float32_shape(
        value: chex.Array,
        name: str,
        shape: tuple[int, ...],
    ) -> None:
        dtype, received_shape = SAGEflexBase._array_metadata(value, name)
        if dtype != jnp.float32 or received_shape != shape:
            raise ValueError(
                f"{name} must have dtype float32 and shape {shape}; received "
                f"{dtype} {received_shape}."
            )

    @staticmethod
    def _require_bool_shape(
        value: chex.Array,
        name: str,
        shape: tuple[int, ...],
    ) -> None:
        dtype, received_shape = SAGEflexBase._array_metadata(value, name)
        if dtype != jnp.bool_ or received_shape != shape:
            raise ValueError(
                f"{name} must have dtype bool and shape {shape}; received "
                f"{dtype} {received_shape}."
            )

    @staticmethod
    def _require_int32_shape(
        value: chex.Array,
        name: str,
        shape: tuple[int, ...],
    ) -> None:
        dtype, received_shape = SAGEflexBase._array_metadata(value, name)
        if dtype != jnp.int32 or received_shape != shape:
            raise ValueError(
                f"{name} must have dtype int32 and shape {shape}; received "
                f"{dtype} {received_shape}."
            )

    def _validate_accounting(self, accounting: AccountingOutput) -> None:
        """Validate the fixed trainer-facing cost and constraint schema."""
        if not isinstance(accounting, AccountingOutput):
            raise TypeError(
                "A legacy accounting callback must return AccountingOutput."
            )
        agent_shape = (self.num_agents,)
        self._require_float32_shape(accounting.rewards, "rewards", agent_shape)
        self._require_float32_shape(
            accounting.normalised_agent_costs,
            "normalised_agent_costs",
            agent_shape,
        )
        self._require_float32_shape(
            accounting.raw_agent_costs, "raw_agent_costs", agent_shape
        )

        expected_agent_keys = set(self.agent_constraint_names)
        expected_raw_agent_keys = {
            constraint.raw_name for constraint in self.agent_constraint_specs
        }
        if set(accounting.normalised_agent_constraints) != expected_agent_keys:
            raise ValueError(
                "normalised_agent_constraints must match "
                f"{tuple(self.agent_constraint_names)} exactly."
            )
        if set(accounting.raw_agent_constraints) != expected_raw_agent_keys:
            raise ValueError(
                "raw_agent_constraints must match "
                f"{tuple(sorted(expected_raw_agent_keys))} exactly."
            )
        for name, value in accounting.normalised_agent_constraints.items():
            self._require_float32_shape(value, name, agent_shape)
        for name, value in accounting.raw_agent_constraints.items():
            self._require_float32_shape(value, name, agent_shape)

        expected_global_keys = set(self.global_constraint_names)
        expected_raw_global_keys = set(
            self.global_constraint_original_names.values()
        )
        if set(accounting.normalised_global_constraints) != expected_global_keys:
            raise ValueError(
                "normalised_global_constraints must match "
                f"{tuple(self.global_constraint_names)} exactly."
            )
        if set(accounting.raw_global_constraints) != expected_raw_global_keys:
            raise ValueError(
                "raw_global_constraints must match "
                f"{tuple(sorted(expected_raw_global_keys))} exactly."
            )
        self._require_float32_shape(
            accounting.normalised_global_cost_extra,
            "normalised_global_cost_extra",
            (),
        )
        self._require_float32_shape(
            accounting.raw_global_cost_extra, "raw_global_cost_extra", ()
        )
        for name, value in accounting.normalised_global_constraints.items():
            self._require_float32_shape(value, name, ())
        for name, value in accounting.raw_global_constraints.items():
            self._require_float32_shape(value, name, ())
        self._require_bool_shape(
            accounting.network_converged, "network_converged", ()
        )

    def _validate_physical_network_step(
        self,
        previous_network_state: Any,
        network_step: NetworkStep,
    ) -> None:
        """Validate the common numerical result before task interpretation."""
        if not isinstance(network_step, NetworkStep):
            raise TypeError("NetworkBlock.step() must return NetworkStep.")
        if not isinstance(network_step.status, SolverStatus):
            raise TypeError("NetworkStep.status must be SolverStatus.")
        if self._tree_signature(
            previous_network_state, "previous network state"
        ) != self._tree_signature(network_step.state, "next network state"):
            raise ValueError(
                "NetworkBlock.step() changed its state PyTree, shape, or dtype."
            )
        self._require_float32_shape(
            network_step.substation_p_kW, "substation_p_kW", ()
        )
        self._require_float32_shape(
            network_step.substation_q_kVAr, "substation_q_kVAr", ()
        )
        self._require_bool_shape(
            network_step.status.converged, "solver converged", ()
        )
        self._require_float32_shape(
            network_step.status.residual, "solver residual", ()
        )
        self._require_int32_shape(
            network_step.status.iterations, "solver iterations", ()
        )
        self._tree_signature(network_step.measurements, "network measurements")

    def _validate_network_output(self, network_output: NetworkOutput) -> None:
        """Validate the network shell's fixed state and constraint boundary."""
        if not isinstance(network_output, NetworkOutput):
            raise TypeError(
                "interpret_network_step() must return NetworkOutput."
            )
        for field_name in NetworkStateUpdate._fields:
            self._require_float32_shape(
                getattr(network_output.state_update, field_name),
                f"network state {field_name}",
                (),
            )
        self._require_float32_shape(
            network_output.voltage_observation,
            "network voltage_observation",
            (self.num_devices,),
        )
        if set(network_output.normalised_constraints) != set(
            self.global_constraint_names
        ):
            raise ValueError(
                "Network normalised constraints must match "
                f"{tuple(self.global_constraint_names)} exactly."
            )
        expected_raw_names = set(self.global_constraint_original_names.values())
        if set(network_output.raw_constraints) != expected_raw_names:
            raise ValueError(
                "Network raw constraints must match "
                f"{tuple(sorted(expected_raw_names))} exactly."
            )
        if set(network_output.normalised_constraint_margins) != set(
            self.global_constraint_names
        ):
            raise ValueError(
                "Network normalised constraint margins must match "
                f"{tuple(self.global_constraint_names)} exactly."
            )
        if set(network_output.raw_constraint_margins) != expected_raw_names:
            raise ValueError(
                "Network raw constraint margins must match "
                f"{tuple(sorted(expected_raw_names))} exactly."
            )
        if set(network_output.constraint_applicability) != set(
            self.global_constraint_names
        ):
            raise ValueError(
                "Network constraint applicability must match "
                f"{tuple(self.global_constraint_names)} exactly."
            )
        for name, value in network_output.normalised_constraints.items():
            self._require_float32_shape(value, name, ())
        for name, value in network_output.raw_constraints.items():
            self._require_float32_shape(value, name, ())
        for name, value in network_output.normalised_constraint_margins.items():
            self._require_float32_shape(value, name, ())
        for name, value in network_output.raw_constraint_margins.items():
            self._require_float32_shape(value, name, ())
        for name, value in network_output.constraint_applicability.items():
            self._require_bool_shape(value, name, ())

    def _validate_observations(
        self,
        observations: dict[str, chex.Array],
    ) -> None:
        """Validate the policy-facing observation boundary before compilation."""
        if set(observations) != set(self.agents):
            raise ValueError(
                "Observations must have exactly the configured agent keys; "
                f"received {tuple(observations)}."
            )
        for agent, observation in observations.items():
            dtype, shape = self._array_metadata(
                observation, f"observation[{agent!r}]"
            )
            if dtype != jnp.float32 or len(shape) != 1:
                raise ValueError(
                    f"Observation for {agent!r} must be a rank-one float32 "
                    f"array; received {dtype} {shape}."
                )

    def _validate_transition(
        self,
        previous_state: EnvState,
        transition: CoreTransition,
    ) -> None:
        """Validate the boundary returned by statically selected logic."""
        if not isinstance(transition, CoreTransition):
            raise TypeError("transition() must return CoreTransition.")
        previous_state_signature = self._tree_signature(
            previous_state, "previous state"
        )
        next_state_signature = self._tree_signature(
            transition.next_state, "next state"
        )
        if previous_state_signature != next_state_signature:
            raise ValueError(
                "transition() changed the State PyTree, "
                "shape, or dtype."
            )
        self._validate_observations(transition.observations)

        if set(transition.rewards) != set(self.agents):
            raise ValueError(
                "Rewards must have exactly the configured agent keys."
            )
        for agent, reward in transition.rewards.items():
            self._require_float32_shape(reward, f"reward[{agent!r}]", ())

        self._validate_costs(transition.costs)
        self._validate_constraints(transition.constraints)
        self._require_bool_shape(transition.terminated, "terminated", ())
        self._tree_signature(
            transition.telemetry_context, "telemetry_context"
        )

    def _validate_costs(self, costs: StepCosts) -> None:
        """Require the fixed float32 cost shapes consumed by learners."""
        if not isinstance(costs, StepCosts):
            raise TypeError("CoreTransition.costs must be StepCosts.")
        agent_shape = (self.num_agents,)
        self._require_float32_shape(
            costs.normalised_agent, "normalised_agent costs", agent_shape
        )
        self._require_float32_shape(
            costs.original_agent, "original_agent costs", agent_shape
        )
        self._require_float32_shape(
            costs.normalised_global_extra,
            "normalised_global_extra cost",
            (),
        )
        self._require_float32_shape(
            costs.original_global_extra, "original_global_extra cost", ()
        )

    def _validate_constraints(self, values: ConstraintValues) -> None:
        """Require exact names, dtypes, and axes for every constraint field."""
        if not isinstance(values, ConstraintValues):
            raise TypeError(
                "CoreTransition.constraints must be ConstraintValues."
            )
        normalised_agent_names = set(self.agent_constraint_names)
        raw_agent_names = {
            constraint.raw_name for constraint in self.agent_constraint_specs
        }
        normalised_global_names = set(self.global_constraint_names)
        raw_global_names = set(self.global_constraint_original_names.values())
        expected_names = (
            (values.normalised_agent_violations, normalised_agent_names),
            (values.raw_agent_violations, raw_agent_names),
            (values.normalised_global_violations, normalised_global_names),
            (values.raw_global_violations, raw_global_names),
            (values.normalised_agent_margins, normalised_agent_names),
            (values.raw_agent_margins, raw_agent_names),
            (values.normalised_global_margins, normalised_global_names),
            (values.raw_global_margins, raw_global_names),
            (values.agent_applicability, normalised_agent_names),
            (values.global_applicability, normalised_global_names),
        )
        for mapping, names in expected_names:
            if set(mapping) != names:
                raise ValueError(
                    "Constraint keys do not match the configured static schema; "
                    f"expected {tuple(sorted(names))}, received "
                    f"{tuple(sorted(mapping))}."
                )

        agent_shape = (self.num_agents,)
        agent_float_fields = (
            values.normalised_agent_violations,
            values.raw_agent_violations,
            values.normalised_agent_margins,
            values.raw_agent_margins,
        )
        global_float_fields = (
            values.normalised_global_violations,
            values.raw_global_violations,
            values.normalised_global_margins,
            values.raw_global_margins,
        )
        for field in agent_float_fields:
            for name, value in field.items():
                self._require_float32_shape(value, name, agent_shape)
        for field in global_float_fields:
            for name, value in field.items():
                self._require_float32_shape(value, name, ())
        for name, value in values.agent_applicability.items():
            self._require_bool_shape(value, name, agent_shape)
        for name, value in values.global_applicability.items():
            self._require_bool_shape(value, name, ())

    def _global_observation(
        self, observations: dict[str, chex.Array]
    ) -> jnp.ndarray:
        """Concatenate local observations once in configured agent order."""
        return jnp.concatenate(
            tuple(observations[agent] for agent in self.agents), axis=0
        )

    def _validate_time_step(self, time_step: TimeStep) -> None:
        """Validate the complete public reset/step output contract."""
        if not isinstance(time_step, TimeStep):
            raise TypeError("reset/step output must be TimeStep.")
        self._validate_observations(time_step.observations)
        global_observation = time_step.global_observation
        dtype, shape = self._array_metadata(
            global_observation, "global_observation"
        )
        expected_size = sum(
            time_step.observations[agent].shape[0] for agent in self.agents
        )
        if (
            dtype != jnp.float32
            or shape != (expected_size,)
        ):
            raise ValueError(
                "global_observation must be one concatenated float32 vector "
                f"with shape ({expected_size},); received "
                f"{dtype} {shape}."
            )
        if set(time_step.rewards) != set(self.agents):
            raise ValueError("TimeStep rewards must match configured agents.")
        for agent, reward in time_step.rewards.items():
            self._require_float32_shape(reward, f"reward[{agent!r}]", ())
        for name in ("first", "terminated", "truncated"):
            self._require_bool_shape(getattr(time_step, name), name, ())
        self._require_float32_shape(time_step.discount, "discount", ())
        self._validate_costs(time_step.costs)
        self._validate_constraints(time_step.constraints)

    def _accounting_from_signals(
        self,
        rewards: dict[str, chex.Array],
        costs: StepCosts,
        constraints: ConstraintValues,
        network_output: NetworkOutput,
    ) -> AccountingOutput:
        """Adapt explicit signals to the legacy accounting callback boundary."""
        return AccountingOutput(
            rewards=jnp.stack([rewards[agent] for agent in self.agents]),
            normalised_agent_costs=costs.normalised_agent,
            raw_agent_costs=costs.original_agent,
            normalised_agent_constraints=(
                constraints.normalised_agent_violations
            ),
            raw_agent_constraints=constraints.raw_agent_violations,
            normalised_global_cost_extra=costs.normalised_global_extra,
            raw_global_cost_extra=costs.original_global_extra,
            normalised_global_constraints=(
                constraints.normalised_global_violations
            ),
            raw_global_constraints=constraints.raw_global_violations,
            network_converged=network_output.network_step.status.converged,
        )

    def standard_accounting(
        self,
        previous_state: EnvState,
        actions: dict[str, chex.Array],
        device_step: DeviceStep,
        agent_metrics: AgentStepMetrics,
        network_output: NetworkOutput,
        next_state: EnvState,
    ) -> AccountingOutput:
        """Build the legacy combined result from explicit signal methods."""
        costs = self.costs(
            previous_state,
            actions,
            device_step,
            agent_metrics,
            network_output,
            next_state,
        )
        constraints = self.constraints(
            previous_state,
            actions,
            device_step,
            agent_metrics,
            network_output,
            next_state,
        )
        rewards = self.rewards(
            previous_state,
            actions,
            device_step,
            agent_metrics,
            network_output,
            next_state,
            costs,
            constraints,
        )
        return self._accounting_from_signals(
            rewards,
            costs,
            constraints,
            network_output,
        )

    def _build_next_state(
        self,
        state: EnvState,
        device_step: DeviceStep,
        network_output: NetworkOutput,
        next_profile_values: ProfileValues,
    ) -> EnvState:
        """Build the common next state before updating the custom user subtree."""
        update = network_output.state_update
        state_updates = device_step.state_updates
        return self.build_state(
            t=state.t + 1,
            soc=state_updates["soc"],
            indoor_temp=state_updates["indoor_temp"],
            gen_p_prev=state_updates["gen_p_prev"],
            profile_values=next_profile_values,
            substation_power=update.substation_power,
            v_min_A=update.v_min_A,
            v_max_A=update.v_max_A,
            v_min_B=update.v_min_B,
            v_max_B=update.v_max_B,
            v_min_C=update.v_min_C,
            v_max_C=update.v_max_C,
            max_line_loading=update.max_line_loading,
            user_state=state.user_state,
            network_state=network_output.network_step.state,
        )

    def _build_constraint_values(
        self,
        accounting: AccountingOutput,
        agent_metrics: AgentStepMetrics,
        network_output: NetworkOutput,
    ) -> ConstraintValues:
        """Build the typed learner constraint payload for one transition."""
        (
            normalised_agent_margins,
            raw_agent_margins,
            agent_applicability,
        ) = self._agent_margin_infos(agent_metrics)
        return ConstraintValues(
            normalised_agent_violations=(
                accounting.normalised_agent_constraints
            ),
            raw_agent_violations=accounting.raw_agent_constraints,
            normalised_global_violations=(
                accounting.normalised_global_constraints
            ),
            raw_global_violations=accounting.raw_global_constraints,
            normalised_agent_margins=normalised_agent_margins,
            raw_agent_margins=raw_agent_margins,
            normalised_global_margins=(
                network_output.normalised_constraint_margins
            ),
            raw_global_margins=network_output.raw_constraint_margins,
            agent_applicability=agent_applicability,
            global_applicability=network_output.constraint_applicability,
        )

    def _zero_constraint_values(self) -> ConstraintValues:
        """Return reset-time zeros with the configured static constraint tree."""
        agent_zeros = jnp.zeros((self.num_agents,), dtype=jnp.float32)
        scalar_zero = jnp.asarray(0.0, dtype=jnp.float32)
        agent_false = jnp.zeros((self.num_agents,), dtype=jnp.bool_)
        scalar_false = jnp.asarray(False, dtype=jnp.bool_)
        normalised_agent = {
            name: agent_zeros for name in self.agent_constraint_names
        }
        raw_agent = {
            constraint.raw_name: agent_zeros
            for constraint in self.agent_constraint_specs
        }
        normalised_global = {
            name: scalar_zero for name in self.global_constraint_names
        }
        raw_global = {
            raw_name: scalar_zero
            for raw_name in self.global_constraint_original_names.values()
        }
        return ConstraintValues(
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

    def _finalize_transition(
        self,
        previous_state: EnvState,
        transition: CoreTransition,
    ) -> CoreTransition:
        """Apply core-owned time progression before validating public output."""
        if not isinstance(transition, CoreTransition):
            raise TypeError("transition() must return CoreTransition.")
        self._require_int32_shape(previous_state.t, "state.t", ())
        next_t = previous_state.t + jnp.asarray(1, dtype=jnp.int32)
        # Time is an environment-boundary value, not a custom logic output.
        transition = transition._replace(
            next_state=transition.next_state.replace(t=next_t)
        )
        self._validate_transition(previous_state, transition)
        return transition

    def _time_step_from_transition(
        self,
        previous_state: EnvState,
        transition: CoreTransition,
    ) -> TimeStep:
        """Apply the fixed episode boundary to one validated logic result."""
        completed_actions = previous_state.t + jnp.asarray(1, dtype=jnp.int32)
        truncated = jnp.asarray(
            completed_actions >= self.episode_length, dtype=jnp.bool_
        )
        ended = jnp.logical_or(transition.terminated, truncated)
        time_step = TimeStep(
            observations=transition.observations,
            global_observation=self._global_observation(
                transition.observations
            ),
            rewards=transition.rewards,
            first=jnp.asarray(False, dtype=jnp.bool_),
            terminated=transition.terminated,
            truncated=truncated,
            discount=jnp.where(ended, 0.0, 1.0).astype(jnp.float32),
            costs=transition.costs,
            constraints=transition.constraints,
        )
        self._validate_time_step(time_step)
        return time_step

    def _run_transition(
        self,
        key: chex.PRNGKey,
        state: EnvState,
        actions: dict[str, chex.Array],
        next_episode_step: EpisodeStep,
    ) -> CoreTransition:
        """Select direct or recorded transition logic before JAX tracing."""
        if self.env_logic.transition is not DEFAULT_ENV_LOGIC.transition:
            return self.env_logic.transition(
                self,
                key,
                state,
                actions,
                next_episode_step,
            )
        uses_recorded_callbacks = any(
            (
                self.env_logic.update_user_state
                is not DEFAULT_ENV_LOGIC.update_user_state,
                self.env_logic.accounting is not DEFAULT_ENV_LOGIC.accounting,
                self.env_logic.termination
                is not DEFAULT_ENV_LOGIC.termination,
            )
        )
        if uses_recorded_callbacks:
            from .grid_runtime import legacy_grid_transition

            return legacy_grid_transition(
                self,
                key,
                state,
                actions,
                next_episode_step,
            )
        return self.transition(key, state, actions, next_episode_step)

    def _selected_telemetry_schema(self) -> tuple[TelemetryField, ...]:
        if (
            self.env_logic.telemetry_schema
            is DEFAULT_ENV_LOGIC.telemetry_schema
        ):
            return self.telemetry_schema()
        return self.env_logic.telemetry_schema(self)

    def _selected_telemetry(
        self,
        transition: CoreTransition,
    ) -> dict[str, chex.Array]:
        if self.env_logic.telemetry is DEFAULT_ENV_LOGIC.telemetry:
            return self.telemetry(transition)
        return self.env_logic.telemetry(self, transition)

    @partial(jax.jit, static_argnums=(0,))
    def step(
        self,
        key: chex.PRNGKey,
        state: EnvState,
        actions: dict[str, chex.Array],
        next_episode_step: EpisodeStep,
    ) -> tuple[EnvState, TimeStep]:
        """Execute one transition without automatic reset or telemetry."""
        transition = self._run_transition(key, state, actions, next_episode_step)
        transition = self._finalize_transition(state, transition)
        return transition.next_state, self._time_step_from_transition(
            state, transition
        )

    @partial(jax.jit, static_argnums=(0,))
    def step_with_telemetry(
        self,
        key: chex.PRNGKey,
        state: EnvState,
        actions: dict[str, chex.Array],
        next_episode_step: EpisodeStep,
    ) -> tuple[EnvState, TimeStep, dict[str, chex.Array]]:
        """Execute one transition and materialise its declared telemetry once."""
        transition = self._run_transition(key, state, actions, next_episode_step)
        transition = self._finalize_transition(state, transition)
        telemetry = self._selected_telemetry(transition)
        self._validate_telemetry(telemetry)
        time_step = self._time_step_from_transition(state, transition)
        return transition.next_state, time_step, telemetry

    def _validate_telemetry(self, telemetry: dict[str, chex.Array]) -> None:
        """Require telemetry to match its declared static key/shape/dtype schema."""
        schema = self._selected_telemetry_schema()
        expected_names = tuple(field.name for field in schema)
        if len(set(expected_names)) != len(expected_names):
            raise ValueError("Telemetry schema field names must be unique.")
        if set(telemetry) != set(expected_names):
            raise ValueError(
                "Telemetry keys must match the declared schema exactly; expected "
                f"{expected_names}, received {tuple(telemetry)}."
            )
        axis_sizes = {
            "agent": self.num_agents,
            "device": self.num_devices,
            "controllable_device": self.num_controllable_devices,
        }
        for field in schema:
            unknown_axes = {
                axis
                for axis in field.shape
                if isinstance(axis, str) and axis not in axis_sizes
            }
            if unknown_axes:
                raise ValueError(
                    f"Telemetry {field.name!r} uses unknown axes "
                    f"{tuple(sorted(unknown_axes))}."
                )
            expected_shape = tuple(
                axis_sizes[axis] if isinstance(axis, str) else axis
                for axis in field.shape
            )
            value = telemetry[field.name]
            dtype, shape = self._array_metadata(
                value, f"Telemetry {field.name!r}"
            )
            if dtype != jnp.dtype(field.dtype) or shape != expected_shape:
                raise ValueError(
                    f"Telemetry {field.name!r} must have dtype {field.dtype} and "
                    f"shape {expected_shape}; received {dtype} {shape}."
                )

    # Profile leaves retain exact schema axes rather than padding to D.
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

    # Reset constructs the same fixed State/TimeStep PyTrees used by compiled step.
    def _default_init_state_arrays(
        self,
        perturb: bool = True,
        key: chex.PRNGKey | None = None,
    ) -> tuple[jnp.ndarray, ...]:
        """Return one float32 ``(D,)`` initial array per physical state field."""
        if key is None:
            key = jax.random.PRNGKey(self.network_seed)
        keys = jax.random.split(key, len(self.physical_state_fields))
        values: list[jnp.ndarray] = []
        for field, field_key in zip(self.physical_state_fields, keys):
            initial = self.initial_state_values[field]
            if perturb:
                random_offset = jax.random.uniform(
                    field_key,
                    shape=(self.num_devices,),
                    minval=-0.5,
                    maxval=0.8,
                    dtype=jnp.float32,
                )
                initial = initial + (
                    random_offset
                    * self.state_perturbation_spans[field]
                )
                initial = jnp.clip(
                    initial,
                    self.state_lower_bounds[field],
                    self.state_upper_bounds[field],
                )
            values.append(jnp.asarray(initial, dtype=jnp.float32))
        return tuple(values)

    def _reset_impl(
        self,
        key: chex.PRNGKey,
        episode_step: EpisodeStep,
        init_state_arrays: tuple[chex.Array, ...] | None = None,
    ) -> tuple[EnvState, TimeStep]:
        """Implement reset once for both compiled execution and static specs."""
        user_state_key, init_state_key = jax.random.split(key)
        if init_state_arrays is None:
            init_state_arrays = self._default_init_state_arrays(key=init_state_key)
        if len(init_state_arrays) != len(self.physical_state_fields):
            raise ValueError(
                f"init_state_arrays must contain {len(self.physical_state_fields)} "
                f"arrays in field order {self.physical_state_fields}."
            )
        physical_state = {
            field: self._require_float32_batch(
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
            gen_p_prev=physical_state["gen_p_prev"],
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
        if self.env_logic.init_user_state is DEFAULT_ENV_LOGIC.init_user_state:
            user_state = self.initial_user_state(user_state_key, state)
        else:
            user_state = self.env_logic.init_user_state(
                self,
                user_state_key,
                state,
            )
        self._tree_signature(user_state, "initial user_state")
        state = state.replace(user_state=user_state)
        voltage = jnp.ones((self.num_devices,), dtype=jnp.float32)
        observations = self._validated_observations(state, voltage)
        agent_zeros = jnp.zeros((self.num_agents,), dtype=jnp.float32)
        time_step = TimeStep(
            observations=observations,
            global_observation=self._global_observation(observations),
            rewards={
                agent: agent_zeros[agent_idx]
                for agent_idx, agent in enumerate(self.agents)
            },
            first=jnp.asarray(True, dtype=jnp.bool_),
            terminated=jnp.asarray(False, dtype=jnp.bool_),
            truncated=jnp.asarray(False, dtype=jnp.bool_),
            discount=jnp.asarray(1.0, dtype=jnp.float32),
            costs=StepCosts(
                normalised_agent=agent_zeros,
                original_agent=agent_zeros,
                normalised_global_extra=jnp.asarray(0.0, dtype=jnp.float32),
                original_global_extra=jnp.asarray(0.0, dtype=jnp.float32),
            ),
            constraints=self._zero_constraint_values(),
        )
        self._validate_time_step(time_step)
        return state, time_step

    def _validate_initial_state_arrays(
        self,
        init_state_arrays: tuple[chex.Array, ...],
    ) -> tuple[jnp.ndarray, ...]:
        """Validate an explicit host initial state against the device domain."""
        if not isinstance(init_state_arrays, tuple):
            raise TypeError("init_state_arrays must be a tuple.")
        if len(init_state_arrays) != len(self.physical_state_fields):
            raise ValueError(
                f"init_state_arrays must contain {len(self.physical_state_fields)} "
                f"arrays in field order {self.physical_state_fields}."
            )

        validated: list[jnp.ndarray] = []
        for field, values in zip(
            self.physical_state_fields,
            init_state_arrays,
            strict=True,
        ):
            host_values = np.asarray(values)
            expected_shape = (self.num_devices,)
            if host_values.shape != expected_shape:
                raise ValueError(
                    f"init_state_arrays[{field!r}] must have shape "
                    f"{expected_shape}, got {host_values.shape}."
                )
            if host_values.dtype != np.float32:
                raise ValueError(
                    f"init_state_arrays[{field!r}] must be float32, got "
                    f"{host_values.dtype}."
                )
            if not np.all(np.isfinite(host_values)):
                raise ValueError(
                    f"init_state_arrays[{field!r}] must be finite."
                )
            lower = np.asarray(self.state_lower_bounds[field], dtype=np.float32)
            upper = np.asarray(self.state_upper_bounds[field], dtype=np.float32)
            if not np.all((host_values >= lower) & (host_values <= upper)):
                raise ValueError(
                    f"init_state_arrays[{field!r}] must lie within the "
                    "configured device bounds."
                )
            validated.append(jnp.asarray(host_values, dtype=jnp.float32))
        return tuple(validated)

    @partial(jax.jit, static_argnums=(0,))
    def reset(
        self,
        key: chex.PRNGKey,
        episode_step: EpisodeStep,
    ) -> tuple[EnvState, TimeStep]:
        """Build a JIT-compatible sampled ``x_0`` and zero-valued first step."""
        return self._reset_impl(key, episode_step)

    def reset_from_state(
        self,
        key: chex.PRNGKey,
        episode_step: EpisodeStep,
        init_state_arrays: tuple[chex.Array, ...],
    ) -> tuple[EnvState, TimeStep]:
        """Validate an explicit host ``x_0`` before environment arithmetic."""
        validated = self._validate_initial_state_arrays(init_state_arrays)
        return self._reset_impl(key, episode_step, validated)

    def _protocol_episode_step(self) -> EpisodeStep:
        """Build a finite shape-only reset input without reading episode data."""
        return {
            group.group: {
                signal_name: jnp.zeros(
                    (len(group.source_ids),),
                    dtype=jnp.float32,
                )
                for signal_name in group.signal_names
            }
            for group in self.episode_provider.profile_plan.groups
        }

    def _get_protocol_specs(
        self,
    ) -> tuple[dict[str, ArraySpec], Any, TimeStep]:
        """Derive reset-output specs eagerly, without provider I/O or JIT."""
        if self._protocol_specs is None:
            initial_state = self._default_init_state_arrays(perturb=False)
            state, time_step = self._reset_impl(
                jax.random.PRNGKey(0),
                self._protocol_episode_step(),
                initial_state,
            )
            observation_specs = {
                agent: array_spec(time_step.observations[agent])
                for agent in self.agents
            }
            self._protocol_specs = (
                observation_specs,
                tree_specs(state),
                tree_specs(time_step),
            )
        return self._protocol_specs

    def observation_spec(self) -> dict[str, ArraySpec]:
        """Return reset-derived local observation specs in agent order."""
        return dict(self._get_protocol_specs()[0])

    def state_spec(self) -> Any:
        """Return the reset-derived state PyTree with ``ArraySpec`` leaves."""
        return self._get_protocol_specs()[1]

    def time_step_spec(self) -> TimeStep:
        """Return the reset-derived ``TimeStep`` tree with ``ArraySpec`` leaves."""
        return self._get_protocol_specs()[2]

    def _validated_observations(
        self,
        state: EnvState,
        voltage_observation: chex.Array,
    ) -> dict[str, chex.Array]:
        """Apply and validate the statically selected observation model."""
        if self.env_logic.observation is DEFAULT_ENV_LOGIC.observation:
            observations = self.observe(state, voltage_observation)
        else:
            observations = self.env_logic.observation(
                self,
                state,
                voltage_observation,
            )
        self._validate_observations(observations)
        return observations
