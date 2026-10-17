"""Typed coupled transmission-distribution network."""

from __future__ import annotations

from typing import Any

import chex
from flax import struct
import jax
import jax.numpy as jnp
import numpy as np

from sageflex.networks.api import (
    NetworkNumericBounds,
    NetworkNumericPrecision,
    NetworkStep,
    SolverStatus,
)

from sageflex.networks.distribution import (
    DistributionNetwork,
    DistributionMeasurements,
    _SUCCESSFUL_COMPONENT_ABS_LIMIT,
)
from sageflex.networks.transmission import TransmissionNetwork
from sageflex.networks.feeder_config import DistributionFeeder
from sageflex.networks.profiles import (
    DISTRIBUTION_DEMAND_GROUP,
    TRANSMISSION_DEMAND_GROUP,
    combine_distribution_requirements,
    transmission_profile_requirement_from_indices,
)
from sageflex.envs.types import ProfileValues


_COUPLED_NUMERIC_PRECISION = NetworkNumericPrecision(
    boundary_input_dtype="float32",
    solver_real_dtype="float64",
    solver_complex_dtype="complex128",
    boundary_output_dtype="float32",
    requires_jax_x64=True,
)


@struct.dataclass
class TransmissionMeasurements:
    """Physical transmission outputs from the adaptive NR solve."""

    bus_voltage_pu: chex.Array  # float32 (N_bus,)
    bus_angle_rad: chex.Array  # float32 (N_bus,)
    line_flow_MVA: chex.Array  # float32 (N_line,)
    line_current_A: chex.Array | None = None  # float32 (N_line, 2); requires base kV


@struct.dataclass
class TransmissionDistributionMeasurements:
    """Exact typed outputs of the two coupled network solvers."""

    distribution: DistributionMeasurements
    transmission: TransmissionMeasurements
    distribution_status: SolverStatus
    transmission_status: SolverStatus
    feeder_p_kW: chex.Array  # float32 (F,), before transmission power scaling
    feeder_status: SolverStatus  # each leaf has shape (F,)


@struct.dataclass
class TransmissionDistributionState:
    """Fixed coupled state retaining each inner network's dynamic state."""

    distribution: Any
    transmission: Any


@struct.dataclass
class TransmissionDistributionNetwork:
    """Feeder active power embedded one-way at a transmission PV-type bus."""

    distributions: tuple[DistributionNetwork, ...]
    transmission: TransmissionNetwork
    transmission_max_iterations: int = struct.field(pytree_node=False)
    transmission_tolerance: float = struct.field(pytree_node=False)
    profile_requirements: tuple = struct.field(pytree_node=False, default=())
    feeder_names: tuple[str, ...] = struct.field(pytree_node=False, default=())
    feeder_groups: tuple[tuple[int, ...], ...] = struct.field(
        pytree_node=False, default=()
    )
    agent_indices: tuple = ()  # exact local-to-global meter indices per feeder
    demand_indices: tuple = ()  # slices of the shared distribution profile group

    @property
    def distribution(self) -> DistributionNetwork:
        """Single-feeder convenience; multi-feeder callers use ``distributions``."""
        if len(self.distributions) != 1:
            raise ValueError(
                "This grid has multiple feeders; use network.distributions."
            )
        return self.distributions[0]

    @property
    def numeric_precision(self) -> NetworkNumericPrecision:
        """Declare x64 coupled solvers and the float32 public boundary."""
        return _COUPLED_NUMERIC_PRECISION

    @classmethod
    def create(
        cls,
        *,
        distribution_kwargs: dict,
        transmission_case: str,
        transmission_connection_bus: int,
        transmission_max_iterations: int,
        transmission_power_scale: float | None,
        transmission_v_min: float,
        transmission_v_max: float,
        transmission_line_mva_limit: float | None,
        transmission_tolerance: float,
        transmission_linear_solver: str = "native_gmres",
        distribution_feeders: tuple[DistributionFeeder, ...] | None = None,
        agent_names: tuple[str, ...] = (),
        transmission_line_constraint: str = "mva",
        transmission_line_current_limits_A: tuple | None = None,
    ) -> "TransmissionDistributionNetwork":
        transmission_connection_bus = int(transmission_connection_bus)
        transmission_max_iterations = int(transmission_max_iterations)
        transmission_tolerance = float(np.float32(float(transmission_tolerance)))
        if transmission_power_scale is not None:
            transmission_power_scale = float(
                np.float32(float(transmission_power_scale))
            )
        transmission_v_min, transmission_v_max = (
            float(np.float32(float(transmission_v_min))),
            float(np.float32(float(transmission_v_max))),
        )
        if transmission_line_mva_limit is not None:
            transmission_line_mva_limit = float(
                np.float32(float(transmission_line_mva_limit))
            )
        legacy_single = distribution_feeders is None
        if legacy_single:
            distribution_feeders = (
                DistributionFeeder(
                    name="distribution",
                    agents=agent_names,
                    transmission_bus=transmission_connection_bus,
                    network_name=distribution_kwargs["network_name"],
                    power_scale=transmission_power_scale,
                ),
            )
        else:
            names = [feeder.name for feeder in distribution_feeders]
            assigned = [
                agent for feeder in distribution_feeders for agent in feeder.agents
            ]
            if (
                not names
                or any(not name.strip() for name in names)
                or len(set(names)) != len(names)
            ):
                raise ValueError(
                    "distribution_feeders must have non-empty, distinct names."
                )
            if sorted(assigned) != sorted(agent_names) or any(
                not feeder.agents for feeder in distribution_feeders
            ):
                raise ValueError(
                    "distribution_feeders must assign each configured agent exactly once."
                )
        distributions, agent_indices, demand_indices, baselines = [], [], [], []
        group_members, solver_models = {}, {}
        demand_offset = 0
        feeder_seed = distribution_kwargs["seed"]
        for index, definition in enumerate(distribution_feeders):
            indices = (
                tuple(range(distribution_kwargs["num_meters"]))
                if legacy_single
                else tuple(agent_names.index(name) for name in definition.agents)
            )
            kwargs = {
                **distribution_kwargs,
                "network_name": definition.network_name,
                "num_meters": len(indices),
                "seed": feeder_seed,
                "meter_to_bus": [
                    distribution_kwargs["meter_to_bus"][i] for i in indices
                ],
            }
            distribution = DistributionNetwork.create(**kwargs)
            # Validate the original seed unchanged; wrap only derived seeds
            # so a valid uint32 seed also works with multiple feeders.
            feeder_seed = (int(feeder_seed) + 1) % (2**32)
            # Equal topologies share static solver geometry, never agent state.
            # This makes their pytrees compatible with an exact-size vmap.
            model = solver_models.setdefault(
                definition.network_name, distribution.feeder.pf_model
            )
            distribution = distribution.replace(
                feeder=distribution.feeder.replace(pf_model=model)
            )
            distributions.append(distribution)
            agent_indices.append(jnp.asarray(indices, dtype=jnp.int32))
            fixed_count = int(distribution.feeder.fixed_demand_indices.shape[0])
            demand_indices.append(
                jnp.arange(demand_offset, demand_offset + fixed_count, dtype=jnp.int32)
            )
            demand_offset += fixed_count
            group_members.setdefault(
                (definition.network_name, len(indices)), []
            ).append(index)
            zero_power = jnp.zeros((len(indices),), dtype=jnp.float32)
            baseline = distribution.step(
                distribution.initial_state(), zero_power, zero_power
            )
            baselines.append(float(baseline.substation_p_kW) / 1000.0)
        # With no explicit transmission scale, this scaled feeder baseline
        # calibrates the coupling gain used by the transmission core.
        transmission = TransmissionNetwork.create(
            case_name=transmission_case,
            connection_bus=(
                transmission_connection_bus
                if legacy_single
                else tuple(feeder.transmission_bus for feeder in distribution_feeders)
            ),
            distribution_base_p_mw=tuple(baselines),
            distribution_power_scale=tuple(
                feeder.power_scale for feeder in distribution_feeders
            ),
            v_min=transmission_v_min,
            v_max=transmission_v_max,
            line_mva_limit=transmission_line_mva_limit,
            transmission_linear_solver=transmission_linear_solver,
            line_constraint=transmission_line_constraint,
            line_current_limits_A=transmission_line_current_limits_A,
        )
        distribution_requirement = distributions[0].profile_requirements[0]
        if not legacy_single:
            distribution_requirement = combine_distribution_requirements(
                tuple(
                    distribution.profile_requirements[0]
                    for distribution in distributions
                ),
                tuple(feeder.name for feeder in distribution_feeders),
            )
        transmission_requirement = transmission_profile_requirement_from_indices(
            tuple(int(index) for index in np.asarray(transmission.fixed_demand_indices))
        )
        return cls(
            distributions=tuple(distributions),
            agent_indices=tuple(agent_indices),
            demand_indices=tuple(demand_indices),
            feeder_names=tuple(feeder.name for feeder in distribution_feeders),
            feeder_groups=tuple(tuple(indices) for indices in group_members.values()),
            transmission=transmission,
            transmission_max_iterations=transmission_max_iterations,
            transmission_tolerance=transmission_tolerance,
            profile_requirements=tuple(
                requirement
                for requirement in (distribution_requirement, transmission_requirement)
                if requirement is not None
            ),
        )

    def initial_state(self) -> TransmissionDistributionState:
        return TransmissionDistributionState(
            distribution=tuple(
                distribution.initial_state() for distribution in self.distributions
            ),
            transmission=self.transmission.initial_state(),
        )

    @property
    def meter_to_bus(self) -> chex.Array:
        num_agents = sum(len(indices) for indices in self.agent_indices)
        mapping = jnp.zeros((num_agents,), dtype=jnp.int32)
        phase_offset = 0
        for distribution, indices in zip(
            self.distributions, self.agent_indices, strict=True
        ):
            mapping = mapping.at[indices].set(distribution.meter_to_bus + phase_offset)
            phase_offset += distribution.feeder.base_sl.shape[0]
        return mapping

    @property
    def injection_component_abs_limit(self) -> np.float32:
        """Use the distribution block's complex64 input limit."""
        return self.distributions[0].injection_component_abs_limit

    def numeric_bounds(
        self,
        aggregate_p_abs_kW: np.float32,
        aggregate_q_abs_kVAr: np.float32,
    ) -> NetworkNumericBounds:
        """Use the distribution slack-output domain at the public boundary."""
        distribution_bounds = self.distributions[0].numeric_bounds(
            aggregate_p_abs_kW,
            aggregate_q_abs_kVAr,
        )
        return NetworkNumericBounds(
            substation_p_abs_kW=distribution_bounds.substation_p_abs_kW,
            substation_q_abs_kVAr=distribution_bounds.substation_q_abs_kVAr,
            voltage_abs_pu=max(
                distribution_bounds.voltage_abs_pu,
                _SUCCESSFUL_COMPONENT_ABS_LIMIT,
            ),
            line_current_abs_A=distribution_bounds.line_current_abs_A,
            line_flow_abs_MVA=_SUCCESSFUL_COMPONENT_ABS_LIMIT,
        )

    def step(
        self,
        state: TransmissionDistributionState,
        p_kW: chex.Array,
        q_kVAr: chex.Array,
        profile_values: ProfileValues | None = None,
    ) -> NetworkStep:

        demand_count = sum(len(indices) for indices in self.demand_indices)
        distribution_demand = (
            jnp.ones((demand_count,), dtype=jnp.float32)
            if profile_values is None
            else profile_values[DISTRIBUTION_DEMAND_GROUP]["demand"]
        )
        if (
            distribution_demand.shape != (demand_count,)
            or distribution_demand.dtype != jnp.float32
        ):
            raise ValueError(
                f"distribution_demand.demand must be float32 with shape {(demand_count,)}."
            )
        feeder_steps = [None] * len(self.distributions)
        for group in self.feeder_groups:
            if len(group) == 1:
                index = group[0]
                feeder_steps[index] = self.distributions[index].step(
                    state.distribution[index],
                    p_kW[self.agent_indices[index]],
                    q_kVAr[self.agent_indices[index]],
                    {
                        DISTRIBUTION_DEMAND_GROUP: {
                            "demand": distribution_demand[self.demand_indices[index]]
                        }
                    },
                )
                continue
            stacked_networks = jax.tree.map(
                lambda *arrays: jnp.stack(arrays),
                *(self.distributions[i] for i in group),
            )
            stacked_states = jax.tree.map(
                lambda *arrays: jnp.stack(arrays),
                *(state.distribution[i] for i in group),
            )

            def solve_feeder(network, inner_state, p, q, demand):
                return network.step(
                    inner_state, p, q, {DISTRIBUTION_DEMAND_GROUP: {"demand": demand}}
                )

            batched_steps = jax.vmap(solve_feeder)(
                stacked_networks,
                stacked_states,
                jnp.stack([p_kW[self.agent_indices[i]] for i in group]),
                jnp.stack([q_kVAr[self.agent_indices[i]] for i in group]),
                jnp.stack([distribution_demand[self.demand_indices[i]] for i in group]),
            )
            for position, index in enumerate(group):
                feeder_steps[index] = jax.tree.map(
                    lambda array: array[position], batched_steps
                )
        feeder_p = jnp.stack([step.substation_p_kW for step in feeder_steps])
        feeder_q = jnp.stack([step.substation_q_kVAr for step in feeder_steps])
        feeder_status = jax.tree.map(
            lambda *arrays: jnp.stack(arrays), *(step.status for step in feeder_steps)
        )
        distribution_status = SolverStatus(
            converged=jnp.all(feeder_status.converged),
            residual=jnp.max(feeder_status.residual),
            iterations=jnp.max(feeder_status.iterations),
        )
        meter_voltage = jnp.zeros_like(p_kW)
        for indices, step in zip(self.agent_indices, feeder_steps, strict=True):
            meter_voltage = meter_voltage.at[indices].set(
                step.measurements.meter_voltage_pu
            )
        distribution_measurements = DistributionMeasurements(
            bus_voltage_pu=jnp.concatenate(
                [step.measurements.bus_voltage_pu for step in feeder_steps]
            ),
            line_current_A=jnp.concatenate(
                [step.measurements.line_current_A for step in feeder_steps]
            ),
            meter_voltage_pu=meter_voltage,
        )
        expected_shape = (int(self.transmission.fixed_demand_indices.shape[0]),)
        transmission_demand = (
            jnp.ones(expected_shape, dtype=jnp.float32)
            # No transmission profile group exists when every load is replaced.
            if profile_values is None or expected_shape[0] == 0
            else profile_values[TRANSMISSION_DEMAND_GROUP]["demand"]
        )
        if (
            getattr(transmission_demand, "dtype", None) != jnp.float32
            or getattr(transmission_demand, "shape", None) != expected_shape
        ):
            raise ValueError(
                f"{TRANSMISSION_DEMAND_GROUP}.demand must be float32 with "
                f"shape {expected_shape}."
            )
        transmission_result = self.transmission.step(
            distribution_slack_p_kW=feeder_p,
            fixed_demand_scale=transmission_demand,
            solver_state=state.transmission,
            max_iterations=self.transmission_max_iterations,
            convergence_tolerance=self.transmission_tolerance,
        )
        transmission = TransmissionMeasurements(
            bus_voltage_pu=transmission_result.bus_voltage_pu,
            bus_angle_rad=transmission_result.bus_angle_rad,
            line_flow_MVA=transmission_result.line_flow_MVA,
            line_current_A=transmission_result.line_current_A,
        )
        transmission_residual = transmission_result.residual
        transmission_finite = jnp.all(
            jnp.stack(
                (
                    jnp.all(jnp.isfinite(transmission.bus_voltage_pu)),
                    jnp.all(jnp.isfinite(transmission.bus_angle_rad)),
                    jnp.all(jnp.isfinite(transmission.line_flow_MVA)),
                    jnp.all(
                        jnp.abs(transmission.bus_voltage_pu)
                        <= _SUCCESSFUL_COMPONENT_ABS_LIMIT
                    ),
                    jnp.all(
                        jnp.abs(transmission.bus_angle_rad)
                        <= _SUCCESSFUL_COMPONENT_ABS_LIMIT
                    ),
                    jnp.all(
                        jnp.abs(transmission.line_flow_MVA)
                        <= _SUCCESSFUL_COMPONENT_ABS_LIMIT
                    ),
                    jnp.isfinite(transmission_residual),
                )
            )
        )
        transmission_converged = jnp.logical_and(
            transmission_finite,
            transmission_residual <= self.transmission_tolerance,
        )
        if transmission.line_current_A is not None:
            transmission_converged &= jnp.all(jnp.isfinite(transmission.line_current_A))
        transmission_status = SolverStatus(
            converged=transmission_converged,
            residual=transmission_residual,
            iterations=transmission_result.iterations,
        )
        status = SolverStatus(
            converged=jnp.logical_and(
                distribution_status.converged,
                transmission_converged,
            ),
            residual=jnp.maximum(
                distribution_status.residual,
                transmission_residual,
            ).astype(jnp.float32),
            iterations=(
                distribution_status.iterations + transmission_result.iterations
            ),
        )
        return NetworkStep(
            state=state.replace(
                distribution=tuple(step.state for step in feeder_steps),
                transmission=transmission_result.solver_state,
            ),
            substation_p_kW=jnp.sum(feeder_p),
            substation_q_kVAr=jnp.sum(feeder_q),
            status=status,
            measurements=TransmissionDistributionMeasurements(
                distribution=distribution_measurements,
                transmission=transmission,
                distribution_status=distribution_status,
                transmission_status=transmission_status,
                feeder_p_kW=feeder_p,
                feeder_status=feeder_status,
            ),
        )
