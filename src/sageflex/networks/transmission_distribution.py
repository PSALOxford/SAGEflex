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
    PowerFlowOutput,
    SolverStatus,
)

from sageflex.networks.distribution import (
    DistributionNetwork,
    DistributionMeasurements,
    _SUCCESSFUL_COMPONENT_ABS_LIMIT,
)
from sageflex.networks.transmission import TransmissionNetwork, TransmissionMeasurements
from sageflex.networks.profiles import (
    combine_distribution_requirements,
    transmission_profile_requirement_from_indices,
)


_COUPLED_NUMERIC_PRECISION = NetworkNumericPrecision(
    boundary_input_dtype="float32",
    solver_real_dtype="float64",
    solver_complex_dtype="complex128",
    boundary_output_dtype="float32",
    requires_jax_x64=True,
)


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
    meter_indices: tuple = ()  # exact local-to-global meter indices per feeder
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
        distributions: tuple[DistributionNetwork, ...],
        transmission: TransmissionNetwork,
        meter_indices: tuple | None = None,
        feeder_names: tuple[str, ...] | None = None,
        transmission_max_iterations: int = 100,
        transmission_tolerance: float = 1.0e-5,
    ) -> "TransmissionDistributionNetwork":
        """Compose distribution feeders with a one-way transmission connection.

        Parameters
        ----------
        distributions : tuple of DistributionNetwork
            Feeders in transmission-connection order. Matching static topology
            and array layouts can run in exact-size batches without padding.
        transmission : TransmissionNetwork
            Model constructed with one PV connection per feeder. Feeder active
            imports replace demand at those buses using its coupling gains.
        meter_indices : tuple of int32 arrays, optional
            Local-to-global meter-row indices for each feeder. ``None`` assigns
            consecutive ports in feeder order.
        feeder_names : tuple of str, optional
            Names for network-owned profile targets. Defaults to
            ``('distribution',)`` for one feeder or ``feeder_0``, etc.
        transmission_max_iterations : int, default 100
            Maximum Newton updates per transmission solve.
        transmission_tolerance : float, default 1e-5
            Maximum transmission mismatch in pu.

        Returns
        -------
        network : TransmissionDistributionNetwork
            Coupled JAX PyTree. Construction does not run a power flow or
            require agents, episodes or a profile dataset.

        Notes
        -----
        Construct on the host. Feeders retain their supplied solver objects;
        equal case names alone do not merge them into one execution group.
        Coupling transmits active power only, without voltage/reactive feedback.
        """
        named_feeders = feeder_names is not None
        if feeder_names is None:
            feeder_names = (
                ("distribution",)
                if len(distributions) == 1
                else tuple(f"feeder_{i}" for i in range(len(distributions)))
            )
        if meter_indices is None:
            meter_indices = []
            meter_offset = 0
            for distribution in distributions:
                count = len(distribution.meter_to_bus)
                meter_indices.append(
                    jnp.arange(meter_offset, meter_offset + count, dtype=jnp.int32)
                )
                meter_offset += count
            meter_indices = tuple(meter_indices)
        group_members = {}
        demand_indices = []
        demand_offset = 0
        for index, distribution in enumerate(distributions):
            # Only stack identical static metadata and exact leaf layouts.
            # Supplied solver objects are never replaced by a case-name match.
            layout = tuple(
                (np.shape(leaf), jnp.result_type(leaf))
                for leaf in jax.tree.leaves(distribution)
            )
            key = (jax.tree.structure(distribution), layout)
            group_members.setdefault(key, []).append(index)
            count = len(distribution.feeder.fixed_demand_indices)
            demand_indices.append(
                jnp.arange(demand_offset, demand_offset + count, dtype=jnp.int32)
            )
            demand_offset += count
        distribution_requirement = distributions[0].profile_requirements[0]
        if named_feeders or len(distributions) > 1:
            distribution_requirement = combine_distribution_requirements(
                tuple(network.profile_requirements[0] for network in distributions),
                feeder_names,
            )
        transmission_requirement = transmission_profile_requirement_from_indices(
            tuple(int(index) for index in np.asarray(transmission.fixed_demand_indices))
        )
        return cls(
            distributions=distributions,
            transmission=transmission,
            meter_indices=meter_indices,
            demand_indices=tuple(demand_indices),
            feeder_names=feeder_names,
            feeder_groups=tuple(tuple(indices) for indices in group_members.values()),
            transmission_max_iterations=int(transmission_max_iterations),
            transmission_tolerance=float(np.float32(transmission_tolerance)),
            profile_requirements=tuple(
                requirement
                for requirement in (distribution_requirement, transmission_requirement)
                if requirement is not None
            ),
        )

    def initial_solver_state(self) -> TransmissionDistributionState:
        return TransmissionDistributionState(
            distribution=tuple(
                distribution.initial_solver_state()
                for distribution in self.distributions
            ),
            transmission=self.transmission.initial_solver_state(),
        )

    def to_device(self, device) -> "TransmissionDistributionNetwork":
        """Bind local factors and preserve exact-size feeder execution groups."""
        distributions = list(self.distributions)
        for group in self.feeder_groups:
            model = distributions[group[0]].feeder.pf_model.to_device(device)
            for index in group:
                network = distributions[index]
                distributions[index] = network.replace(
                    feeder=network.feeder.replace(pf_model=model),
                )
        return self.replace(
            distributions=tuple(distributions),
            transmission=self.transmission.to_device(device),
        )

    @property
    def meter_to_bus(self) -> chex.Array:
        num_agents = sum(len(indices) for indices in self.meter_indices)
        mapping = jnp.zeros((num_agents,), dtype=jnp.int32)
        phase_offset = 0
        for distribution, indices in zip(
            self.distributions, self.meter_indices, strict=True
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

    @jax.jit
    def solve_pf(
        self,
        p_kW: chex.Array | None = None,
        q_kVAr: chex.Array | None = None,
        *,
        solver_state: TransmissionDistributionState | None = None,
        fixed_demand_scale: chex.Array | None = None,
        transmission_demand_scale: chex.Array | None = None,
        adjoint_diagnostic: chex.Array | None = None,
    ) -> PowerFlowOutput:
        """Solve all feeders, then propagate their active imports to transmission.

        Parameters
        ----------
        p_kW, q_kVAr : float32 array, shape (num_meters,), optional
            Global meter active/reactive consumption in kW/kVAr. Negative
            means export. Omitted components are zero.
        solver_state : TransmissionDistributionState, optional
            Numerical state from the previous call with the same layout.
            ``None`` initializes it. Reuses cuDSS factors, not voltage guesses.
        fixed_demand_scale : float32 array, shape (N_distribution_fixed,), optional
            Dimensionless feeder load multipliers, concatenating each feeder's
            ``fixed_demand_indices`` in feeder order. Defaults to ones.
        transmission_demand_scale : float32 array, shape (N_transmission_fixed,), optional
            Dimensionless multipliers for remaining transmission loads, in
            ``transmission.fixed_demand_indices`` order. Defaults to ones.
        adjoint_diagnostic : float32 scalar, optional
            Zero first-order diagnostic probe shared by both network levels.
            Its cotangent counts solves with nonfinite adjoint components.

        Returns
        -------
        power_flow : PowerFlowOutput
            Float32 scalar substation P/Q is the sum of unscaled feeder slack
            imports in kW/kVAr, not transmission slack generation. Measurements
            contain both layers and ``feeder_p_kW`` of shape ``(N_feeders,)``.
            Overall status requires every feeder and transmission to converge.
            Residual is the maximum layer residual, with no single physical
            unit. ``solver_state`` retains each layer's numerical state.

        Notes
        -----
        Compiles automatically and composes with ``vmap`` and reverse-mode
        gradients through each selected solver. Feeders solve concurrently
        within compatible groups, followed by one transmission solve. Coupling
        is active-power-only at fixed-voltage PV buses with no return feedback.
        Does not read files or mutate network objects.
        """
        if solver_state is None:
            solver_state = self.initial_solver_state()
        if p_kW is None:
            p_kW = jnp.zeros(self.meter_to_bus.shape, dtype=jnp.float32)
        if q_kVAr is None:
            q_kVAr = jnp.zeros(self.meter_to_bus.shape, dtype=jnp.float32)
        demand_count = sum(len(indices) for indices in self.demand_indices)
        distribution_demand = (
            jnp.ones((demand_count,), dtype=jnp.float32)
            if fixed_demand_scale is None
            else fixed_demand_scale
        )
        feeder_steps = [None] * len(self.distributions)
        for group in self.feeder_groups:
            if len(group) == 1:
                index = group[0]
                feeder_steps[index] = self.distributions[index].solve_pf(
                    p_kW[self.meter_indices[index]],
                    q_kVAr[self.meter_indices[index]],
                    solver_state=solver_state.distribution[index],
                    fixed_demand_scale=distribution_demand[self.demand_indices[index]],
                    **({} if adjoint_diagnostic is None else {"adjoint_diagnostic": adjoint_diagnostic}),
                )
                continue
            stacked_networks = jax.tree.map(
                lambda *arrays: jnp.stack(arrays),
                *(self.distributions[i] for i in group),
            )
            stacked_states = jax.tree.map(
                lambda *arrays: jnp.stack(arrays),
                *(solver_state.distribution[i] for i in group),
            )

            def solve_feeder(network, inner_guess, p, q, demand):
                return network.solve_pf(
                    p, q, solver_state=inner_guess, fixed_demand_scale=demand,
                    **({} if adjoint_diagnostic is None else {"adjoint_diagnostic": adjoint_diagnostic}),
                )

            batched_steps = jax.vmap(solve_feeder)(
                stacked_networks,
                stacked_states,
                jnp.stack([p_kW[self.meter_indices[i]] for i in group]),
                jnp.stack([q_kVAr[self.meter_indices[i]] for i in group]),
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
        for indices, step in zip(self.meter_indices, feeder_steps, strict=True):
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
        transmission = self.transmission
        p_inj, q_inj = transmission.specified_power(transmission_demand_scale)
        feeder_p_mw = jnp.asarray(feeder_p, dtype=jnp.float64) / 1000.0
        feeder_p_mw *= jnp.asarray(transmission.distribution_power_scale)
        connection_indices = jnp.atleast_1d(
            jnp.asarray(transmission.connection_bus_index)
        )
        p_inj = p_inj.at[connection_indices].add(
            (jnp.asarray(transmission.fixed_load_mw) - feeder_p_mw)
            / transmission.base_mva
        )
        transmission_result = transmission.solve_pf(
            p_inj,
            q_inj,
            solver_state=solver_state.transmission,
            max_iterations=self.transmission_max_iterations,
            convergence_tolerance=self.transmission_tolerance,
            **({} if adjoint_diagnostic is None else {"adjoint_diagnostic": adjoint_diagnostic}),
        )
        transmission = transmission_result.measurements
        transmission_residual = transmission_result.status.residual
        transmission_domain_valid = jnp.all(
            jnp.stack(
                (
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
                )
            )
        )
        transmission_status = transmission_result.status.replace(
            converged=transmission_result.status.converged & transmission_domain_valid,
        )
        status = SolverStatus(
            converged=jnp.logical_and(
                distribution_status.converged,
                transmission_status.converged,
            ),
            residual=jnp.maximum(
                distribution_status.residual,
                transmission_residual,
            ).astype(jnp.float32),
            iterations=(
                distribution_status.iterations + transmission_result.status.iterations
            ),
        )
        return PowerFlowOutput(
            solver_state=solver_state.replace(
                distribution=tuple(step.solver_state for step in feeder_steps),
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
