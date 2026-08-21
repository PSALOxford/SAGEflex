"""Numerical core for the coupled transmission network."""

from __future__ import annotations

import chex
from flax import struct
import jax
import jax.numpy as jnp
import numpy as np

from ...numerics.linear_solvers import require_sparse_linear_solver
from ...networks.transmission_nr_sparse import (
    TransmissionNRSparse,
    _resolve_case_bus_index,
    make_pv_connection_case,
)


@struct.dataclass
class TransmissionSolve:
    """Raw solver outputs consumed by the coupled network."""

    bus_voltage_pu: chex.Array  # float32 (N_bus,)
    bus_angle_rad: chex.Array  # float32 (N_bus,)
    line_flow_MVA: chex.Array  # float32 (N_line,)
    residual: chex.Array  # float32 scalar
    iterations: chex.Array  # int32 scalar
    solver_state: object


@struct.dataclass
class TransmissionNetworkCore:
    """Sparse AC transmission solve coupled to one distribution feeder."""

    case_name: str = struct.field(pytree_node=False, default="case14")
    connection_bus: int = struct.field(pytree_node=False, default=10)
    connection_bus_index: int = struct.field(pytree_node=False, default=9)
    base_mva: float = struct.field(pytree_node=False, default=100.0)
    fixed_load_mw: float = struct.field(pytree_node=False, default=0.0)
    distribution_power_scale: float = struct.field(pytree_node=False, default=1.0)
    v_min: float = struct.field(pytree_node=False, default=0.94)
    v_max: float = struct.field(pytree_node=False, default=1.06)
    line_mva_limit: float = struct.field(pytree_node=False, default=0.0)
    transmission_linear_solver: str = struct.field(
        pytree_node=False,
        default="native_gmres",
    )
    solver: object = struct.field(pytree_node=False, default=None)
    branch_from: chex.Array | None = None
    branch_to: chex.Array | None = None
    branch_yff: chex.Array | None = None
    branch_yft: chex.Array | None = None
    branch_ytf: chex.Array | None = None
    branch_ytt: chex.Array | None = None
    p_inj_base: chex.Array | None = None
    q_inj_base: chex.Array | None = None
    pv_idx: chex.Array | None = None
    pq_idx: chex.Array | None = None
    voltage_constraint_indices: chex.Array | None = None
    fixed_demand_indices: chex.Array | None = None  # int32 (N_fixed,)
    fixed_p_load_pu: chex.Array | None = None  # float64 (N_fixed,)
    fixed_q_load_pu: chex.Array | None = None  # float64 (N_fixed,)

    @classmethod
    def create(
        cls,
        *,
        case_name: str = "case14",
        connection_bus: int = 10,
        distribution_base_p_mw: float = 1.0,
        distribution_power_scale: float | None = None,
        v_min: float = 0.94,
        v_max: float = 1.06,
        line_mva_limit: float | None = None,
        transmission_linear_solver: str = "native_gmres",
    ) -> "TransmissionNetworkCore":
        transmission_linear_solver = require_sparse_linear_solver(
            transmission_linear_solver,
            "transmission_linear_solver",
        )
        case = make_pv_connection_case(case_name, connection_bus)
        connection_bus_index = _resolve_case_bus_index(
            case, connection_bus, case_name
        )
        fixed_load_mw = float(case.bus[connection_bus_index, 2])
        load = np.abs(case.bus[:, 2]) + np.abs(case.bus[:, 3])
        fixed_demand_indices_host = np.asarray(
            [
                int(index)
                for index in np.flatnonzero(load > 0.0)
                if int(index) != connection_bus_index
            ],
            dtype=np.int32,
        )
        fixed_p_load_pu = (
            case.bus[fixed_demand_indices_host, 2] / case.base_mva
        )
        fixed_q_load_pu = (
            case.bus[fixed_demand_indices_host, 3] / case.base_mva
        )
        p_inj_generation = np.asarray(case.p_inj).copy()
        q_inj_generation = np.asarray(case.q_inj).copy()
        p_inj_generation[fixed_demand_indices_host] += fixed_p_load_pu
        q_inj_generation[fixed_demand_indices_host] += fixed_q_load_pu
        if distribution_power_scale is None:
            if distribution_base_p_mw <= 0.0:
                raise ValueError(
                    "distribution_base_p_mw must be positive for automatic "
                    "scaling."
                )
            distribution_power_scale = (
                fixed_load_mw / distribution_base_p_mw
            )
        solver = TransmissionNRSparse(
            Ybus=case.ybus,
            P_inj=case.p_inj,
            Q_inj=case.q_inj,
            slack_idx=case.slack_idx,
            pv_idx=case.pv_idx,
            pq_idx=case.pq_idx,
            V_mag_init=case.v_mag_init,
            Theta_init=case.theta_init,
            linear_solver=transmission_linear_solver,
        )
        return cls(
            case_name=case_name,
            connection_bus=connection_bus,
            connection_bus_index=connection_bus_index,
            base_mva=float(case.base_mva),
            fixed_load_mw=fixed_load_mw,
            distribution_power_scale=float(distribution_power_scale),
            v_min=v_min,
            v_max=v_max,
            line_mva_limit=(
                0.0 if line_mva_limit is None else line_mva_limit
            ),
            transmission_linear_solver=transmission_linear_solver,
            solver=solver,
            branch_from=jax.device_put(
                jnp.asarray(case.branch_from, dtype=jnp.int32)
            ),
            branch_to=jax.device_put(
                jnp.asarray(case.branch_to, dtype=jnp.int32)
            ),
            branch_yff=jax.device_put(
                jnp.asarray(case.branch_yff, dtype=jnp.complex128)
            ),
            branch_yft=jax.device_put(
                jnp.asarray(case.branch_yft, dtype=jnp.complex128)
            ),
            branch_ytf=jax.device_put(
                jnp.asarray(case.branch_ytf, dtype=jnp.complex128)
            ),
            branch_ytt=jax.device_put(
                jnp.asarray(case.branch_ytt, dtype=jnp.complex128)
            ),
            p_inj_base=jax.device_put(
                jnp.asarray(p_inj_generation, dtype=jnp.float64)
            ),
            q_inj_base=jax.device_put(
                jnp.asarray(q_inj_generation, dtype=jnp.float64)
            ),
            pv_idx=jax.device_put(jnp.asarray(case.pv_idx, dtype=jnp.int32)),
            pq_idx=jax.device_put(jnp.asarray(case.pq_idx, dtype=jnp.int32)),
            voltage_constraint_indices=jax.device_put(
                jnp.asarray(case.pq_idx, dtype=jnp.int32)
            ),
            fixed_demand_indices=jax.device_put(
                jnp.asarray(fixed_demand_indices_host, dtype=jnp.int32)
            ),
            fixed_p_load_pu=jax.device_put(
                jnp.asarray(fixed_p_load_pu, dtype=jnp.float64)
            ),
            fixed_q_load_pu=jax.device_put(
                jnp.asarray(fixed_q_load_pu, dtype=jnp.float64)
            ),
        )

    def initial_state(self):
        """Return the transmission solver's persistent numerical state."""
        return self.solver.initial_state()

    def _branch_mva(
        self,
        voltage: chex.Array,
        angle: chex.Array,
    ) -> chex.Array:
        complex_voltage = voltage * jnp.exp(1j * angle)
        voltage_from = complex_voltage[self.branch_from]
        voltage_to = complex_voltage[self.branch_to]
        current_from = (
            self.branch_yff * voltage_from + self.branch_yft * voltage_to
        )
        current_to = (
            self.branch_ytf * voltage_from + self.branch_ytt * voltage_to
        )
        power_from = self.base_mva * voltage_from * jnp.conj(current_from)
        power_to = self.base_mva * voltage_to * jnp.conj(current_to)
        return jnp.maximum(
            jnp.abs(power_from), jnp.abs(power_to)
        ).astype(jnp.float32)

    def step(
        self,
        distribution_slack_p_kW: chex.Array,
        fixed_demand_scale: chex.Array | None = None,
        solver_state: object | None = None,
        *,
        num_iterations: int = 10,
        convergence_tolerance: float = 1.0e-5,
    ) -> TransmissionSolve:
        """Apply feeder import at the connection bus and solve fixed NR steps."""
        feeder_p_mw = (
            jnp.asarray(distribution_slack_p_kW, dtype=jnp.float64) / 1000.0
        )
        feeder_p_mw *= self.distribution_power_scale
        if fixed_demand_scale is None:
            fixed_demand_scale = jnp.ones(
                (int(self.fixed_demand_indices.shape[0]),),
                dtype=jnp.float64,
            )
        p_inj = self.p_inj_base.at[self.fixed_demand_indices].add(
            -self.fixed_p_load_pu * fixed_demand_scale
        )
        q_inj = self.q_inj_base.at[self.fixed_demand_indices].add(
            -self.fixed_q_load_pu * fixed_demand_scale
        )
        p_inj = p_inj.at[self.connection_bus_index].add(
            self.fixed_load_mw / self.base_mva
        )
        p_inj = p_inj.at[self.connection_bus_index].add(
            -feeder_p_mw / self.base_mva
        )
        voltage, angle, residual_history, solver_state = (
            self.solver.solve_with_state(
                p_inj,
                q_inj,
                solver_state,
                num_iterations=num_iterations,
                convergence_tolerance=convergence_tolerance,
            )
        )
        return TransmissionSolve(
            bus_voltage_pu=voltage.astype(jnp.float32),
            bus_angle_rad=angle.astype(jnp.float32),
            line_flow_MVA=self._branch_mva(voltage, angle),
            residual=jnp.asarray(residual_history[-1], dtype=jnp.float32),
            iterations=jnp.asarray(num_iterations, dtype=jnp.int32),
            solver_state=solver_state,
        )
