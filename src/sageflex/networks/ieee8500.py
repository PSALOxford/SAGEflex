"""IEEE8500 Z-bus on its original, unpadded conductor coordinates.

The frozen OpenDSS admittance includes transformers, regulators and capacitors.
Voltages use each conductor's nominal base; powers are consumption-positive kVA.
This is the compact nonlinear model used in GradMA, not a reduced feeder.
"""

from functools import partial
from importlib.resources import files

import jax
import jax.numpy as jnp
from jax.experimental.sparse import BCSR
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import splu

from sageflex.networks.implicit import attach_implicit_vjp
from sageflex.networks.linear_solvers import load_spineax_cudss, make_sparsax_solve
from sageflex.networks.Network_3ph_pf_jax import (
    _complex_primal_to_real,
    _real_to_complex_primal,
    _solve_sparse_y_native,
    _solve_transpose_bicgstab,
    _solve_transpose_gmres,
)
from sageflex.networks.precision import require_power_flow_x64


def _current(voltage, power_kVA):
    return -jnp.conj(power_kVA / voltage)


def _fixed_point_residual(solve_admittance, voltage_real, power_kVA, no_load_voltage):
    voltage = _real_to_complex_primal(voltage_real)
    return voltage_real - _complex_primal_to_real(no_load_voltage + solve_admittance(_current(voltage, power_kVA)))


def _direct_adjoint(solve_hermitian, apply_transpose, cotangent, root, power_kVA, context, solver_context):
    """Solve (I - Y^-1 dI/dV)^T lambda = cotangent in real coordinates."""
    def current_real(voltage_real):
        return _complex_primal_to_real(_current(_real_to_complex_primal(voltage_real), power_kVA))

    _, pullback = jax.vjp(current_real, root)

    def iteration(carry):
        count, previous, _ = carry
        propagated = _complex_primal_to_real(solve_hermitian(_real_to_complex_primal(previous)))
        adjoint = cotangent + pullback(propagated)[0]
        change = jnp.linalg.norm(adjoint - previous) / jnp.maximum(jnp.linalg.norm(adjoint), 1.0)
        return count + 1, adjoint, change

    _, adjoint, _ = jax.lax.while_loop(
        lambda carry: (carry[0] < 500) & (carry[2] > 1e-10), iteration,
        (jnp.int32(0), jnp.zeros_like(cotangent), jnp.float64(jnp.inf)),
    )
    return adjoint


class IEEE8500PowerFlow:
    """Host-loaded constants for the compact IEEE8500 fixed-point equation."""

    def __init__(self, power_flow, linear_solver):
        require_power_flow_x64()
        directory = files('sageflex.data').joinpath('networks/ieee8500')
        with np.load(str(directory.joinpath('network.npz'))) as archive:
            self.case = dict(archive)
        admittance = sparse.csr_matrix(sparse.load_npz(str(directory.joinpath('y_normalized.npz'))))
        self.Y_sparse_jax = BCSR.from_scipy_sparse(admittance)
        self.admittance_magnitudes = BCSR.from_scipy_sparse(abs(admittance))
        self.no_load = jnp.asarray(self.case['no_load'])
        self.source_current = jnp.asarray(self.case['normalized_rhs'])
        self.voltage_bases = jnp.asarray(self.case['voltage_bases'])
        self.source_voltage = jnp.asarray(self.case['source_voltage'])
        self.source_admittance = jnp.asarray(self.case['source_admittance'])
        self.source_to_load_admittance = jnp.asarray(self.case['source_to_load_admittance'])
        branch_current = sparse.csr_matrix(sparse.load_npz(str(directory.joinpath('branch_current.npz'))))
        self.branch_current = BCSR.from_scipy_sparse(branch_current)
        self.branch_voltage_indices = jnp.asarray(self.case['branch_voltage_indices'])
        self.power_flow = power_flow
        self.N_iter = 200
        self.tol_v = self.tol_i = 1e-8
        self.Vslack_ph = float(self.case['voltage_bases'][0])
        self.bus_positions = self.case['bus_positions']
        self.bus_directions = self.case['bus_directions']
        names = self.case['bus_names']
        self.bus_df = pd.DataFrame({'name': names, 'load_type': ['S', *['PQ'] * (len(names) - 1)]})
        self.line_df = pd.DataFrame({
            'busA': names[self.case['line_bus_pairs'][:, 0]],
            'busB': names[self.case['line_bus_pairs'][:, 1]],
        })
        self.transformer_df = pd.DataFrame({
            'busA': names[self.case['transformer_bus_pairs'][:, 0]],
            'busB': names[self.case['transformer_bus_pairs'][:, 1]],
        })
        self.phase_bus_indices = self.case['node_bus'][3:]
        primary_phase = self.case['bus_primary_phase'][self.phase_bus_indices]
        self.phase_ids = np.where(primary_phase > 0, primary_phase, self.case['node_conductors'][3:]) - 1
        self.Z_jax = None
        native_adjoint = _solve_transpose_gmres if linear_solver == 'native_gmres' else _solve_transpose_bicgstab
        if power_flow == 'explicit_zbus':
            # Build, but do not ship or retain a second host copy of, dense Z.
            factor = splu(admittance.tocsc())
            impedance = np.empty(admittance.shape, dtype=np.complex128)
            for start in range(0, admittance.shape[0], 64):
                stop = min(start + 64, admittance.shape[0])
                basis = np.zeros((admittance.shape[0], stop - start), dtype=np.complex128)
                basis[np.arange(start, stop), np.arange(stop - start)] = 1
                impedance[:, start:stop] = factor.solve(basis)
            self.Z_jax = jnp.asarray(impedance)
            self.solve_y = lambda rhs: self.Z_jax @ rhs
            self.transpose_solve = native_adjoint
        elif linear_solver == 'sparsax_klu':
            self.solve_y = make_sparsax_solve(admittance)
            self.transpose_solve = partial(_direct_adjoint, make_sparsax_solve(admittance.conj().T))
        elif linear_solver == 'spineax_cudss':
            cudss = load_spineax_cudss()

            def factorize(matrix):
                matrix = matrix.tocsr()
                matrix.sort_indices()
                coefficients = jnp.asarray(matrix.data)
                analysis = cudss.analyze(coefficients, jnp.asarray(matrix.indptr, dtype=jnp.int32),
                                         jnp.asarray(matrix.indices, dtype=jnp.int32),
                                         mtype_id='general', mview_id='full')
                return cudss.factorize(analysis, coefficients)

            factor = factorize(admittance)
            hermitian_factor = factorize(admittance.conj().T)

            def solve_cudss(factor, rhs):
                # SpineAX's eager FFI implementation calls jit itself. Keep
                # that kernel compiled when debugging the PF equations eagerly.
                with jax.disable_jit(False):
                    return cudss.solve(factor, rhs)

            self.solve_y = partial(solve_cudss, factor)
            self.transpose_solve = partial(_direct_adjoint, partial(solve_cudss, hermitian_factor))
        else:
            self.solve_y = partial(_solve_sparse_y_native, self.Y_sparse_jax, linear_solver=linear_solver)
            self.transpose_solve = native_adjoint

    def zbus_pf_jax_imp(self, *, S_PQ_wye: jax.Array, S_PQ_del: jax.Array, method='implicit'):
        """Return physical V, slack A/kVA, line A/kVA, and convergence diagnostics."""
        power_kVA = S_PQ_wye / 1000

        def step(voltage):
            current = _current(voltage, power_kVA)
            if self.power_flow == 'explicit_zbus':
                return self.no_load + self.solve_y(current)
            return self.solve_y(self.source_current + current)

        if method == 'unrolled':
            voltage = jax.lax.fori_loop(0, 20, lambda _, voltage: step(voltage), self.no_load)
            iterations = jnp.int32(20)
            change = jnp.max(jnp.abs(step(voltage) - voltage))
        else:
            def iteration(carry):
                previous, _, count = carry
                voltage = step(previous)
                return voltage, jnp.max(jnp.abs(voltage - previous)), count + 1

            voltage, change, iterations = jax.lax.while_loop(
                lambda carry: (carry[1] > self.tol_v) & (carry[2] < self.N_iter), iteration,
                (self.no_load, jnp.float64(jnp.inf), jnp.int32(0)),
            )
        current = _current(voltage, power_kVA)
        current_scale = self.admittance_magnitudes @ jnp.abs(voltage) + jnp.abs(self.source_current) + jnp.abs(current)
        current_residual = jnp.max(jnp.abs(self.Y_sparse_jax @ voltage - self.source_current - current) / jnp.maximum(current_scale, 1.0))
        if method == 'implicit':
            converged = (change <= self.tol_v) & (current_residual <= self.tol_i)
            voltage_real = attach_implicit_vjp(
                partial(_fixed_point_residual, self.solve_y), self.transpose_solve,
                jax.lax.stop_gradient(_complex_primal_to_real(voltage)),
                power_kVA, self.no_load, (), converged, 1e-9, 1e-12,
            )
            voltage = _real_to_complex_primal(voltage_real)
        physical_voltage = jnp.concatenate([self.source_voltage, voltage]) * self.voltage_bases
        source_current = self.source_admittance @ physical_voltage[:3] + self.source_to_load_admittance @ physical_voltage[3:]
        source_power = physical_voltage[:3] * jnp.conj(source_current) / 1000
        line_current = (self.branch_current @ physical_voltage).reshape(-1, 3)
        line_power = physical_voltage[self.branch_voltage_indices] * jnp.conj(line_current) / 1000
        return physical_voltage, change, current_residual, source_current, source_power, line_current, line_power, iterations


def create_ieee8500_feeder(*, num_meters, seed, v_min, v_max, i_limit, feeder_base_load_scale,
                           meter_to_bus, distribution_power_flow, distribution_linear_solver):
    """Map meters to the original load conductors without ABC padding."""
    from sageflex.networks.distribution import FeederModel

    model = IEEE8500PowerFlow(distribution_power_flow, distribution_linear_solver)
    placement = model.case['placement']
    chosen = np.asarray([index if index is not None else -1 for index in meter_to_bus], dtype=np.int32)
    missing = chosen == -1
    chosen[missing] = np.random.RandomState(seed).choice(placement, missing.sum(), replace=int(missing.sum()) > len(placement))
    power = jnp.asarray(model.case['native_power_va']) * feeder_base_load_scale
    return FeederModel(
        network_name='ieee8500', feeder_base_load_scale=feeder_base_load_scale,
        v_min=v_min, v_max=v_max, line_amp_limit=i_limit, pf_model=model,
        base_sl=power, base_sw=power, base_sd=jnp.zeros_like(power), v_slack=model.Vslack_ph,
        bus_voltage_base_V=model.voltage_bases[3:],
        agent_net_indices=jnp.asarray(chosen), agent_is_wye=jnp.ones(num_meters, jnp.float32),
        agent_is_del=jnp.zeros(num_meters, jnp.float32),
        agent_connection_type=jnp.asarray((model.phase_ids[chosen] + 1) / 6, jnp.float32),
        energised_phase_indices=jnp.asarray(model.case['voltage_limit_indices'], jnp.int32),
        fixed_demand_indices=jnp.asarray(placement, jnp.int32),
        phase_bus_indices=jnp.asarray(model.phase_bus_indices, jnp.int32),
        phase_ids=jnp.asarray(model.phase_ids, jnp.int32),
    )
