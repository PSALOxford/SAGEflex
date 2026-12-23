"""IEEE8500 Z-bus on its original, unpadded conductor coordinates.

The frozen OpenDSS admittance includes transformers, regulators and capacitors.
Voltages use each conductor's nominal base; powers are consumption-positive kVA.
This is the compact nonlinear model used in GradMA, not a reduced feeder.
"""

from functools import partial
from copy import copy
from importlib.resources import files

import jax
import jax.numpy as jnp
from jax.experimental.sparse import BCOO, BCSR
from jax.scipy.sparse.linalg import bicgstab, gmres
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import splu

from sageflex.networks.implicit import (
    attach_implicit_vjp, solve_krylov_adjoint,
)
from sageflex.networks.distribution_jacobian import make_distribution_adjoint
from sageflex.networks.linear_solvers import (
    DIRECT_LINEAR_SOLVERS,
    bind_cudss_factor_cache,
    copy_cudss_factor_to_device, load_spineax_cudss, make_cudss_solve, make_sparsax_solve,
)
from sageflex.networks.fixed_admittance import factor_admittance
from sageflex.networks.Network_3ph_pf_jax import (
    _complex_primal_to_real,
    _real_to_complex_primal,
    _solve_sparse_y_native,
)
from sageflex.networks.precision import require_power_flow_x64


def feeder_node_maps(node_names, num_feeders):
    """Map original IEEE8500 nodes to joined nodes, including source and HV.

    Returns integer indices shaped ``(num_feeders, len(node_names))``. The
    first three nodes are the shared slack source. To map a non-slack meter
    index ``i`` on feeder ``f``, use ``maps[f, i + 3] - 3``.
    This is a build-time NumPy operation; it does not construct a solver.
    """
    original = np.arange(len(node_names))
    if num_feeders == 1:
        return original[None, :]
    hv = np.flatnonzero(np.char.startswith(node_names, 'HVMV_SUB_HSB.'))
    private = np.setdiff1d(original, np.r_[0:3, hv])
    maps = []
    for feeder in range(num_feeders):
        mapped = np.empty_like(original)
        mapped[:3], mapped[hv] = np.arange(3), np.arange(3, 6)
        mapped[private] = 6 + feeder * len(private) + np.arange(len(private))
        maps.append(mapped)
    return np.asarray(maps)


def _join_feeders(case, admittance, branch_current, network_name):
    """Stamp one shared source reactor and N downstream IEEE8500 circuits.

    Merging N source/HV stamps gives the shared reactor impedance Z/N.
    No transformer, regulator, capacitor or downstream line is rescaled.
    """
    num_feeders = 1 if network_name == 'ieee8500' else int(network_name.removeprefix('ieee8500_multi_'))
    node_maps = feeder_node_maps(case['node_names'], num_feeders)
    num_feeders = len(node_maps)
    if num_feeders == 1:
        return case, admittance, branch_current
    phase_maps = node_maps[:, 3:] - 3
    hv = np.flatnonzero(np.char.startswith(case['node_names'], 'HVMV_SUB_HSB.'))
    shared = np.r_[0:3, hv]
    private = np.setdiff1d(np.arange(len(case['node_names'])), shared)
    node_count = int(node_maps.max()) + 1
    non_slack_count = node_count - 3

    coefficients = admittance.tocoo()
    rows = np.concatenate([mapped[coefficients.row] for mapped in phase_maps])
    columns = np.concatenate([mapped[coefficients.col] for mapped in phase_maps])
    joined_y = sparse.coo_matrix((np.tile(coefficients.data, num_feeders), (rows, columns)),
                                 shape=(non_slack_count, non_slack_count)).tocsr()

    joined = {}
    for name in ('node_names', 'node_conductors', 'voltage_bases'):
        joined[name] = np.empty(node_count, dtype=case[name].dtype if name != 'node_names' else object)
        for feeder, mapped in enumerate(node_maps):
            joined[name][mapped] = case[name]
            if name == 'node_names':
                joined[name][mapped[private]] = [f'feeder_{feeder}:{node}' for node in case[name][private]]
    for name in ('native_power_va', 'normalized_rhs'):
        joined[name] = np.zeros(non_slack_count, dtype=np.complex128)
        for mapped in phase_maps:
            joined[name][mapped] += case[name]
    joined['no_load'] = splu(joined_y.tocsc()).solve(joined['normalized_rhs'])
    joined['source_voltage'] = case['source_voltage']
    joined['source_admittance'] = case['source_admittance'] * num_feeders
    joined['source_to_load_admittance'] = np.zeros((3, non_slack_count), dtype=np.complex128)
    joined['source_to_load_admittance'][:, phase_maps[0]] = case['source_to_load_admittance'] * num_feeders

    # The source-to-HV branch is shared. Its current operator scales with 1/Z.
    upstream_branch, = np.flatnonzero(case['branch_names'] == 'Reactor.hvmv_sub_hsb')
    private_branches = np.delete(np.arange(len(case['branch_names'])), upstream_branch)
    branch_groups = [np.asarray([upstream_branch]), *[private_branches] * num_feeders]
    branch_maps = [node_maps[0], *node_maps]
    current_operators = []
    for group, mapped in zip(branch_groups, branch_maps, strict=True):
        operator = branch_current[(group[:, None] * 3 + np.arange(3)).ravel()].tocoo()
        current_operators.append(sparse.coo_matrix((operator.data, (operator.row, mapped[operator.col])),
                                                  shape=(len(group) * 3, node_count)).tocsr())
    current_operators[0] *= num_feeders
    joined_current = sparse.vstack(current_operators, format='csr')
    joined['placement'] = np.concatenate([mapped[case['placement']] for mapped in phase_maps])
    joined['voltage_limit_indices'] = np.unique(np.concatenate([
        mapped[case['voltage_limit_indices']] for mapped in phase_maps]))
    joined['branch_names'] = np.asarray([case['branch_names'][upstream_branch], *[
        f'feeder_{feeder}:{name}' for feeder in range(num_feeders) for name in case['branch_names'][private_branches]]])
    joined['branch_voltage_indices'] = np.concatenate([
        mapped[case['branch_voltage_indices'][group]]
        for group, mapped in zip(branch_groups, branch_maps, strict=True)])

    # Preserve the original within-feeder layout and tile copies below the HV.
    hv_bus = case['node_bus'][hv[0]]
    private_buses = np.setdiff1d(np.arange(len(case['bus_names'])), [0, hv_bus])
    bus_maps = []
    bus_count = 2 + num_feeders * len(private_buses)
    for name in ('bus_names', 'bus_positions', 'bus_directions', 'bus_primary_phase'):
        joined[name] = np.empty((bus_count, *case[name].shape[1:]),
                                dtype=object if name == 'bus_names' else case[name].dtype)
    joined['node_bus'] = np.empty(node_count, dtype=np.int32)
    width, height = np.ptp(case['bus_positions'], axis=0)
    tile_columns = num_feeders if num_feeders <= 3 else int(np.ceil(np.sqrt(num_feeders)))
    for feeder, mapped in enumerate(node_maps):
        buses = np.empty(len(case['bus_names']), dtype=np.int32)
        buses[0], buses[hv_bus] = 0, 1
        buses[private_buses] = 2 + feeder * len(private_buses) + np.arange(len(private_buses))
        bus_maps.append(buses)
        for name in ('bus_names', 'bus_positions', 'bus_directions', 'bus_primary_phase'):
            joined[name][buses] = case[name]
        joined['bus_names'][buses[private_buses]] = [f'feeder_{feeder}:{name}' for name in case['bus_names'][private_buses]]
        row, column = divmod(feeder, tile_columns)
        row_size = min(tile_columns, num_feeders - row * tile_columns)
        offset = np.asarray([(column + (tile_columns - row_size) / 2) * width * 1.25,
                             -row * height * 1.25])
        joined['bus_positions'][buses[private_buses]] += offset
        joined['node_bus'][mapped] = buses[case['node_bus']]
    center = (tile_columns - 1) * width * .625 + np.mean(case['bus_positions'][:, 0])
    top = np.max(case['bus_positions'][:, 1])
    joined['bus_positions'][:2] = [[center, top + .35 * height], [center, top + .15 * height]]
    joined['line_bus_pairs'] = np.concatenate([
        buses[case['line_bus_pairs'][group]]
        for group, buses in zip(branch_groups, [bus_maps[0], *bus_maps], strict=True)])
    joined['transformer_bus_pairs'] = np.concatenate([buses[case['transformer_bus_pairs']] for buses in bus_maps])
    return joined, joined_y, joined_current


def _current(voltage, power_kVA):
    return -jnp.conj(power_kVA / voltage)


def _fixed_point_residual(solve_admittance, voltage_real, power_kVA, no_load_voltage):
    voltage = _real_to_complex_primal(voltage_real)
    return voltage_real - _complex_primal_to_real(no_load_voltage + solve_admittance(_current(voltage, power_kVA)))


def _physical_kcl(admittance, voltage_real, power_kVA, source_current):
    voltage = _real_to_complex_primal(voltage_real)
    return _complex_primal_to_real(admittance @ voltage - source_current - _current(voltage, power_kVA))


class IEEE8500PowerFlow:
    """Host-loaded constants for the compact IEEE8500 fixed-point equation."""

    def __init__(
        self, power_flow, linear_solver, *,
        native_adjoint_tolerance,
        native_adjoint_regularization,
        network_name='ieee8500',
    ):
        require_power_flow_x64()
        directory = files('sageflex.networks').joinpath('cases/ieee8500')
        with np.load(str(directory.joinpath('network.npz'))) as archive:
            self.case = dict(archive)
        admittance = sparse.csr_matrix(sparse.load_npz(str(directory.joinpath('y_normalized.npz'))))
        branch_current = sparse.csr_matrix(sparse.load_npz(str(directory.joinpath('branch_current.npz'))))
        self.case, admittance, branch_current = _join_feeders(
            self.case, admittance, branch_current, network_name)
        admittance.sum_duplicates()
        self.Y_sparse_jax = BCSR.from_scipy_sparse(admittance)
        # Forward residuals and line telemetry repeatedly multiply fixed sparse
        # operators. Bind their row coordinates once, before tracing a rollout.
        self.kcl_admittance = self.Y_sparse_jax.to_bcoo()
        self.admittance_magnitudes = BCOO(
            (jnp.abs(self.kcl_admittance.data), self.kcl_admittance.indices),
            shape=admittance.shape, indices_sorted=self.kcl_admittance.indices_sorted,
            unique_indices=self.kcl_admittance.unique_indices)
        self.no_load = jnp.asarray(self.case['no_load'])
        self.source_current = jnp.asarray(self.case['normalized_rhs'])
        self.voltage_bases = jnp.asarray(self.case['voltage_bases'])
        self.source_voltage = jnp.asarray(self.case['source_voltage'])
        self.source_admittance = jnp.asarray(self.case['source_admittance'])
        self.source_to_load_admittance = jnp.asarray(self.case['source_to_load_admittance'])
        self.branch_current = BCOO.from_scipy_sparse(branch_current)
        self.branch_voltage_indices = jnp.asarray(self.case['branch_voltage_indices'])
        self.power_flow = power_flow
        self.linear_solver = linear_solver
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
        self.adjoint_factor_cache = None
        native_solve = gmres if linear_solver == 'native_gmres' else bicgstab
        native_adjoint = partial(
            solve_krylov_adjoint, partial(native_solve, maxiter=500),
            relative_tolerance=native_adjoint_tolerance,
            regularization=native_adjoint_regularization,
        )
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
            self.transpose_solve = partial(
                solve_krylov_adjoint,
                partial(native_solve, maxiter=100),
                relative_tolerance=native_adjoint_tolerance,
                regularization=native_adjoint_regularization,
            )
        elif linear_solver in ('sparsax_klu', 'native_lu'):
            self.solve_y = (factor_admittance(admittance) if linear_solver == 'native_lu'
                            else make_sparsax_solve(admittance))
            self.transpose_solve, self.adjoint_factor_cache = make_distribution_adjoint(
                admittance, _current, phases_per_block=1, linear_solver=linear_solver,
                return_fixed_point_adjoint=linear_solver != "native_lu")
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

            self.cudss = cudss
            self.y_factor = factorize(admittance)
            self.y_transpose_factor = factorize(admittance.T)
            self.solve_y = make_cudss_solve(self.y_factor, self.y_transpose_factor)
            self.transpose_solve, self.adjoint_factor_cache = make_distribution_adjoint(
                admittance, _current, phases_per_block=1, linear_solver=linear_solver,
                device_id=self.y_factor.device_id, return_fixed_point_adjoint=True)
        else:
            self.solve_y = partial(_solve_sparse_y_native, self.Y_sparse_jax, linear_solver=linear_solver)
            self.transpose_solve = native_adjoint

    def to_device(self, device):
        """Bind local cuDSS factors without rereading or copying host topology."""
        if self.linear_solver != "spineax_cudss":
            return self
        if self.y_factor.device_id == device.local_hardware_id:
            return self
        replica = copy(self)
        replica.y_factor = copy_cudss_factor_to_device(self.y_factor, device)
        replica.y_transpose_factor = copy_cudss_factor_to_device(self.y_transpose_factor, device)
        replica.solve_y = make_cudss_solve(replica.y_factor, replica.y_transpose_factor)
        admittance = sparse.csr_matrix((np.asarray(self.Y_sparse_jax.data),
            np.asarray(self.Y_sparse_jax.indices), np.asarray(self.Y_sparse_jax.indptr)),
            shape=(self.Y_sparse_jax.shape[0], self.Y_sparse_jax.shape[1]))
        replica.transpose_solve, replica.adjoint_factor_cache = make_distribution_adjoint(
            admittance, _current, phases_per_block=1, linear_solver=replica.linear_solver,
            device_id=device.local_hardware_id, return_fixed_point_adjoint=True)
        return replica

    def zbus_pf_jax_imp(self, *, S_PQ_wye: jax.Array, S_PQ_del: jax.Array, method='implicit', adjoint_diagnostic=None):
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
        current_residual = jnp.max(jnp.abs(self.kcl_admittance @ voltage - self.source_current - current) / jnp.maximum(current_scale, 1.0))
        if method == 'implicit':
            converged = (change <= self.tol_v) & (current_residual <= self.tol_i)
            if self.adjoint_factor_cache is not None:
                power_kVA = bind_cudss_factor_cache(self.adjoint_factor_cache, power_kVA)
            if self.linear_solver == "native_lu":
                residual, context = partial(_physical_kcl, self.kcl_admittance), self.source_current
            else:
                residual, context = partial(_fixed_point_residual, self.solve_y), self.no_load
            voltage_real = attach_implicit_vjp(
                residual, self.transpose_solve,
                jax.lax.stop_gradient(_complex_primal_to_real(voltage)),
                power_kVA, context,
                (converged, self.adjoint_factor_cache) if self.linear_solver in DIRECT_LINEAR_SOLVERS else (), converged,
                adjoint_diagnostic,
            )
            voltage = _real_to_complex_primal(voltage_real)
        physical_voltage = jnp.concatenate([self.source_voltage, voltage]) * self.voltage_bases
        source_current = self.source_admittance @ physical_voltage[:3] + self.source_to_load_admittance @ physical_voltage[3:]
        source_power = physical_voltage[:3] * jnp.conj(source_current) / 1000
        line_current = (self.branch_current @ physical_voltage).reshape(-1, 3)
        line_power = physical_voltage[self.branch_voltage_indices] * jnp.conj(line_current) / 1000
        return physical_voltage, change, current_residual, source_current, source_power, line_current, line_power, iterations


def create_ieee8500_feeder(*, network_name, num_meters, seed, v_min, v_max, i_limit, feeder_base_load_scale,
                           meter_to_bus, distribution_power_flow, distribution_linear_solver,
                           native_adjoint_tolerance,
                           native_adjoint_regularization):
    """Map meters to the original load conductors without ABC padding."""
    from sageflex.networks.distribution import FeederModel

    model = IEEE8500PowerFlow(
        distribution_power_flow, distribution_linear_solver, network_name=network_name,
        native_adjoint_tolerance=native_adjoint_tolerance,
        native_adjoint_regularization=native_adjoint_regularization,
    )
    placement = model.case['placement']
    chosen = np.asarray([index if index is not None else -1 for index in meter_to_bus], dtype=np.int32)
    missing = chosen == -1
    chosen[missing] = np.random.RandomState(seed).choice(placement, missing.sum(), replace=int(missing.sum()) > len(placement))
    power = jnp.asarray(model.case['native_power_va']) * feeder_base_load_scale
    return FeederModel(
        network_name=network_name, feeder_base_load_scale=feeder_base_load_scale,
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
