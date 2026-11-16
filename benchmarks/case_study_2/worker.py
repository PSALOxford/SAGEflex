"""One CS2 point: public PF, complete-output PF+gradient, and declared references."""

from pathlib import Path
import hashlib
import json
import resource
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy import sparse

from sageflex.networks import DistributionNetwork, TransmissionNetwork
from benchmarks.numerics.power_flow.measure import diagnostic_number, runtime_record, save_report
from benchmarks.numerics.power_flow.opendss_reference import OpenDSSReference
from benchmarks.case_study_2.batch_references import PandapowerBatchReference


def compact_reference(network, copies):
    """Check the frozen base OpenDSS point and original-coordinate copy equivalence."""
    from importlib.resources import files
    path = files('sageflex.data').joinpath('networks/ieee8500/network.npz')
    with np.load(str(path)) as archive:
        original = dict(archive)
    names = {str(name): row for row, name in enumerate(original['node_names'][3:])}
    rows = [names[str(name).split(':', 1)[-1]]
            for name in network.feeder.pf_model.case['node_names'][3:]]
    branch_rows = {str(name): row for row, name in enumerate(original['branch_names'])}
    branch_names = network.feeder.pf_model.case['branch_names']
    currents = np.abs(original['reference_branch_current_A'])[
        [branch_rows[str(name).split(':', 1)[-1]] for name in branch_names]].copy()
    if copies > 1:
        currents[0] *= copies
    return {
        'kind': 'frozen_OpenDSS_nominal' if copies == 1 else 'frozen_base_and_copy_equivalence',
        'voltage': np.abs(original['reference_voltage_pu'][3:])[rows],
        'source_p_kW': float(original['reference_source_power_kVA'][0]) * copies,
        'source_q_kVAr': float(original['reference_source_power_kVA'][1]) * copies,
        'source_power_absolute_tolerance_kVA': .002 * copies,
        'line_current_A': currents,
        'scope': 'Frozen-control original-conductor nominal reference; copies share a source reactor with Z/N. No live independent large-network solve or external gradient validation.',
        'reference_sha256': hashlib.sha256(Path(str(path)).read_bytes()).hexdigest(),
        'voltage_tolerance_pu': 5e-5,
    }


def prepare_network(job):
    """Resolve a fixed physical model and a common dimensionless PQ multiplier."""
    if job['kind'] == 'distribution':
        is_compact = job['network'].startswith('ieee8500')
        network = DistributionNetwork.create(
            network_name=job['network'], distribution_power_flow=job['power_flow'],
            distribution_linear_solver=job['solver'], distribution_derivative='implicit',
            feeder_base_load_scale=.2 if is_compact else 1.,
            native_adjoint_tolerance=job['native_adjoint_tolerance'],
            native_adjoint_regularization=job['native_adjoint_regularization'],
        )
        feeder = network.feeder
        wye, delta = feeder.base_sw / 1000, feeder.base_sd / 1000
        normalization = float(max(np.abs(np.asarray(wye)).sum() + np.abs(np.asarray(delta)).sum(), 1.))
        active = feeder.energised_phase_indices

        def solve(scale, state):
            if is_compact:
                return network.solve_pf(wye_load_kVA=wye * scale, solver_state=state)
            return network.solve_pf(wye_load_kVA=wye * scale, delta_load_kVA=delta * scale, solver_state=state)

        def objective(flow):
            return flow.substation_p_kW / normalization + .1 * flow.measurements.bus_voltage_pu[active].mean()

        model = feeder.pf_model
        dimensions = {'buses': len(model.bus_df), 'conductor_rows': len(feeder.base_sw),
                      'energised_conductors': len(active), 'line_rows': len(model.line_df),
                      'transformer_rows': len(model.transformer_df)}
        if is_compact:
            copies = 1 if job['network'] == 'ieee8500' else int(job['network'].split('_')[-1])
            reference = compact_reference(network, copies)
        else:
            external = OpenDSSReference(network)
            nominal_ok = external.solve()
            voltage = external.bus_voltage_pu().copy()
            step = 1e-3
            plus = external.objective(1 + step, normalization)
            plus_ok = bool(external.engine.Solution.Converged())
            minus = external.objective(1 - step, normalization)
            minus_ok = bool(external.engine.Solution.Converged())
            reference = {'kind': 'admittance_equivalent_OpenDSS', 'voltage': voltage,
                         'nominal_converged': nominal_ok, 'FD_converged': plus_ok and minus_ok,
                         'gradient': float((plus - minus) / (2 * step)) if np.isfinite(plus - minus) else None, 'voltage_tolerance_pu': 2e-5,
                         'scope': 'Same nodal admittance and constant-PQ wye/delta loads; controls off; not the original equipment/controller circuit.'}
        return network, solve, objective, dimensions, reference, normalization

    import pandapower.networks as cases
    source = getattr(cases, job['network'])()
    network = TransmissionNetwork.from_pandapower(source, case_name=job['network'],
        transmission_linear_solver=job['solver'],
        native_adjoint_tolerance=job['native_adjoint_tolerance'],
        native_adjoint_regularization=job['native_adjoint_regularization'])
    lookup = source._pd2ppc_lookups['bus'].copy()
    nominal_p, nominal_q = network.specified_power()
    normalization = float(max(np.abs(np.asarray(network.fixed_p_load_pu)).sum() * network.base_mva * 1000, 1.))
    count = len(network.fixed_demand_indices)

    def solve(scale, state):
        p, q = network.specified_power(jnp.full((count,), scale, dtype=jnp.float64))
        return network.solve_pf(p, q, solver_state=state, max_iterations=100, convergence_tolerance=1e-8)

    def objective(flow):
        return flow.substation_p_kW / normalization + .1 * flow.measurements.bus_voltage_pu.mean()

    external = PandapowerBatchReference({'network': source, 'max_iterations': 100, 'tolerance_mva': 1e-8})
    current_lookup = source._pd2ppc_lookups['bus']
    enabled = (lookup >= 0) & (lookup < len(nominal_p))
    rows = np.empty(len(nominal_p), dtype=int)
    rows[lookup[enabled]] = current_lookup[enabled]
    reference_y = external.ybus[rows][:, rows]
    coordinates = np.asarray(network.solver.Ybus_real_sparse.indices)
    coefficients = np.asarray(network.solver.Ybus_real_sparse.data) + 1j * np.asarray(network.solver.Ybus_imag_sparse.data)
    ours_y = sparse.coo_matrix((coefficients, (coordinates[:, 0], coordinates[:, 1])), shape=reference_y.shape).tocsr()
    y_error = float(np.max(np.abs((ours_y - reference_y).data), initial=0.) / max(1., np.max(np.abs(reference_y.data))))
    pq = np.asarray(network.pq_idx)
    ref_power = external.nominal_power[rows]
    non_slack = np.r_[np.asarray(network.pv_idx), np.asarray(network.pq_idx)]
    p_error = float(np.max(np.abs(np.asarray(nominal_p) - ref_power.real)[non_slack], initial=0.))
    q_error = float(np.max(np.abs(np.asarray(nominal_q)[pq] - ref_power.imag[pq]), initial=0.))
    initial_voltage = np.asarray(network.solver.V_mag_base) * np.exp(1j * np.asarray(network.solver.Theta_base))
    initial_voltage_error = float(np.max(np.abs(initial_voltage - external.voltage_initial[rows])))
    from pandapower.pypower.newtonpf import newtonpf
    demand = (external.ppci['bus'][:, 2] + 1j * external.ppci['bus'][:, 3]) / external.ppci['baseMVA']

    def reference_solve(scale):
        voltage, success, *_ = newtonpf(
            external.ybus, external.nominal_power + (1 - scale) * demand,
            external.voltage_initial.copy(), external.ref, external.pv, external.pq,
            external.ppci, external.options,
        )
        current = external.ybus @ voltage
        slack_p = (voltage * np.conj(current)).real[external.ref].sum() * external.ppci['baseMVA'] * 1000
        loss = slack_p / normalization + .1 * np.abs(voltage[rows]).mean()
        return voltage[rows], bool(success), float(loss), float(slack_p)

    voltage, ok, _, power = reference_solve(1.)
    _, plus_ok, plus, _ = reference_solve(1.001)
    _, minus_ok, minus, _ = reference_solve(.999)
    reference = {'kind': 'consistent_ppci_pandapower_NR', 'voltage': np.abs(voltage),
                 'complex_voltage': voltage, 'source_p_kW': power if np.isfinite(power) else None,
                 'gradient': (plus - minus) / .002 if np.isfinite(plus - minus) else None,
                 'nominal_converged': ok, 'FD_converged': plus_ok and minus_ok,
                 'admittance_scaled_error': y_error, 'non_slack_P_error_pu': p_error, 'PQ_Q_error_pu': q_error,
                 'initial_voltage_error_pu': initial_voltage_error,
                 'voltage_tolerance_pu': 2e-5,
                 'scope': 'One internal ppci ordering, explicit auxiliary-bus mapping, fixed PQ/PV/slack NR; 100 iterations and1e-8 pu; no Q-limit switching.'}
    dimensions = {'buses': len(network.bus_ids), 'conductor_rows': len(network.bus_ids), 'branches': len(network.branch_from)}
    return network, solve, objective, dimensions, reference, normalization


def status_summary(flow):
    return {'converged_count': int(np.asarray(flow.status.converged).sum()),
            'iterations_max': int(np.asarray(flow.status.iterations).max()),
            'residual_max': diagnostic_number(np.asarray(flow.status.residual).max()),
            'finite_voltage': bool(np.isfinite(np.asarray(flow.measurements.bus_voltage_pu)).all()),
            'finite_source_power': bool(np.isfinite(np.asarray(flow.substation_p_kW)).all()),
            'finite_measurements': all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves(flow.measurements))}


def run(job, path):
    started = time.perf_counter()
    network, solve, objective, dimensions, reference, normalization = prepare_network(job)
    voltage_reference = reference.pop('voltage')
    complex_reference = reference.pop('complex_voltage', None)
    current_reference = reference.pop('line_current_A', None)
    physical_inputs = (network.feeder.base_sw, network.feeder.base_sd) if job['kind']=='distribution' else network.specified_power()
    digest = hashlib.sha256()
    for array in physical_inputs:
        array = np.asarray(array);digest.update(str((array.shape, str(array.dtype))).encode());digest.update(array.tobytes())
    report = {'job': job, 'dimensions': dimensions, 'reference': reference, 'worker_interpreter': sys.executable,
              'nominal_input_sha256': digest.hexdigest(),
              'setup_and_reference_seconds': time.perf_counter() - started,
              'normalization_kVA_or_kW': normalization, 'phase': 'setup_complete',
              'protocol': {'batch': 'identical nominal points; independent solver states',
                           'warmups': job['warmups'], 'repeats': job['repeats'],
                           'derivative': 'implicit root derivative',
                           'adjoint': 'approximate native Krylov' if job['solver'].startswith('native_') else 'complete direct KLU/cuDSS',
                           'native_backward_tolerance': job['native_adjoint_tolerance'] if job['solver'].startswith('native_') else None,
                           'native_backward_regularization': job['native_adjoint_regularization'] if job['solver'].startswith('native_') else None,
                           'linear_solver_used_in_forward': job['power_flow'] != 'explicit_zbus',
                           'objective': 'normalized slack P +0.1 mean energized voltage',
                           'synchronized_output': 'complete PowerFlowOutput for both PF and PF+gradient',
                           'memory': 'JAX allocator lifetime peak; process RSS lifetime peak. Parent NVML sampling separately covers external GPU allocations.'}}
    if job['kind']=='distribution':
        model = network.feeder.pf_model
        report['forward_controls'] = {'iteration_budget': model.N_iter,
            'voltage_change_tolerance': model.tol_v, 'current_residual_tolerance': model.tol_i,
            'tolerance_coordinates': 'normalized conductor voltage and scaled current residual' if job['network'].startswith('ieee8500') else 'volts and amperes',
            'feeder_load_scale': network.feeder.feeder_base_load_scale}
    else:
        solver = network.solver
        report['forward_controls'] = {'iteration_budget':100,'mismatch_tolerance_pu':1e-8,
            'newton_damping':solver.newton_damping,'gmres_tol':solver.gmres_tol,
            'gmres_atol':solver.gmres_atol,'gmres_maxiter':solver.gmres_maxiter,
            'gmres_restart':solver.gmres_restart,'block_regularization':solver.block_reg}
    scales = jax.device_put(jnp.ones(job['batch_size'], jnp.float64))

    def initial_state():
        return jax.tree.map(lambda leaf: jnp.broadcast_to(leaf, (job['batch_size'], *leaf.shape)), network.initial_solver_state())

    forward = jax.jit(jax.vmap(solve))
    begin = time.perf_counter();compiled = forward.lower(scales, initial_state()).compile()
    report['forward_compile_seconds'] = time.perf_counter() - begin
    state = initial_state()
    begin = time.perf_counter();flow = jax.block_until_ready(compiled(scales, state));state = flow.solver_state
    report['forward_first_execute_seconds'] = time.perf_counter() - begin
    initial_status = status_summary(flow)
    warm = []
    for _ in range(job['warmups']):
        flow = jax.block_until_ready(compiled(scales, state));state = flow.solver_state;warm.append(status_summary(flow))
    seconds, statuses = [], []
    for _ in range(job['repeats']):
        begin = time.perf_counter();flow = compiled(scales, state);jax.block_until_ready(flow)
        seconds.append(time.perf_counter() - begin);state = flow.solver_state;statuses.append(status_summary(flow))
    active = np.asarray(network.feeder.energised_phase_indices) if job['kind'] == 'distribution' else np.arange(dimensions['buses'])
    error = float(np.max(np.abs(np.asarray(flow.measurements.bus_voltage_pu)[:, active] - voltage_reference[active])))
    model_matches = all(reference.get(name, 0.) <= 1e-10 for name in ('admittance_scaled_error', 'non_slack_P_error_pu', 'PQ_Q_error_pu', 'initial_voltage_error_pu'))
    valid_forward = all(s['converged_count'] == job['batch_size'] and s['finite_voltage'] and s['finite_source_power'] and s['finite_measurements'] for s in [initial_status, *warm, *statuses])
    valid_forward = bool(valid_forward and error <= reference['voltage_tolerance_pu'] and model_matches and reference.get('nominal_converged', True))
    report['forward'] = {'seconds': seconds, 'median_seconds': float(np.median(seconds)), 'statuses': statuses,
                         'first_execute_status': initial_status, 'warmup_statuses': warm,
                         'max_voltage_error_pu': diagnostic_number(error), 'valid': valid_forward}
    if complex_reference is not None:
        complex_voltage = np.asarray(flow.measurements.bus_voltage_pu) * np.exp(1j * np.asarray(flow.measurements.bus_angle_rad))
        complex_error = float(np.max(np.abs(complex_voltage - complex_reference)))
        report['forward']['max_complex_voltage_error_pu'] = diagnostic_number(complex_error)
        report['forward']['valid'] &= bool(complex_error <= 2e-5)
    if reference.get('source_p_kW') is not None:
        report['forward']['max_source_P_error_kW'] = diagnostic_number(np.max(np.abs(np.asarray(flow.substation_p_kW) - reference['source_p_kW'])))
    if current_reference is not None:
        current = np.asarray(flow.measurements.line_current_A)
        report['forward']['max_line_current_error_A'] = diagnostic_number(np.max(np.abs(current - current_reference)))
        report['forward']['max_source_Q_error_kVAr'] = diagnostic_number(np.max(np.abs(np.asarray(flow.substation_q_kVAr) - reference['source_q_kVAr'])))
        report['forward']['frozen_currents_match'] = bool(np.allclose(current, current_reference, atol=3e-4, rtol=3e-4))
        report['forward']['valid'] &= report['forward']['frozen_currents_match']
        powers = np.stack((np.asarray(flow.substation_p_kW),np.asarray(flow.substation_q_kVAr)),axis=-1)
        report['forward']['frozen_source_power_matches'] = bool(np.allclose(
            powers, [reference['source_p_kW'],reference['source_q_kVAr']],
            atol=reference['source_power_absolute_tolerance_kVA'],rtol=1e-5))
        report['forward']['valid'] &= report['forward']['frozen_source_power_matches']
    report['memory_after_forward'] = jax.devices()[0].memory_stats() if jax.default_backend() == 'gpu' else None
    report['host_peak_RSS_after_forward_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    report['runtime'] = runtime_record()
    report['phase'] = 'forward_complete';save_report(path, report)

    def loss(scale, solver_state):
        solved = solve(scale, solver_state)
        return objective(solved), solved

    derivative = jax.jit(jax.vmap(jax.value_and_grad(loss, has_aux=True)))
    begin = time.perf_counter();gradient_program = derivative.lower(scales, initial_state()).compile()
    report['gradient_compile_seconds'] = time.perf_counter() - begin
    begin = time.perf_counter()
    ((objective_values, flow), gradient) = jax.block_until_ready(gradient_program(scales, initial_state()));state = flow.solver_state
    report['gradient_first_execute_seconds'] = time.perf_counter() - begin
    initial_status = status_summary(flow)
    initial_status.update(finite_gradient=bool(np.isfinite(np.asarray(gradient)).all()),
                          finite_objective=bool(np.isfinite(np.asarray(objective_values)).all()))
    warm = []
    for _ in range(job['warmups']):
        ((objective_values, flow), gradient) = jax.block_until_ready(gradient_program(scales, state));state = flow.solver_state
        status = status_summary(flow)
        status.update(finite_gradient=bool(np.isfinite(np.asarray(gradient)).all()),
                      finite_objective=bool(np.isfinite(np.asarray(objective_values)).all()));warm.append(status)
    seconds, statuses = [], []
    for _ in range(job['repeats']):
        begin = time.perf_counter();computed = gradient_program(scales, state);jax.block_until_ready(computed)
        seconds.append(time.perf_counter() - begin);((objective_values, flow), gradient) = computed;state = flow.solver_state
        status = status_summary(flow)
        status.update(finite_gradient=bool(np.isfinite(np.asarray(gradient)).all()),
                      finite_objective=bool(np.isfinite(np.asarray(objective_values)).all()));statuses.append(status)
    plus = jax.block_until_ready(compiled(scales + .001, initial_state()))
    minus = jax.block_until_ready(compiled(scales - .001, initial_state()))
    difference = np.asarray((jax.vmap(objective)(plus) - jax.vmap(objective)(minus)) / .002)
    gradient = np.asarray(gradient)
    finite = bool(np.isfinite(gradient).all() and np.isfinite(difference).all())
    gradient_error = float(np.max(np.abs(gradient - difference) / np.maximum(1., np.abs(difference)))) if finite else None
    external_error = float(np.max(np.abs(gradient - reference['gradient'])) / max(1., abs(reference['gradient']))) if reference.get('gradient') is not None and finite else None
    gradient_valid = bool(report['forward']['valid'] and finite and gradient_error <= .005 and np.all(plus.status.converged) and np.all(minus.status.converged)
                          and all(s['converged_count'] == job['batch_size'] and s['finite_gradient'] and s['finite_objective'] and s['finite_voltage'] and s['finite_source_power'] and s['finite_measurements'] for s in [initial_status, *warm, *statuses])
                          and ('gradient' not in reference or external_error is not None and external_error <= .005 and reference['FD_converged']))
    report['gradient'] = {'seconds': seconds, 'median_seconds': float(np.median(seconds)), 'statuses': statuses,
                          'first_execute_status': initial_status, 'warmup_statuses': warm,
                          'FD_plus_status': status_summary(plus), 'FD_minus_status': status_summary(minus),
                          'finite': finite, 'internal_FD_scaled_error': gradient_error,
                          'independent_FD_scaled_error': external_error, 'valid': gradient_valid,
                          'FD_step': .001, 'scaled_error_tolerance': .005}
    report['gradient']['differences'] = {
        'AD': [diagnostic_number(x) for x in gradient],
        'internal_FD': [diagnostic_number(x) for x in difference],
        'AD_minus_internal_FD': [diagnostic_number(x) for x in gradient - difference],
        'absolute_internal_difference': [diagnostic_number(x) for x in np.abs(gradient - difference)],
        'relative_internal_difference': [diagnostic_number(x) for x in np.abs(gradient - difference) / np.maximum(np.abs(difference), 1e-12)],
        'independent_FD': reference.get('gradient'),
        'AD_minus_independent_FD': [diagnostic_number(x) for x in gradient - reference['gradient']] if reference.get('gradient') is not None else None,
        'absolute_independent_difference': [diagnostic_number(x) for x in np.abs(gradient - reference['gradient'])] if reference.get('gradient') is not None else None,
        'relative_independent_difference': [diagnostic_number(x) for x in np.abs(gradient - reference['gradient']) / max(abs(reference['gradient']), 1e-12)] if reference.get('gradient') is not None else None,
        'relative_error_denominator_floor': 1e-12,
        'units': 'derivative of normalized slack-P/voltage objective with respect to dimensionless load multiplier',
    }
    fd_sweep = []
    for step in (.01, .0001):
        positive = jax.block_until_ready(compiled(scales + step, initial_state()))
        negative = jax.block_until_ready(compiled(scales - step, initial_state()))
        estimate = np.asarray((jax.vmap(objective)(positive) - jax.vmap(objective)(negative)) / (2 * step))
        fd_sweep.append({'step':step, 'FD':[diagnostic_number(x) for x in estimate],
            'AD_minus_FD':[diagnostic_number(x) for x in gradient-estimate],
            'relative_difference':[diagnostic_number(x) for x in np.abs(gradient-estimate)/np.maximum(np.abs(estimate),1e-12)],
            'plus_status':status_summary(positive),'minus_status':status_summary(negative)})
    report['gradient']['additional_internal_FD_steps'] = fd_sweep
    report['memory_after_gradient'] = jax.devices()[0].memory_stats() if jax.default_backend() == 'gpu' else None
    report['host_peak_RSS_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    report['runtime'] = runtime_record();report['phase'] = 'complete';save_report(path, report)


if __name__ == '__main__':
    job_path = Path(sys.argv[1]);run(json.loads(job_path.read_text()), job_path.with_suffix('.report.json'))
