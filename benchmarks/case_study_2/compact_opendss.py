"""OpenDSS equivalent of the compact IEEE8500 conductor-coordinate model."""

import numpy as np
from scipy import sparse


def compact_reference_setup(network):
    """Recover physical siemens from the two-sided 1 kVA normalization."""
    feeder = network.feeder
    model = feeder.pf_model
    case = model.case
    bases = np.asarray(case['voltage_bases'])
    normalized = sparse.csr_matrix((np.asarray(model.Y_sparse_jax.data),
        np.asarray(model.Y_sparse_jax.indices), np.asarray(model.Y_sparse_jax.indptr)),
        shape=model.Y_sparse_jax.shape)
    inverse_bases = sparse.diags(1 / bases[3:])
    load_admittance = 1000 * inverse_bases @ normalized @ inverse_bases
    source_to_load = sparse.csr_matrix(case['source_to_load_admittance'])
    # The frozen reciprocal network has Y_LS = Y_SL.T, without conjugation.
    admittance = sparse.bmat([[sparse.csr_matrix(case['source_admittance']), source_to_load],
                             [source_to_load.T, load_admittance]], format='csr')
    nominal = np.asarray(feeder.base_sw) / 1000
    load_indices = np.flatnonzero(nominal)
    return dict(kind='distribution', representation='compact',
        admittance_S=admittance, voltage_base_V=bases,
        slack_voltage_V=np.asarray(case['source_voltage']) * bases[:3],
        initial_voltage_V=np.r_[np.asarray(case['source_voltage']),
                               np.asarray(case['no_load'])] * bases,
        load_indices=load_indices, nominal_load_kVA=nominal[load_indices],
        load_names=[f'wye_{index}' for index in load_indices], max_iterations=model.N_iter)


def compact_distribution_case(args, rng):
    """Keep source conductors, physical loads and random scenarios unchanged."""
    from sageflex.networks import DistributionNetwork

    network = DistributionNetwork.create(network_name=args.case,
        distribution_power_flow=args.power_flow,
        distribution_linear_solver=args.solver, feeder_base_load_scale=.2)
    feeder = network.feeder
    setup = compact_reference_setup(network)
    nominal = np.asarray(feeder.base_sw) / 1000
    load_indices = setup['load_indices']
    multipliers = rng.uniform(.8, 1.2, (max(args.batch_sizes), len(load_indices)))
    powers = np.broadcast_to(nominal, (len(multipliers), len(nominal))).copy()
    powers[:, load_indices] *= multipliers

    def solve(power, solver_state):
        return network.solve_pf(wye_load_kVA=power, solver_state=solver_state)

    contract = dict(loads=len(load_indices), buses=len(feeder.pf_model.bus_df),
        voltage_rows=np.asarray(feeder.energised_phase_indices).tolist(),
        load_definition='Nonzero constant-PQ conductor loads; P/Q share each independent multiplier.',
        equations='Physical-SI admittance-equivalent OpenDSS; three fixed source phasors; no ABC padding or online controls.',
        feeder_base_load_scale=.2,
        initial_voltage='Original compact no-load phasors, reset for every solve.',
        max_iterations=feeder.pf_model.N_iter,
        sageflex_voltage_tolerance_pu=feeder.pf_model.tol_v,
        sageflex_current_tolerance_scaled=feeder.pf_model.tol_i,
        opendss_relative_voltage_tolerance=1e-10)
    return network, solve, powers, multipliers, setup, contract


class CompactOpenDSSReference:
    """Retain one independent OpenDSS solver on the original conductor graph."""

    def __init__(self, setup):
        from opendssdirect import dss
        from dss_python_backend import ffi

        self.engine = dss.NewContext()
        self.ffi = ffi
        self.voltage_base_V = setup['voltage_base_V']
        self.num_nodes = len(self.voltage_base_V)
        self.engine.Text.Command('set defaultbasefrequency=50')
        for index, voltage in enumerate(setup['slack_voltage_V']):
            specification = (f'phases=1 bus1=n{index}.1 bus2=n{index}.0 '
                f'basekv={abs(voltage)/1000:.17g} pu=1 '
                f'angle={np.rad2deg(np.angle(voltage)):.17g} frequency=50 '
                'R1=1e-9 X1=1e-9 R0=1e-9 X0=1e-9')
            if index == 0:
                self.engine.Text.Command('new circuit.reference ' + specification)
                # Generated names are unique; skip repeated duplicate-name searches.
                self.engine.Text.Command('set allowduplicates=yes')
            else:
                self.engine.Text.Command(f'new vsource.source{index} ' + specification)
        admittance = setup['admittance_S']
        upper = sparse.triu(admittance, k=1).tocoo()
        for index, (row, column, coefficient) in enumerate(zip(
                upper.row, upper.col, upper.data, strict=True)):
            impedance = -1 / coefficient
            self.engine.Text.Command(f'new reactor.series_{index} phases=1 '
                f'bus1=n{row}.1 bus2=n{column}.1 R={impedance.real:.17g} '
                f'X={impedance.imag:.17g} basefreq=50')
        for row, coefficient in enumerate(np.asarray(admittance.sum(axis=1)).ravel()):
            if coefficient != 0:
                impedance = 1 / coefficient
                self.engine.Text.Command(f'new reactor.shunt_{row} phases=1 '
                    f'bus1=n{row}.1 bus2=n{row}.0 R={impedance.real:.17g} '
                    f'X={impedance.imag:.17g} basefreq=50')
        for name, index, power in zip(setup['load_names'], setup['load_indices'],
                                     setup['nominal_load_kVA'], strict=True):
            self.engine.Text.Command(f'new load.{name} phases=1 bus1=n{index+3}.1 '
                f'conn=wye model=1 kv={self.voltage_base_V[index+3]/1000:.17g} '
                f'kw={power.real:.17g} kvar={power.imag:.17g} '
                'vminpu=0 vmaxpu=100 basefreq=50')
        self.engine.Solution.Mode(0)
        self.engine.Text.Command('set allowduplicates=no')
        self.engine.Solution.Frequency(50)
        self.engine.Solution.ControlMode(-1)
        self.engine.Solution.MaxIterations(setup['max_iterations'])
        self.engine.Text.Command('set tolerance=1e-10')
        self.engine.Solution.Solve()
        names = self.engine.Circuit.YNodeOrder()
        self.node_rows = np.empty(self.num_nodes, dtype=np.int32)
        self.initial_voltage = np.zeros(len(names)+1, dtype=np.complex128)
        for row, name in enumerate(names):
            node = int(name.split('.')[0][1:])
            self.node_rows[node] = row
            self.initial_voltage[row+1] = setup['initial_voltage_V'][node]
        pointer = self.engine.YMatrix.VVector()
        self.voltage_view = np.frombuffer(
            ffi.buffer(pointer, self.initial_voltage.nbytes), dtype=np.complex128)

    def solve(self):
        """Reset the same physical no-load voltages before each solve."""
        self.engine.Solution.InitSnap()
        self.voltage_view[:] = self.initial_voltage
        self.engine.Solution.Converged(False)
        self.engine.Solution.SolveNoControl()
        return bool(self.engine.Solution.Converged())

    def set_load_powers_kVA(self, powers):
        """Assign the retained load objects in their construction order."""
        for load_index, power in enumerate(powers, 1):
            self.engine.Loads.Idx(load_index)
            self.engine.Loads.kW(float(power.real))
            self.engine.Loads.kvar(float(power.imag))

    def bus_voltage_pu(self):
        voltage = np.asarray(self.engine.Circuit.YNodeVArray()).view(np.complex128)
        return np.abs(voltage[self.node_rows[3:]]) / self.voltage_base_V[3:]

