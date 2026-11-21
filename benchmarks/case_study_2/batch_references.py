"""Persistent CPU references; each spawned process owns one prepared solver."""

import os

import numpy as np


class PandapowerBatchReference:
    """Retain one consistent pandapower bus/branch ordering and Newton model."""

    def __init__(self, setup):
        from pandapower.pypower.makeSbus import makeSbus

        self.network = setup["network"]
        self.run_options = dict(
            algorithm="nr", init="flat", numba=True, calculate_voltage_angles=True,
            enforce_q_lims=False, voltage_depend_loads=False, distributed_slack=False,
            lightsim2grid=False, max_iteration=setup["max_iterations"],
            tolerance_mva=setup["tolerance_mva"],
        )
        self.solve_public()
        self.options = dict(self.network._options)
        # Do not combine runpp branch rows with a later to_ppc bus ordering.
        # The internal model retains full branch columns and auxiliary buses.
        internal = self.network._ppc["internal"]
        self.ppci = {**self.network._ppc, **internal}
        self.ybus = internal["Ybus"]
        self.nominal_power = makeSbus(
            self.ppci["baseMVA"], self.ppci["bus"], self.ppci["gen"],
        )
        self.ref, self.pv, self.pq = internal["ref"], internal["pv"], internal["pq"]
        self.voltage_initial = np.ones(len(self.ppci["bus"]), dtype=np.complex128)
        controlled = np.r_[self.ref, self.pv]
        self.voltage_initial[controlled] = self.ppci["bus"][controlled, 7]
        self.voltage_initial[self.ref] *= np.exp(1j * np.deg2rad(self.ppci["bus"][self.ref, 8]))

    def solve_specified_power(self, power):
        """Run the prepared Newton model from its original flat start."""
        from pandapower.pypower.newtonpf import newtonpf

        return newtonpf(
            self.ybus, power, self.voltage_initial.copy(),
            self.ref, self.pv, self.pq, self.ppci, self.options,
        )

    def solve_public(self):
        import pandapower as pp

        try:
            pp.runpp(self.network, **self.run_options)
        except pp.LoadflowNotConverged:
            return False
        return True


def prepare_reference(setup, ready):
    global _reference, _setup, _load_bus_rows, _voltage_rows
    _setup = setup
    if setup["kind"] == "distribution":
        if setup.get('representation') == 'compact':
            from .compact_opendss import CompactOpenDSSReference
            _reference = CompactOpenDSSReference(setup)
        else:
            from benchmarks.numerics.power_flow.opendss_reference import OpenDSSReference
            _reference = OpenDSSReference(setup["network"])
    else:
        _reference = PandapowerBatchReference(setup)
        reference_lookup = _reference.network._pd2ppc_lookups["bus"]
        _load_bus_rows = reference_lookup[
            _reference.network.load.bus.to_numpy()[setup["active_loads"]]
        ]
        # Full lookups include auxiliary transformer buses, not only source buses.
        solve_lookup = setup["solve_bus_lookup"]
        active = (solve_lookup >= 0) & (solve_lookup < setup["num_solve_buses"])
        _voltage_rows = np.empty(setup["num_solve_buses"], dtype=int)
        _voltage_rows[solve_lookup[active]] = reference_lookup[active]
    # Compile Numba and exercise the selected reference before declaring readiness.
    solve_scenarios(np.ones((1, len(setup["nominal_load_kVA"]))))
    ready.put(os.getpid())


def solve_scenarios(multipliers):
    """Return voltages and convergence for a contiguous chunk, in input order."""
    voltages, converged = [], []
    for scale in multipliers:
        if _setup["kind"] == "distribution":
            powers = scale * _setup['nominal_load_kVA']
            if _setup.get('representation') == 'compact':
                _reference.set_load_powers_kVA(powers)
            else:
                for name, power in zip(_setup['load_names'],powers,strict=True):
                    _reference.engine.Loads.Name(name)
                    _reference.engine.Loads.kW(float(power.real))
                    _reference.engine.Loads.kvar(float(power.imag))
            converged.append(_reference.solve())
            voltages.append(_reference.bus_voltage_pu())
        elif _setup["mode"] == "public":
            _reference.network.load.loc[:, "p_mw"] = scale * _setup["load_p_mw"]
            _reference.network.load.loc[:, "q_mvar"] = scale * _setup["load_q_mvar"]
            converged.append(_reference.solve_public())
            solved_bus = _reference.network._ppc["internal"]["bus"]
            voltages.append(solved_bus[_voltage_rows, 7].copy())
        else:
            power = _reference.nominal_power.copy()
            np.add.at(
                power, _load_bus_rows,
                ((1 - scale) * _setup["nominal_load_kVA"])[_setup["active_loads"]]
                / (1000 * _setup["base_mva"]),
            )
            voltage, success, *_ = _reference.solve_specified_power(power)
            converged.append(bool(success))
            voltages.append(np.abs(voltage[_voltage_rows]))
    return np.stack(voltages), np.asarray(converged)
