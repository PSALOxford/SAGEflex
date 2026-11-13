"""Independent pandapower public-call and prepared-Newton references."""

import numpy as np
import pandapower as pp
from pandapower.converter.pypower.to_ppc import to_ppc
from pandapower.pypower.bustypes import bustypes
from pandapower.pypower.makeSbus import makeSbus
from pandapower.pypower.makeYbus import makeYbus
from pandapower.pypower.newtonpf import newtonpf


ACCURACY_TOLERANCE_PU = 1e-8


class PandapowerReference:
    def __init__(self, network, *, max_iterations, tolerance):
        self.network = network
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.public_converged = self.solve_public()
        self.options = dict(network._options)
        assert self.options["numba"], "This benchmark requires pandapower's numba backend."
        full_branches = network._ppc["branch"].copy()
        self.ppci = to_ppc(network, init="flat", mode="pf", voltage_depend_loads=False)
        # Use pandapower's complete branch arrays, including asymmetric terms.
        branches = full_branches[self.ppci["internal"]["branch_is"]]
        self.ybus, _, _ = makeYbus(self.ppci["baseMVA"], self.ppci["bus"], branches)
        self.nominal_power = makeSbus(self.ppci["baseMVA"], self.ppci["bus"], self.ppci["gen"])
        self.demand = (self.ppci["bus"][:, 2] + 1j * self.ppci["bus"][:, 3]) / self.ppci["baseMVA"]
        self.ref, self.pv, self.pq = bustypes(self.ppci["bus"], self.ppci["gen"])
        self.voltage_initial = np.ones(len(self.ppci["bus"]), dtype=np.complex128)
        controlled = np.r_[self.ref, self.pv]
        self.voltage_initial[controlled] = self.ppci["bus"][controlled, 7]
        self.voltage_initial[self.ref] *= np.exp(1j * np.deg2rad(self.ppci["bus"][self.ref, 8]))
        self.voltage = self.voltage_initial.copy()
        self.converged = False
        self.iterations = 0

    def solve_public(self):
        try:
            pp.runpp(
                self.network, algorithm="nr", init="flat", numba=True,
                calculate_voltage_angles=True, enforce_q_lims=False,
                voltage_depend_loads=False, distributed_slack=False,
                max_iteration=self.max_iterations, tolerance_mva=self.tolerance,
                lightsim2grid=False,
            )
        except pp.LoadflowNotConverged:
            return False
        return True

    def solve(self, scale=1.0, *, tolerance=None):
        options = dict(self.options)
        if tolerance is not None:
            options["tolerance_mva"] = tolerance
        solved = newtonpf(
            self.ybus, self.nominal_power + (1 - scale) * self.demand,
            self.voltage_initial.copy(), self.ref, self.pv, self.pq,
            self.ppci, options,
        )
        self.voltage, self.converged, self.iterations = solved[:3]
        return bool(self.converged)

    def objective(self, scale, normalisation):
        self.solve(scale, tolerance=ACCURACY_TOLERANCE_PU)
        power = self.voltage * np.conj(self.ybus @ self.voltage)
        slack_kW = power.real[self.ref].sum() * self.ppci["baseMVA"] * 1000
        return float(slack_kW / normalisation + 0.1 * np.abs(self.voltage).mean())
