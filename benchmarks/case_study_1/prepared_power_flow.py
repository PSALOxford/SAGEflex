"""Retained pandapower Newton equations for the EPyMARL CPU workers."""

import numpy as np
from pandapower import LoadflowNotConverged
from pandapower.pypower.makeSbus import makeSbus
from pandapower.pypower.newtonpf import newtonpf

from benchmarks.case_study_1.transnet_common import Q_OVER_P


class PreparedNewtonPowerFlow:
    """Keep one warmed model; reset voltages for every changing load solve."""

    def __init__(self, network, dynamic_buses, connection_buses, constraint_buses):
        internal = network._ppc["internal"]
        self.ppci = {**network._ppc, **internal}
        self.options = dict(network._options)
        self.ybus, self.y_from, self.y_to = internal["Ybus"], internal["Yf"], internal["Yt"]
        self.ref, self.pv, self.pq = internal["ref"], internal["pv"], internal["pq"]
        self.base_mva = self.ppci["baseMVA"]
        self.nominal_power = makeSbus(self.base_mva, self.ppci["bus"], self.ppci["gen"])
        lookup = network._pd2ppc_lookups["bus"]
        self.dynamic_rows = lookup[dynamic_buses]
        self.connection_rows = lookup[connection_buses]
        self.constraint_rows = lookup[constraint_buses]
        branches = network._ppc["branch"][internal["branch_is"]]
        self.from_rows, self.to_rows = branches[:, 0].astype(int), branches[:, 1].astype(int)
        self.initial_voltage = np.ones(len(self.nominal_power), dtype=np.complex128)
        controlled = np.r_[self.ref, self.pv]
        self.initial_voltage[controlled] = self.ppci["bus"][controlled, 7]
        self.initial_voltage[self.ref] *= np.exp(1j * np.deg2rad(self.ppci["bus"][self.ref, 8]))

    def solve(self, dynamic_active_mw):
        specified_power = self.nominal_power.copy()
        np.add.at(specified_power, self.dynamic_rows,
                  -dynamic_active_mw * (1 + 1j * Q_OVER_P) / self.base_mva)
        voltage, converged, *_ = newtonpf(
            self.ybus, specified_power, self.initial_voltage.copy(), self.ref,
            self.pv, self.pq, self.ppci, self.options,
        )
        if not converged:
            raise LoadflowNotConverged("Prepared EPyMARL Newton power flow did not converge.")
        magnitude = np.abs(voltage)
        power_from = voltage[self.from_rows] * np.conj(self.y_from @ voltage) * self.base_mva
        power_to = voltage[self.to_rows] * np.conj(self.y_to @ voltage) * self.base_mva
        largest_flow = np.maximum(np.abs(power_from), np.abs(power_to)).max()
        return magnitude[self.connection_rows], magnitude[self.constraint_rows], largest_flow
