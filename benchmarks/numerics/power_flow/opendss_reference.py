"""OpenDSS solve of the same nodal admittance and constant-PQ feeder loads.

This is an admittance-equivalent circuit, not an unmodified vendor DSS model.
It preserves the SAGEflex model's transformer regularization and line shunts.
"""

import numpy as np
from scipy import sparse


class OpenDSSReference:
    def __init__(self, network):
        from opendssdirect import dss
        from dss_python_backend import ffi

        self.engine = dss.NewContext()
        self.ffi = ffi
        self.engine.Text.Command("set defaultbasefrequency=50")
        feeder = network.feeder
        model = feeder.pf_model
        self.num_bus_phases = model.Ynet.shape[0]
        self.voltage_base_V = np.asarray(feeder.bus_voltage_base_V)
        self.energised_phases = np.asarray(feeder.energised_phase_indices)
        self.slack_voltage_V = np.asarray(model.vs_pattern_jax)
        self.engine.Text.Command(
            f"new circuit.reference bus1=b0 basekv={feeder.v_slack * np.sqrt(3) / 1000} "
            "pu=1 angle=0 phases=3 frequency=50 R1=1e-12 X1=1e-12 R0=1e-12 X0=1e-12"
        )
        admittance = sparse.csr_matrix(model.Ynet)
        self.slack_admittance = admittance[:3]
        upper = sparse.triu(admittance, k=1).tocoo()
        for index, (row, column, coefficient) in enumerate(
            zip(upper.row, upper.col, upper.data, strict=True)
        ):
            impedance = -1 / coefficient
            self.engine.Text.Command(
                f"new reactor.series_{index} phases=1 bus1={self.node(row)} "
                f"bus2={self.node(column)} R={impedance.real:.17g} "
                f"X={impedance.imag:.17g} basefreq=50"
            )
        for row, coefficient in enumerate(np.asarray(admittance.sum(axis=1)).ravel()):
            if coefficient != 0:
                impedance = 1 / coefficient
                self.engine.Text.Command(
                    f"new reactor.shunt_{row} phases=1 bus1={self.node(row)} "
                    f"bus2=b{row // 3}.0 R={impedance.real:.17g} "
                    f"X={impedance.imag:.17g} basefreq=50"
                )
        for connection, powers in (("wye", feeder.base_sw), ("delta", feeder.base_sd)):
            for slot in np.flatnonzero(np.asarray(powers) != 0):
                bus, phase = divmod(int(slot), 3)
                power = complex(powers[slot]) / 1000.0
                terminal = f"b{bus + 1}.{phase + 1}"
                if connection == "delta":
                    terminal += f".{(phase + 1) % 3 + 1}"
                nominal_kV = self.voltage_base_V[slot] / 1000
                if connection == "delta":
                    nominal_kV *= np.sqrt(3)
                self.engine.Text.Command(
                    f"new load.{connection}_{slot} phases=1 bus1={terminal} "
                    f"conn={connection} model=1 kv={nominal_kV:.17g} "
                    f"kw={power.real:.17g} kvar={power.imag:.17g} "
                    "vminpu=0 vmaxpu=100 basefreq=50"
                )
        self.engine.Solution.Mode(0)
        self.engine.Solution.Frequency(50)
        self.engine.Solution.ControlMode(-1)
        self.engine.Solution.MaxIterations(model.N_iter)
        self.engine.Text.Command("set tolerance=1e-10")
        self.engine.Solution.Solve()
        names = self.engine.Circuit.YNodeOrder()
        self.phase_rows = np.full(self.num_bus_phases, -1, dtype=np.int32)
        initial_voltage = np.tile(self.slack_voltage_V, self.num_bus_phases // 3)
        self.initial_voltage = np.zeros(len(names) + 1, dtype=np.complex128)
        for row, name in enumerate(names):
            bus, phase = name.lower().split(".")
            slot = 3 * int(bus[1:]) + int(phase) - 1
            self.phase_rows[slot] = row
            self.initial_voltage[row + 1] = initial_voltage[slot]
        self.pointer = self.engine.YMatrix.VVector()
        self.voltage_view = np.frombuffer(
            self.ffi.buffer(self.pointer, self.initial_voltage.nbytes), dtype=np.complex128,
        )

    @staticmethod
    def node(slot):
        return f"b{slot // 3}.{slot % 3 + 1}"

    def solve(self):
        """Reset to the uniform slack-phase guess used by Z-bus, then solve."""
        self.engine.Solution.InitSnap()
        self.voltage_view[:] = self.initial_voltage
        self.engine.Solution.Converged(False)
        self.engine.Solution.SolveNoControl()
        return bool(self.engine.Solution.Converged())

    def bus_voltage_pu(self):
        complex_voltage = self.engine.Circuit.YNodeVArray()
        complex_voltage = np.asarray(complex_voltage).view(np.complex128)
        voltage = np.zeros(self.num_bus_phases)
        active = self.phase_rows >= 0
        voltage[active] = np.abs(complex_voltage[self.phase_rows[active]])
        return voltage[3:] / self.voltage_base_V

    def objective(self, scale, normalisation):
        self.engine.Solution.LoadMult(scale)
        self.solve()
        # An almost ideal source has cancellation in its reported current.
        # Evaluate slack power at the network boundary, not inside that source.
        voltage = np.asarray(self.engine.Circuit.YNodeVArray()).view(np.complex128)
        nodal_voltage = np.zeros(self.num_bus_phases, dtype=np.complex128)
        active = self.phase_rows >= 0
        nodal_voltage[active] = voltage[self.phase_rows[active]]
        slack_kW = np.real(np.sum(
            nodal_voltage[:3] * np.conj(self.slack_admittance @ nodal_voltage),
        )) / 1000
        return slack_kW / normalisation + 0.1 * self.bus_voltage_pu()[self.energised_phases].mean()
