"""Distribution cases, independent OpenDSS circuits, and forward timing table."""

from functools import partial
from types import SimpleNamespace
import numpy as np
from scipy import sparse


def solve_distribution(power, solver_state, *, network, compact):
    if compact:
        return network.solve_pf(wye_load_kVA=power, solver_state=solver_state)
    return network.solve_pf(
        wye_load_kVA=power[0], delta_load_kVA=power[1], solver_state=solver_state
    )


def distribution_case(args, rng):
    if args.case.startswith("ieee8500"):
        return compact_distribution_case(args, rng)

    from sageflex.networks import DistributionNetwork

    network = DistributionNetwork.create(
        network_name=args.case,
        distribution_power_flow=args.power_flow,
        distribution_linear_solver=args.solver,
    )
    feeder = network.feeder
    model = feeder.pf_model
    nominal = np.stack((np.asarray(feeder.base_sw), np.asarray(feeder.base_sd))) / 1000
    connections, slots = np.nonzero(nominal)
    multipliers = rng.uniform(0.8, 1.2, (max(args.batch_sizes), len(slots)))
    powers = np.broadcast_to(nominal, (len(multipliers), *nominal.shape)).copy()
    powers[:, connections, slots] *= multipliers

    solve = partial(solve_distribution, network=network, compact=False)

    # Workers receive only host arrays, not a JAX network or GPU factor state.
    reference_network = SimpleNamespace(
        feeder=SimpleNamespace(
            pf_model=SimpleNamespace(
                Ynet=model.Ynet,
                vs_pattern_jax=np.asarray(model.vs_pattern_jax),
                N_iter=model.N_iter,
            ),
            bus_voltage_base_V=np.asarray(feeder.bus_voltage_base_V),
            energised_phase_indices=np.asarray(feeder.energised_phase_indices),
            v_slack=feeder.v_slack,
            base_sw=np.asarray(feeder.base_sw),
            base_sd=np.asarray(feeder.base_sd),
        )
    )
    setup = {
        "kind": "distribution",
        "network": reference_network,
        "nominal_load_kVA": nominal[connections, slots],
        "load_names": [
            f"{('wye', 'delta')[c]}_{s}"
            for c, s in zip(connections, slots, strict=True)
        ],
    }
    contract = {
        "loads": len(slots),
        "buses": len(model.bus_df),
        "voltage_rows": np.asarray(feeder.energised_phase_indices).tolist(),
        "load_definition": "nonzero constant-PQ phase/connection entries; wye and delta perturbed separately",
        "equations": "same nodal admittance and wye/delta loads; admittance-equivalent OpenDSS circuit, controls off",
        "initial_voltage": "uniform slack-phase guess, reset for every solve",
        "max_iterations": model.N_iter,
        "sageflex_voltage_tolerance_V": model.tol_v,
        "sageflex_current_tolerance_A": model.tol_i,
        "opendss_relative_voltage_tolerance": 1e-10,
    }
    return network, solve, powers, multipliers, setup, contract


def compact_reference_setup(network):
    """Recover physical siemens from the two-sided 1 kVA normalization."""
    feeder = network.feeder
    model = feeder.pf_model
    case = model.case
    bases = np.asarray(case["voltage_bases"])
    normalized = sparse.csr_matrix(
        (
            np.asarray(model.Y_sparse_jax.data),
            np.asarray(model.Y_sparse_jax.indices),
            np.asarray(model.Y_sparse_jax.indptr),
        ),
        shape=model.Y_sparse_jax.shape,
    )
    inverse_bases = sparse.diags(1 / bases[3:])
    load_admittance = 1000 * inverse_bases @ normalized @ inverse_bases
    source_to_load = sparse.csr_matrix(case["source_to_load_admittance"])
    # The frozen reciprocal network has Y_LS = Y_SL.T, without conjugation.
    admittance = sparse.bmat(
        [
            [sparse.csr_matrix(case["source_admittance"]), source_to_load],
            [source_to_load.T, load_admittance],
        ],
        format="csr",
    )
    nominal = np.asarray(feeder.base_sw) / 1000
    load_indices = np.flatnonzero(nominal)
    return dict(
        kind="distribution",
        representation="compact",
        admittance_S=admittance,
        voltage_base_V=bases,
        slack_voltage_V=np.asarray(case["source_voltage"]) * bases[:3],
        initial_voltage_V=np.r_[
            np.asarray(case["source_voltage"]), np.asarray(case["no_load"])
        ]
        * bases,
        load_indices=load_indices,
        nominal_load_kVA=nominal[load_indices],
        load_names=[f"wye_{index}" for index in load_indices],
        max_iterations=model.N_iter,
    )


def compact_distribution_case(args, rng):
    """Keep source conductors, physical loads and random scenarios unchanged."""
    from sageflex.networks import DistributionNetwork

    network = DistributionNetwork.create(
        network_name=args.case,
        distribution_power_flow=args.power_flow,
        distribution_linear_solver=args.solver,
        feeder_base_load_scale=0.2,
    )
    feeder = network.feeder
    setup = compact_reference_setup(network)
    nominal = np.asarray(feeder.base_sw) / 1000
    load_indices = setup["load_indices"]
    multipliers = rng.uniform(0.8, 1.2, (max(args.batch_sizes), len(load_indices)))
    powers = np.broadcast_to(nominal, (len(multipliers), len(nominal))).copy()
    powers[:, load_indices] *= multipliers

    solve = partial(solve_distribution, network=network, compact=True)

    contract = dict(
        loads=len(load_indices),
        buses=len(feeder.pf_model.bus_df),
        voltage_rows=np.asarray(feeder.energised_phase_indices).tolist(),
        load_definition="Nonzero constant-PQ conductor loads; P/Q share each independent multiplier.",
        equations="Physical-SI admittance-equivalent OpenDSS; three fixed source phasors; no ABC padding or online controls.",
        feeder_base_load_scale=0.2,
        initial_voltage="Original compact no-load phasors, reset for every solve.",
        max_iterations=feeder.pf_model.N_iter,
        sageflex_voltage_tolerance_pu=feeder.pf_model.tol_v,
        sageflex_current_tolerance_scaled=feeder.pf_model.tol_i,
        opendss_relative_voltage_tolerance=1e-10,
    )
    return network, solve, powers, multipliers, setup, contract


class CompactOpenDSSReference:
    """Retain one independent OpenDSS solver on the original conductor graph."""

    def __init__(self, setup):
        from opendssdirect import dss
        from dss_python_backend import ffi

        self.engine = dss.NewContext()
        self.ffi = ffi
        self.voltage_base_V = setup["voltage_base_V"]
        self.num_nodes = len(self.voltage_base_V)
        self.engine.Text.Command("set defaultbasefrequency=50")
        for index, voltage in enumerate(setup["slack_voltage_V"]):
            specification = (
                f"phases=1 bus1=n{index}.1 bus2=n{index}.0 "
                f"basekv={abs(voltage)/1000:.17g} pu=1 "
                f"angle={np.rad2deg(np.angle(voltage)):.17g} frequency=50 "
                "R1=1e-9 X1=1e-9 R0=1e-9 X0=1e-9"
            )
            if index == 0:
                self.engine.Text.Command("new circuit.reference " + specification)
                # Generated names are unique; skip repeated duplicate-name searches.
                self.engine.Text.Command("set allowduplicates=yes")
            else:
                self.engine.Text.Command(f"new vsource.source{index} " + specification)
        admittance = setup["admittance_S"]
        upper = sparse.triu(admittance, k=1).tocoo()
        for index, (row, column, coefficient) in enumerate(
            zip(upper.row, upper.col, upper.data, strict=True)
        ):
            impedance = -1 / coefficient
            self.engine.Text.Command(
                f"new reactor.series_{index} phases=1 "
                f"bus1=n{row}.1 bus2=n{column}.1 R={impedance.real:.17g} "
                f"X={impedance.imag:.17g} basefreq=50"
            )
        for row, coefficient in enumerate(np.asarray(admittance.sum(axis=1)).ravel()):
            if coefficient != 0:
                impedance = 1 / coefficient
                self.engine.Text.Command(
                    f"new reactor.shunt_{row} phases=1 "
                    f"bus1=n{row}.1 bus2=n{row}.0 R={impedance.real:.17g} "
                    f"X={impedance.imag:.17g} basefreq=50"
                )
        for name, index, power in zip(
            setup["load_names"],
            setup["load_indices"],
            setup["nominal_load_kVA"],
            strict=True,
        ):
            self.engine.Text.Command(
                f"new load.{name} phases=1 bus1=n{index+3}.1 "
                f"conn=wye model=1 kv={self.voltage_base_V[index+3]/1000:.17g} "
                f"kw={power.real:.17g} kvar={power.imag:.17g} "
                "vminpu=0 vmaxpu=100 basefreq=50"
            )
        self.engine.Solution.Mode(0)
        self.engine.Text.Command("set allowduplicates=no")
        self.engine.Solution.Frequency(50)
        self.engine.Solution.ControlMode(-1)
        self.engine.Solution.MaxIterations(setup["max_iterations"])
        self.engine.Text.Command("set tolerance=1e-10")
        self.engine.Solution.Solve()
        names = self.engine.Circuit.YNodeOrder()
        self.node_rows = np.empty(self.num_nodes, dtype=np.int32)
        self.initial_voltage = np.zeros(len(names) + 1, dtype=np.complex128)
        for row, name in enumerate(names):
            node = int(name.split(".")[0][1:])
            self.node_rows[node] = row
            self.initial_voltage[row + 1] = setup["initial_voltage_V"][node]
        pointer = self.engine.YMatrix.VVector()
        self.voltage_view = np.frombuffer(
            ffi.buffer(pointer, self.initial_voltage.nbytes), dtype=np.complex128
        )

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
            self.ffi.buffer(self.pointer, self.initial_voltage.nbytes),
            dtype=np.complex128,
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
        slack_kW = (
            np.real(
                np.sum(
                    nodal_voltage[:3] * np.conj(self.slack_admittance @ nodal_voltage),
                )
            )
            / 1000
        )
        return (
            slack_kW / normalisation
            + 0.1 * self.bus_voltage_pu()[self.energised_phases].mean()
        )


def forward_table(document, kind):
    header = r"Network & $N$ & $B$ & Solver & ms/instance & Speedup ($\times$) & Converged \\"
    reference = "OpenDSS" if kind == "distribution" else "pandapower"
    family = kind.capitalize()
    lines = []
    label = f"app:cs2-{kind}-times"
    caption = (
        f"{family} networks: complete forward comparison with {reference}. "
        "Speedup is relative to the corresponding 100-worker row; convergence is reported as $C/B$. "
        "Hardware: recorded CPU hosts use AMD EPYC 7453 28-Core processors; "
        "GPU NVIDIA RTX PRO 5000 Blackwell (48 GB). "
    )
    caption += (
        "OpenDSS uses admittance-equivalent circuits. "
        "All methods use the recorded local hardware."
        if kind == "distribution"
        else r"pandapower uses prepared \texttt{newtonpf} kernels, rather than the public \texttt{runpp} entry."
    )
    columns = (
        r"@{}p{.18\linewidth}rrp{.33\linewidth}rrr@{}"
        if kind == "distribution"
        else r"@{}p{.225\linewidth}rrp{.245\linewidth}rrr@{}"
    )
    lines.extend(
        [
            r"\begingroup",
            r"\setlength{\tabcolsep}{2.2pt}",
            r"\renewcommand{\arraystretch}{1.08}",
            r"\fontsize{8}{9.2}\selectfont",
            r"\begin{longtable}{" + columns + "}",
            r"\caption{" + caption + r"}\label{" + label + r"}\\",
            r"\toprule",
            header,
            r"\midrule",
            r"\endfirsthead",
            r"\multicolumn{7}{l}{\textit{"
            + r"Table~\ref{"
            + label
            + "} continued: "
            + kind
            + ", "
            + reference
            + r" comparison}}\\",
            r"\toprule",
            header,
            r"\midrule",
            r"\endhead",
            r"\midrule\multicolumn{7}{r}{\textit{Continued on next page}}\\",
            r"\endfoot",
            r"\bottomrule",
            r"\endlastfoot",
        ]
    )
    selected = [row for row in document["rows"] if row["kind"] == kind]
    for index, row in enumerate(selected):
        first = row["workers"] == 1
        last = index + 1 == len(selected) or (
            selected[index + 1]["network"],
            selected[index + 1]["batch_size"],
        ) != (row["network"], row["batch_size"])
        identity = (
            [
                row["network"].replace("_", r"\_"),
                f'{row["nodes"]:,}',
                str(row["batch_size"]),
            ]
            if first
            else ["", "", ""]
        )
        ratio = (
            "--"
            if row["speedup"] is None
            else f'{row["speedup"]:.2f}'
            + (r"$^*$" if row["cpu_model_unrecorded"] else "")
        )
        solver = (
            reference + f', $W={row["workers"]}$'
            if row["workers"] is not None
            else row["solver"]
        )
        cells = identity + [
            solver,
            (
                f'{1000 * row["seconds"] / row["batch_size"]:.5g}'
                if row["seconds"] is not None
                else "--"
            ),
            ratio,
            (
                f'{row["converged_count"]}/{row["batch_size"]}'
                if row["converged_count"] is not None
                else "--"
            ),
        ]
        lines.append(" & ".join(cells) + r" \\" + ("" if last else "*"))
        if last:
            lines.append(r"\addlinespace[1pt]")
    lines.extend([r"\end{longtable}", r"\endgroup", ""])
    return "\n".join(lines) + "\n"


def write_table(document, output):
    text = forward_table(document, "distribution")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "distribution_forward.tex"
    path.write_text(text)
    return path
