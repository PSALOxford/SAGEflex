"""Transmission cases, prepared pandapower Newton reference, and forward table."""

from functools import partial
import numpy as np


def solve_transmission(power, solver_state, *, network, max_iterations, tolerance, start=(None, None)):
    import jax.numpy as jnp

    return network.solve_pf(
        jnp.real(power),
        jnp.imag(power),
        solver_state=solver_state,
        initial_voltage_pu=start[0],
        initial_angle_rad=start[1],
        max_iterations=max_iterations,
        convergence_tolerance=tolerance,
    )


def transmission_case(args, rng):
    import pandapower.networks as cases
    from sageflex.networks import TransmissionNetwork

    if args.case in ("ACTIVSg25k", "ACTIVSg70k"):
        from benchmarks.case_study_2.activsg import activsg_case

        return activsg_case(args, rng)
    source = getattr(cases, args.case)()
    network = TransmissionNetwork.from_pandapower(
        source,
        case_name=args.case,
        transmission_linear_solver=args.solver,
    )
    bus_lookup = dict(
        zip(
            np.asarray(network.source_bus_ids),
            np.asarray(network.source_bus_rows),
            strict=True,
        )
    )
    load_bus_rows = np.asarray([bus_lookup[bus] for bus in source.load.bus])
    active = source.load.in_service.to_numpy() & (load_bus_rows >= 0)
    # Inactive rows keep zero power. Include their multipliers to retain source row order.
    nominal = (
        (source.load.p_mw.to_numpy() + 1j * source.load.q_mvar.to_numpy())
        * source.load.scaling.to_numpy()
        * active
    )
    multipliers = rng.uniform(0.8, 1.2, (max(args.batch_sizes), len(nominal)))
    p, q = network.specified_power()
    powers = np.broadcast_to(
        np.asarray(p) + 1j * np.asarray(q), (len(multipliers), len(p))
    ).copy()
    np.add.at(
        powers,
        (np.arange(len(multipliers))[:, None], load_bus_rows[None, active]),
        (1 - multipliers[:, active]) * nominal[active] / network.base_mva,
    )

    solve = partial(
        solve_transmission,
        network=network,
        max_iterations=args.max_iterations,
        tolerance=args.tolerance,
    )

    setup = {
        "kind": "transmission",
        "network": source,
        "mode": args.reference,
        "solve_bus_lookup": source._pd2ppc_lookups["bus"].copy(),
        "num_solve_buses": len(p),
        "nominal_load_kVA": nominal * 1000,
        "active_loads": active,
        "load_p_mw": source.load.p_mw.to_numpy().copy(),
        "load_q_mvar": source.load.q_mvar.to_numpy().copy(),
        "base_mva": network.base_mva,
        "max_iterations": args.max_iterations,
        # pandapower 3.5.6 compares its pu mismatch directly to this option.
        "tolerance_mva": args.tolerance,
    }
    contract = {
        "loads": len(nominal),
        "active_loads": int(active.sum()),
        "buses": len(p),
        "voltage_rows": list(range(len(p))),
        "load_definition": "individual pandapower load rows, retaining scaling and in_service; both P/Q use the same multiplier",
        "equations": "fixed-PQ/PV/slack AC NR, no Q-limit switching, ZIP, controllers or distributed slack",
        "initial_voltage": "flat PQ voltage; case PV/slack setpoints, reset for every solve",
        "max_iterations": args.max_iterations,
        "mismatch_tolerance_pu": args.tolerance,
        "pandapower_tolerance_mva_option": setup["tolerance_mva"],
        "reference_mode": args.reference,
    }
    return network, solve, powers, multipliers, setup, contract


class PandapowerBatchReference:
    """Retain one consistent pandapower bus/branch ordering and Newton model."""

    def __init__(self, setup):
        from pandapower.pypower.makeSbus import makeSbus

        self.run_options = dict(
            algorithm="nr",
            init="flat",
            numba=True,
            calculate_voltage_angles=True,
            enforce_q_lims=False,
            voltage_depend_loads=False,
            distributed_slack=False,
            lightsim2grid=False,
            max_iteration=setup["max_iterations"],
            tolerance_mva=setup["tolerance_mva"],
        )
        if setup["mode"] == "matpower":
            import pandapower as pp
            from benchmarks.case_study_2.activsg import pandapower_model

            # Initialise the same Newton options as runpp without converting the large grid.
            seed = pp.networks.case9()
            pp.runpp(seed, **self.run_options)
            self.options = dict(seed._options)
            self.ybus, self.ref, self.pv, self.pq, matrices = pandapower_model(setup)
            self.ppci = {**seed._ppc, **matrices}
            self.nominal_power = setup["nominal_power"]
            self.voltage_initial = setup["initial"]
            self.load_rows = setup["load_rows"]
            self.voltage_rows = np.arange(setup["num_solve_buses"])
            return

        self.network = setup["network"]
        self.solve_public()
        self.options = dict(self.network._options)
        # Do not combine runpp branch rows with a later to_ppc bus ordering.
        # The internal model retains full branch columns and auxiliary buses.
        internal = self.network._ppc["internal"]
        self.ppci = {**self.network._ppc, **internal}
        self.ybus = internal["Ybus"]
        self.nominal_power = makeSbus(
            self.ppci["baseMVA"],
            self.ppci["bus"],
            self.ppci["gen"],
        )
        self.ref, self.pv, self.pq = internal["ref"], internal["pv"], internal["pq"]
        lookup = self.network._pd2ppc_lookups["bus"]
        self.load_rows = lookup[self.network.load.bus.to_numpy()[setup["active_loads"]]]
        solve_lookup = setup["solve_bus_lookup"]
        active = (solve_lookup >= 0) & (solve_lookup < setup["num_solve_buses"])
        self.voltage_rows = np.empty(setup["num_solve_buses"], dtype=int)
        self.voltage_rows[solve_lookup[active]] = lookup[active]
        self.voltage_initial = np.ones(len(self.ppci["bus"]), dtype=np.complex128)
        controlled = np.r_[self.ref, self.pv]
        self.voltage_initial[controlled] = self.ppci["bus"][controlled, 7]
        self.voltage_initial[self.ref] *= np.exp(
            1j * np.deg2rad(self.ppci["bus"][self.ref, 8])
        )

    def solve_specified_power(self, power):
        """Run the prepared Newton model from its original flat start."""
        from pandapower.pypower.newtonpf import newtonpf

        return newtonpf(
            self.ybus,
            power,
            self.voltage_initial.copy(),
            self.ref,
            self.pv,
            self.pq,
            self.ppci,
            self.options,
        )

    def solve_public(self):
        import pandapower as pp

        try:
            pp.runpp(self.network, **self.run_options)
        except pp.LoadflowNotConverged:
            return False
        return True


def write_table(document, output):
    from benchmarks.case_study_2.distribution_forward import forward_table

    text = forward_table(document, "transmission")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "transmission_forward.tex"
    path.write_text(text)
    return path
