"""Prepare matched load scenarios and public SAGEflex power-flow calls."""

from types import SimpleNamespace

import numpy as np


def distribution_case(args, rng):
    if args.case.startswith('ieee8500'):
        from .compact_opendss import compact_distribution_case
        return compact_distribution_case(args,rng)

    from sageflex.networks import DistributionNetwork

    network = DistributionNetwork.create(
        network_name=args.case, distribution_power_flow=args.power_flow,
        distribution_linear_solver=args.solver,
    )
    feeder = network.feeder
    model = feeder.pf_model
    nominal = np.stack((np.asarray(feeder.base_sw), np.asarray(feeder.base_sd))) / 1000
    connections, slots = np.nonzero(nominal)
    multipliers = rng.uniform(0.8, 1.2, (max(args.batch_sizes), len(slots)))
    powers = np.broadcast_to(nominal, (len(multipliers), *nominal.shape)).copy()
    powers[:, connections, slots] *= multipliers

    def solve(power, solver_state):
        return network.solve_pf(
            wye_load_kVA=power[0], delta_load_kVA=power[1], solver_state=solver_state,
        )

    # Workers receive only host arrays, not a JAX network or GPU factor state.
    reference_network = SimpleNamespace(feeder=SimpleNamespace(
        pf_model=SimpleNamespace(
            Ynet=model.Ynet, vs_pattern_jax=np.asarray(model.vs_pattern_jax),
            N_iter=model.N_iter,
        ),
        bus_voltage_base_V=np.asarray(feeder.bus_voltage_base_V),
        energised_phase_indices=np.asarray(feeder.energised_phase_indices),
        v_slack=feeder.v_slack,
        base_sw=np.asarray(feeder.base_sw), base_sd=np.asarray(feeder.base_sd),
    ))
    setup = {
        "kind": "distribution", "network": reference_network,
        "nominal_load_kVA": nominal[connections, slots],
        "load_names": [f"{('wye', 'delta')[c]}_{s}" for c, s in zip(connections, slots, strict=True)],
    }
    contract = {
        "loads": len(slots), "buses": len(model.bus_df),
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


def transmission_case(args, rng):
    import jax.numpy as jnp
    import pandapower.networks as cases
    from sageflex.networks import TransmissionNetwork

    source = getattr(cases, args.case)()
    network = TransmissionNetwork.from_pandapower(
        source, case_name=args.case, transmission_linear_solver=args.solver,
    )
    bus_lookup = dict(zip(np.asarray(network.source_bus_ids), np.asarray(network.source_bus_rows), strict=True))
    load_bus_rows = np.asarray([bus_lookup[bus] for bus in source.load.bus])
    active = source.load.in_service.to_numpy() & (load_bus_rows >= 0)
    # Inactive rows keep zero power. Include their multipliers to retain source row order.
    nominal = (
        source.load.p_mw.to_numpy() + 1j * source.load.q_mvar.to_numpy()
    ) * source.load.scaling.to_numpy() * active
    multipliers = rng.uniform(0.8, 1.2, (max(args.batch_sizes), len(nominal)))
    p, q = network.specified_power()
    powers = np.broadcast_to(np.asarray(p) + 1j * np.asarray(q), (len(multipliers), len(p))).copy()
    np.add.at(
        powers, (np.arange(len(multipliers))[:, None], load_bus_rows[None, active]),
        (1 - multipliers[:, active]) * nominal[active] / network.base_mva,
    )

    def solve(power, solver_state):
        return network.solve_pf(
            jnp.real(power), jnp.imag(power), solver_state=solver_state,
            max_iterations=args.max_iterations, convergence_tolerance=args.tolerance,
        )

    setup = {
        "kind": "transmission", "network": source, "mode": args.reference,
        "solve_bus_lookup": source._pd2ppc_lookups["bus"].copy(),
        "num_solve_buses": len(p),
        "nominal_load_kVA": nominal * 1000,
        "active_loads": active,
        "load_p_mw": source.load.p_mw.to_numpy().copy(),
        "load_q_mvar": source.load.q_mvar.to_numpy().copy(),
        "base_mva": network.base_mva, "max_iterations": args.max_iterations,
        # pandapower 3.5.6 compares its pu mismatch directly to this option.
        "tolerance_mva": args.tolerance,
    }
    contract = {
        "loads": len(nominal), "active_loads": int(active.sum()), "buses": len(p),
        "voltage_rows": list(range(len(p))),
        "load_definition": "individual pandapower load rows, retaining scaling and in_service; both P/Q use the same multiplier",
        "equations": "fixed-PQ/PV/slack AC NR, no Q-limit switching, ZIP, controllers or distributed slack",
        "initial_voltage": "flat PQ voltage; case PV/slack setpoints, reset for every solve",
        "max_iterations": args.max_iterations, "mismatch_tolerance_pu": args.tolerance,
        "pandapower_tolerance_mva_option": setup["tolerance_mva"],
        "reference_mode": args.reference,
    }
    return network, solve, powers, multipliers, setup, contract
