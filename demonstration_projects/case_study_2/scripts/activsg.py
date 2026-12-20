"""Texas A&M ACTIVSg networks with the MATPOWER file voltage starts."""

from dataclasses import replace
from functools import partial
import gzip
import io
from pathlib import Path
import re

import numpy as np


def read_case(name):
    path = Path(__file__).resolve().parents[1] / "data/matpower" / f"{name}.m.gz"
    with gzip.open(path, "rt") as stream:
        text = stream.read()
    case = {"baseMVA": float(re.search(r"mpc.baseMVA = ([\d.]+);", text)[1])}
    for field in ("bus", "gen", "branch"):
        rows = text.split("mpc." + field + " = [", 1)[1].split("];", 1)[0]
        case[field] = np.loadtxt(io.StringIO(rows.replace(";", "")))
    return case


def activsg_case(args, rng):
    import jax.numpy as jnp
    from sageflex.networks import TransmissionNetwork
    from sageflex.networks.transmission_nr_sparse import transmission_case_from_ppc
    from scripts.transmission_forward import solve_transmission

    case = read_case(args.case)
    bus, gen, base = case["bus"], case["gen"], case["baseMVA"]
    index = {int(number): i for i, number in enumerate(bus[:, 0])}
    online = gen[:, 7] > 0
    generator_rows = [index[int(n)] for n in gen[online, 0]]
    generation = np.zeros(len(bus), complex)
    np.add.at(generation, generator_rows, (gen[online, 1] + 1j * gen[online, 2]) / base)
    demand = (bus[:, 2] + 1j * bus[:, 3]) / base
    rows = np.flatnonzero(demand)
    multipliers = rng.uniform(0.8, 1.2, (max(args.batch_sizes), len(rows)))
    nominal = generation - demand
    power = np.tile(nominal, (len(multipliers), 1))
    power[:, rows] += (1 - multipliers) * demand[rows]

    model = transmission_case_from_ppc(case)
    vm, va = model.v_mag_init.copy(), model.theta_init.copy()
    free_angles = np.r_[model.pv_idx, model.pq_idx]
    va[free_angles] = np.asarray(jnp.deg2rad(jnp.asarray(bus[:, 8])))[free_angles]
    vm[model.pq_idx] = bus[model.pq_idx, 7]
    model = replace(model, v_mag_init=vm, theta_init=va)
    network = TransmissionNetwork.create(
        case=model, case_name=args.case, transmission_linear_solver=args.solver
    )
    solve = partial(
        solve_transmission,
        network=network,
        max_iterations=args.max_iterations,
        tolerance=args.tolerance,
    )
    setup = dict(
        kind="transmission",
        mode="matpower",
        case=args.case,
        nominal_power=nominal,
        load_rows=rows,
        nominal_load_kVA=demand[rows] * (1000 * base),
        active_loads=np.ones(len(rows), bool),
        base_mva=base,
        num_solve_buses=len(bus),
        max_iterations=args.max_iterations,
        tolerance_mva=args.tolerance,
        initial=vm * np.exp(1j * va),
    )
    contract = dict(
        voltage_rows=list(range(len(bus))),
        initial_voltage="MATPOWER",
        loads=len(rows),
        max_iterations=args.max_iterations,
        mismatch_tolerance_pu=args.tolerance,
    )
    return network, solve, power, multipliers, setup, contract


def pandapower_model(setup):
    """Build the independent pandapower Y bus with consecutive internal bus IDs."""
    from pandapower.pypower.idx_brch import branch_cols
    from pandapower.pypower.idx_bus import bus_cols
    from pandapower.pypower.makeYbus import makeYbus

    case = read_case(setup["case"])
    bus = np.pad(case["bus"][:, :13], ((0, 0), (0, bus_cols - 13)))
    branch = np.pad(case["branch"][:, :13], ((0, 0), (0, branch_cols - 13)))
    gen = case["gen"].copy()
    index = {int(number): i for i, number in enumerate(bus[:, 0])}
    bus[:, 0] = np.arange(len(bus))
    for column in (0, 1):
        branch[:, column] = [index[int(number)] for number in branch[:, column]]
    gen[:, 0] = [index[int(number)] for number in gen[:, 0]]
    active = np.isin(np.arange(len(bus)), gen[gen[:, 7] > 0, 0])
    ref = np.flatnonzero((bus[:, 1] == 3) & active)
    pv = np.flatnonzero((bus[:, 1] == 2) & active)
    pq = np.flatnonzero((bus[:, 1] == 1) | (~active & (bus[:, 1] != 4)))
    base = setup["base_mva"]
    y = makeYbus(base, bus, branch)[0].tocsr()
    return (
        y,
        ref,
        pv,
        pq,
        dict(baseMVA=base, bus=bus, branch=branch, gen=gen, internal={}),
    )
