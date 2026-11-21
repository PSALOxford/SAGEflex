"""Independent OpenDSS or pandapower voltage and load-derivative checks on saved inputs."""

import argparse
import json
from pathlib import Path
import pickle
from types import SimpleNamespace

import numpy as np

from benchmarks.case_study_2.batch_cases import distribution_case, transmission_case
from benchmarks.case_study_2.batch_references import PandapowerBatchReference
from benchmarks.case_study_2.compact_opendss import CompactOpenDSSReference
from benchmarks.case_study_2.joint_direct import CATALOG, DIRECTION_SEED, ROOT, digest, save
from benchmarks.numerics.power_flow.opendss_reference import OpenDSSReference


def independent_case(case):
    catalog = json.loads(CATALOG.read_text())
    row = next(r for r in catalog["gpu"] if r["measurement"]["case"] == case and r["measurement"]["batch_size"] == 100)
    path = Path(row["source_report"])
    assert digest(path) == row["source_report_sha256"]
    source = json.loads(path.read_text())
    with np.load(path.parent / "inputs.npz") as inputs:
        multipliers = inputs["multipliers"]
    nominal = np.load(path.parent / "nominal-load.npy")
    rated = np.load(path.parent / "voltage-rows.npy")
    canonical = Path(source["invocation"].get("canonical_directory") or path.parent)
    options = SimpleNamespace(case=case, solver="sparsax_klu", power_flow="implicit_zbus",
                              batch_sizes=(1,), max_iterations=100, tolerance=1e-8, reference="prepared")
    factory = distribution_case if source["kind"] == "distribution" else transmission_case
    # The published compact runs retain the physical SI admittance and source phasors.
    candidates = (canonical, ROOT / "benchmarks/case_study_2/results/2026-11-16-merged-cpu-catalogue/prepared-oracles" / case,
                  ROOT / "benchmarks/case_study_2/results/2026-11-16-compact-prepared-fork" / case / "canonical")
    saved_setup = next((p / "setup.pkl" for p in candidates if (p / "setup.pkl").is_file()), None)
    if saved_setup:
        with saved_setup.open("rb") as stream:
            setup = pickle.load(stream)
        normalization = max(np.abs(nominal).sum(), 1.)
    else:
        network, _, _, first, setup, contract = factory(options, np.random.default_rng(source["seed"]))
        np.testing.assert_array_equal(first, multipliers[:1])
        np.testing.assert_array_equal(rated, contract["voltage_rows"])
        if source["kind"] == "distribution":
            normalization = max(np.abs(np.asarray(network.feeder.base_sw) / 1000).sum()
                                + np.abs(np.asarray(network.feeder.base_sd) / 1000).sum(), 1.)
        else:
            normalization = max(np.abs(np.asarray(network.fixed_p_load_pu)).sum() * network.base_mva * 1000, 1.)
    np.testing.assert_array_equal(nominal, setup["nominal_load_kVA"])
    if source["kind"] == "transmission":
        from pandapower.pypower.newtonpf import newtonpf

        reference = PandapowerBatchReference(setup)
        lookup = reference.network._pd2ppc_lookups["bus"]
        load_rows = lookup[reference.network.load.bus.to_numpy()[setup["active_loads"]]]
        solve_lookup = setup["solve_bus_lookup"]
        active_bus = (solve_lookup >= 0) & (solve_lookup < setup["num_solve_buses"])
        order = np.empty(setup["num_solve_buses"], dtype=int)
        order[solve_lookup[active_bus]] = lookup[active_bus]
        selected = setup["active_loads"] & (nominal != 0)
        def solve(scales):
            injection = reference.nominal_power.copy()
            np.add.at(injection, load_rows, ((1 - scales) * nominal)[setup["active_loads"]] / (1000 * setup["base_mva"]))
            voltage, success, *_ = newtonpf(reference.ybus, injection, reference.voltage_initial.copy(),
                reference.ref, reference.pv, reference.pq, reference.ppci, reference.options)
            current = reference.ybus @ voltage
            slack_kW = (voltage[reference.ref] * np.conj(current[reference.ref])).real.sum() * setup["base_mva"] * 1000.
            magnitudes = np.abs(voltage[order])
            return bool(success), magnitudes, slack_kW / normalization + .1 * magnitudes[rated].mean()
    else:
        selected = np.ones(len(nominal), bool)
        compact = setup.get("representation") == "compact"
        reference = CompactOpenDSSReference(setup) if compact else OpenDSSReference(setup["network"])
        yslack = setup["admittance_S"][:3] if compact else reference.slack_admittance
        def solve(scales):
            powers = scales * nominal
            if compact:
                reference.set_load_powers_kVA(powers)
            else:
                for name, power in zip(setup["load_names"], powers, strict=True):
                    reference.engine.Loads.Name(name)
                    reference.engine.Loads.kW(float(power.real))
                    reference.engine.Loads.kvar(float(power.imag))
            success = reference.solve()
            measured = np.asarray(reference.engine.Circuit.YNodeVArray()).view(np.complex128)
            if compact:
                voltage = measured[reference.node_rows]
            else:
                voltage = np.zeros(reference.num_bus_phases, dtype=np.complex128)
                active = reference.phase_rows >= 0
                voltage[active] = measured[reference.phase_rows[active]]
            slack_kW = (voltage[:3] * np.conj(yslack @ voltage)).real.sum() / 1000.
            magnitudes = reference.bus_voltage_pu()
            return bool(success), magnitudes, slack_kW / normalization + .1 * magnitudes[rated].mean()
    signs = np.zeros(len(nominal))
    signs[selected] = np.random.default_rng(DIRECTION_SEED).choice((-1., 1.), size=selected.sum())
    return solve, multipliers, (selected.astype(float), signs), source, float(normalization)


def measure(case, folder):
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / "report.json"
    solve, inputs, directions, source, normalization = independent_case(case)
    report = dict(case=case, kind=source["kind"], multipliers_sha256=source["multipliers_sha256"],
                  normalization=normalization, driver_sha256=digest(__file__), phase="scenarios", scenarios=[])
    voltages = None
    for index, load in enumerate(inputs):
        valid, voltage, objective = solve(load)
        if voltages is None:
            voltages = np.lib.format.open_memmap(folder / "external-voltage.npy", mode="w+",
                                                 dtype=np.float64, shape=(len(inputs), len(voltage)))
        voltages[index] = voltage
        operating_point = dict(converged=valid, finite=bool(np.isfinite(voltage).all()),
                               objective=float(objective) if np.isfinite(objective) else None, fd={})
        for name, direction in zip(("sum", "signed"), directions, strict=True):
            samples = []
            if valid and operating_point["finite"]:
                # Use the same flat or no-load start for every perturbed external solve.
                steps = (.001, .0005, .00025, .000125) if source["kind"] == "transmission" else (.001,)
                for step in steps:
                    plus, _, upper = solve(load * (1 + step * direction))
                    minus, _, lower = solve(load * (1 - step * direction))
                    derivative = (upper - lower) / (2*step)
                    samples.append(dict(step=step, converged=bool(plus and minus),
                                        derivative=float(derivative) if np.isfinite(derivative) else None))
                    if len(samples) >= 2:
                        last, prev = samples[-1], samples[-2]
                        if (last["converged"] and prev["converged"] and last["derivative"] is not None
                            and prev["derivative"] is not None and
                            abs(derivative - prev["derivative"]) <= 2e-4 * max(1., abs(derivative))):
                            break
            operating_point["fd"][name] = samples
        report["scenarios"].append(operating_point)
        if index % 10 == 0:
            voltages.flush()
            save(out, report)
    voltages.flush()
    report["phase"] = "complete"
    save(out, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    measure(args.case, args.output)
