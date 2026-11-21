"""Materialize the explicit synthetic CS1 dataset and common transmission case."""

import csv
import json
from pathlib import Path
import sys

import numpy as np

from benchmarks.case_study_1.transnet_common import EPISODE_STEPS, synthetic_profiles


def prepare_inputs(destination: Path, episode_count: int, case_name: str) -> None:
    from pandapower.converter.pypower.to_ppc import to_ppc
    import pandapower.networks as networks
    from sageflex.data.verification import verify_data_package

    destination.mkdir(parents=True, exist_ok=True)
    profiles = synthetic_profiles(episode_count)
    groups = {}
    columns = {
        "agent": ("agent_id", ("import_price", "export_price"),
                  ("import_price__GBP_per_kWh", "export_price__GBP_per_kWh")),
        "demand": ("device_id", ("demand",), ("demand__unitless",)),
        "solar": ("device_id", ("solar",), ("solar__unitless",)),
    }
    for group, (identifier, signals, headers) in columns.items():
        with (destination / f"{group}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("time_idx", identifier, *headers))
            for time_index in range(episode_count * EPISODE_STEPS):
                episode, step = divmod(time_index, EPISODE_STEPS)
                writer.writerow((time_index, "profile_0", *[
                    float(profiles[signal][episode, step]) for signal in signals
                ]))
        groups[group] = {
            "file": f"{group}.csv", "id_column": identifier,
            "signals": dict(zip(signals, headers, strict=True)),
        }
    manifest = {
        "schema_version": "0.3.0", "dataset_id": "cs1-synthetic-transnet",
        "time_axis": {"column": "time_idx", "step": 1, "interval_seconds": 900},
        "groups": groups,
    }
    plan = {
        "schema_version": "1.0.0", "episode_hours": 24,
        "episode_steps": EPISODE_STEPS, "episode_count": episode_count,
        "interval_minutes": 15,
        "groups": {name: {
            "origin": "user", "requested_source_count": 1,
            "required_steps_per_source": episode_count * EPISODE_STEPS,
        } for name in groups}, "warnings": [],
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (destination / "data-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    verify_data_package(destination, print_fn=lambda message: None)

    network = getattr(networks, case_name)()
    case = to_ppc(network, calculate_voltage_angles=True, init="flat", mode="pf",
                  voltage_depend_loads=False)
    np.savez(destination / "case.npz", baseMVA=case["baseMVA"],
             bus=case["bus"], gen=case["gen"], branch=case["branch"])
    np.savez(destination / "profiles.npz", **profiles)
    print(json.dumps({"case": case_name, "buses": len(case["bus"]),
                      "branches": len(case["branch"]), "episodes": episode_count}))


if __name__ == "__main__":
    prepare_inputs(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
