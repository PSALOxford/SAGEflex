"""Extend the EPyMARL comparison across explicit transmission network sizes."""

from copy import copy
from datetime import datetime, timezone
import json
from pathlib import Path

from benchmarks.case_study_1.run import run_experiments


def run_network_scaling(parameters):
    output = Path(parameters.output_dir).resolve()
    output.mkdir(parents=True)
    records, campaigns = [], {}
    for case in parameters.transmission_cases:
        case_parameters = copy(parameters)
        case_parameters.transmission_case = case
        case_parameters.output_dir = str(output / case)
        case_parameters.skip_env_sweep = True
        if parameters.network_input_root:
            case_parameters.input_dir = str(Path(parameters.network_input_root).resolve() / case / "inputs")
        selected = run_experiments(case_parameters)
        metadata_path = output / case / "metadata.json"
        metadata = json.loads(metadata_path.read_text())
        campaigns[case] = {"metadata": f"{case}/metadata.json", "source_sha256": metadata["source_sha256"],
                           "network_bus_count": metadata["network_bus_count"],
                           "network_branch_count": metadata["network_branch_count"]}
        for record in selected:
            records.append({**record, "raw_record": f"{case}/{record['id']}.json"})
        (output / "results.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
        (output / "metadata.json").write_text(json.dumps({
            "experiment": "cs1_epymarl_network_scaling", "created_utc": datetime.now(timezone.utc).isoformat(),
            "campaigns": campaigns, "agents": list(parameters.agents),
            "num_envs": parameters.sageflex_agent_envs,
            "note": "Separate discrete-IPPO system comparison, not a controlled JIT ablation.",
        }, indent=2) + "\n")
    return records


def run_worker_scaling(parameters):
    """Compare persistent EPyMARL process counts on the same prepared inputs."""
    output = Path(parameters.output_dir).resolve()
    output.mkdir(parents=True)
    records, campaigns = [], {}
    for case in parameters.transmission_cases:
        input_dir = (Path(parameters.network_input_root).resolve() / case / "inputs"
                     if parameters.network_input_root else None)
        for workers in parameters.epymarl_workers:
            case_parameters = copy(parameters)
            case_parameters.transmission_case = case
            case_parameters.epymarl_envs = workers
            case_parameters.skip_sageflex = True
            case_parameters.skip_epymarl = False
            case_parameters.skip_env_sweep = True
            case_parameters.output_dir = str(output / case / f"workers_{workers}")
            case_parameters.input_dir = str(input_dir) if input_dir is not None else None
            selected = run_experiments(case_parameters)
            if input_dir is None:
                input_dir = Path(case_parameters.output_dir) / "inputs"
            metadata_path = Path(case_parameters.output_dir) / "metadata.json"
            metadata = json.loads(metadata_path.read_text())
            campaigns[f"{case}/workers_{workers}"] = {
                "metadata": str(metadata_path.relative_to(output)),
                "source_sha256": metadata["source_sha256"],
                "input_files": metadata["input_files"],
            }
            for record in selected:
                raw = f"{case}/workers_{workers}/{record['id']}.json"
                records.append({**record, "record_id": raw.removesuffix(".json"),
                                "raw_record": raw})
            (output / "results.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
            (output / "metadata.json").write_text(json.dumps({
                "experiment": "cs1_epymarl_worker_scaling",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "campaigns": campaigns, "agents": list(parameters.agents),
                "worker_counts": list(parameters.epymarl_workers),
                "process_timeout_seconds": parameters.epymarl_timeout_sec,
                "target_updates": parameters.n_updates,
                "scope": "Worker count and environment batch change together; compare observed environment throughput, not equal-work update latency.",
            }, indent=2) + "\n")
    return records
