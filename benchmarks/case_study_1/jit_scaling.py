"""Launch policy-environment and outer-JIT controls as source-frozen GPU jobs."""

import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from benchmarks.case_study_1.run import ROOT, capture_source, hardware_metadata, source_hashes


BOUNDARIES = ("host_bridge", "split_device", "step", "rollout", "update", "trainer")
BOUNDARY_DEFINITIONS = {
    "host_bridge": "Separate GPU policy/sampling and environment programs; actions and next observations each round-trip through host every step.",
    "split_device": "Separate GPU policy/sampling and environment programs; Python controls the rollout while all interaction arrays stay on GPU.",
    "step": "Policy evaluation, sampling and environment transition in one compiled GPU step; Python rollout loop.",
    "rollout": "One compiled reset and temporal rollout; separate compiled learning.",
    "update": "One compiled complete rollout and learner update.",
    "trainer": "One compiled scan of the complete numerical trainer.",
}


def experiment_jobs(parameters, dataset_path):
    jobs = []
    for environment_index, environment in enumerate(parameters.jit_envs):
        network = parameters.jit_network if environment == "DistNetEnv" else "hems"
        agents = parameters.jit_distnet_agents if environment == "DistNetEnv" else parameters.jit_agents
        for batch_index, batch in enumerate(parameters.jit_batches):
            for seed_index, seed in enumerate(parameters.jit_seeds):
                # Rotate execution order to avoid always measuring a boundary first.
                shift = (environment_index + batch_index + seed_index) % len(BOUNDARIES)
                order = BOUNDARIES[shift:] + BOUNDARIES[:shift]
                for boundary in order:
                    jobs.append({
                        "id": f"{environment}_{network}_n{agents}_b{batch}_s{seed}_{boundary}",
                        "experiment": "cs1_jit_boundaries", "environment": environment,
                        "network": network, "boundary": boundary, "num_agents": agents,
                        "num_envs": batch, "seed": seed, "episode_steps": 96,
                        "trainer_updates": parameters.jit_updates, "repetitions": parameters.jit_repetitions,
                        "hidden_dims": list(parameters.jit_hidden_dims), "ppo_epochs": parameters.jit_ppo_epochs,
                        "action_type": "continuous", "algorithm": "IPPO", "activation": "tanh",
                        "dataset_path": str(dataset_path), "training_profile_seed": seed + 1000,
                        "network_seed": 42, "assignment_seed": 42,
                        "initial_state_reused_each_repetition": True,
                        "preloaded_training_sequence_reused_each_repetition": True,
                        "benchmark_solver_failure_cost_sentinel": True,
                        "boundary_definition": BOUNDARY_DEFINITIONS[boundary],
                        "interaction_host_materialization": boundary == "host_bridge",
                        "distribution_power_flow": "explicit_zbus" if environment == "DistNetEnv" else None,
                        "linear_solver": "native_bicgstab" if environment == "DistNetEnv" else None,
                        "timing": "Synchronized complete numerical trainer divided by its complete updates. Profile loading/transfers, compilation, warm-up and evaluation are excluded; host_bridge action/observation transfers and synchronization are included.",
                    })
    return jobs


def summarize_record(job, progress, elapsed, return_code, timed_out):
    completed = progress.get("completed_updates", 0)
    times = progress.get("trainer_seconds", [])
    requested = job["trainer_updates"] * job["repetitions"]
    status = "completed" if return_code == 0 and completed == requested and not timed_out else "timeout" if timed_out else "failed"
    verified = progress.get("complete_episode_verification", {}).get("status") == "passed"
    mean_seconds = sum(times) / completed if completed and verified and status != "failed" else None
    return {**job, "status": status, "return_code": return_code, "process_seconds": elapsed,
            "completed_updates": completed, "completed_transitions": completed * job["num_envs"] * job["episode_steps"],
            "mean_update_seconds": mean_seconds,
            "env_transitions_per_second": job["num_envs"] * job["episode_steps"] / mean_seconds if mean_seconds else None,
            "update_seconds_samples": [seconds / job["trainer_updates"] for seconds in times],
            "compile_seconds": progress.get("compile_seconds"), "warmup_seconds": progress.get("warmup_seconds"),
            "progress": progress}


def run_experiments(parameters):
    output = Path(parameters.output_dir).resolve()
    output.mkdir(parents=True)
    dataset = output / "inputs"
    shutil.copytree(Path(parameters.jit_dataset).resolve(), dataset)
    inputs = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
              for path in sorted(dataset.iterdir()) if path.is_file()}
    source = output / "source"
    hashes, digest = capture_source(source)
    metadata = {
        "experiment": "cs1_jit_boundaries", "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": digest, "files": hashes, "input_files": inputs,
        "hardware": hardware_metadata(),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True),
        "paper_sha256": hashlib.sha256((ROOT / "sageflex-paper/main.tex").read_bytes()).hexdigest(),
        "paper_hardware_override": "User requests physical GPU1 RTX A6000.",
        "measurement_protocol": {
            "boundaries": list(BOUNDARIES), "steady_timing": "Full numerical trainer wall time / trainer_updates",
            "boundary_definitions": BOUNDARY_DEFINITIONS,
            "compilation": "Sum of explicit outer program lower().compile() calls; traced-shape preparation is separate.",
            "warmup": "One discarded complete numerical trainer before measured repetitions.",
            "repetitions": "Replay the identical full training sequence from the identical initial learner state; never retain warm-up learning.",
            "synchronization": "Complete final learner state and every update metric, once at each full trainer boundary.",
            "inputs": "Identical training-only complete episodes preloaded and transferred before timing in every mode.",
            "interaction_transfers": "Only host_bridge transfers action and observation payloads GPU-to-host-to-GPU each step. Split_device returns control to Python without materializing those arrays on host. Parameters, environment state and learner calculations remain on GPU in both controls.",
            "inner_kernels": "Existing environment/physics/GAE/loss/Adam kernels retained; only outer boundary differs.",
        },
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    records = []
    for job in experiment_jobs(parameters, dataset):
        job.update(source_sha256=digest, verification_dir=str(output / "verification"))
        job_path = output / f"{job['id']}.job.json"
        job_path.write_text(json.dumps(job, indent=2) + "\n")
        environment = {**os.environ, "JAX_PLATFORMS": parameters.jax_platform,
                       "PYTHONPATH": os.pathsep.join((str(source / "src"), str(source))), "PYTHONUNBUFFERED": "1",
                       "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                       "XDG_CACHE_HOME": str(output / "cache"), "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
                       "JAX_ENABLE_COMPILATION_CACHE": "false"}
        command = [sys.executable, str(source / "benchmarks/case_study_1/jit_worker.py"), str(job_path)]
        print(f"Running {job['id']}", flush=True)
        started = time.perf_counter()
        timed_out = False
        with (output / f"{job['id']}.log").open("w") as log:
            process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            try:
                return_code = process.wait(timeout=parameters.jit_timeout_sec)
            except subprocess.TimeoutExpired:
                timed_out = True
                os.killpg(process.pid, signal.SIGTERM)
                return_code = process.wait()
        progress_path = job_path.with_suffix(".progress.json")
        progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
        record = summarize_record(job, progress, time.perf_counter() - started, return_code, timed_out)
        record.update(source_sha256=digest, command=command)
        (output / f"{job['id']}.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        records.append(record)
        (output / "results.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
        print(f"  {record['status']}: {record['completed_updates']} updates, {record['mean_update_seconds']} s/update", flush=True)
    columns = ["id", "environment", "network", "boundary", "num_agents", "num_envs", "seed",
               "status", "completed_updates", "mean_update_seconds", "env_transitions_per_second", "compile_seconds"]
    with (output / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader(); writer.writerows(records)
    metadata["working_source_changed_during_run"] = source_hashes() != hashes
    metadata["changed_working_files"] = [name for name, sha in source_hashes().items() if sha != hashes.get(name)]
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return records
