"""CS1 transmission scaling: complete episodes, current IPPO, explicit records."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time

from transnet_common import EPISODE_STEPS, HIDDEN_DIMS, PPO_EPOCHS, PROTOCOL, SEED


ROOT = Path(__file__).resolve().parents[2]
STUDY = Path(__file__).resolve().parent


def source_hashes(root=ROOT):
    paths = [*sorted((root / "src/sageflex").rglob("*.py")),
             *sorted((root / "benchmarks/case_study_1").glob("*.py")),
             root / "uv.lock", root / "pyproject.toml",
             root / "benchmarks/epymarl/run_transnet_scaling.sh"]
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths}


def capture_source(destination):
    """Hash the bytes actually executed, including uncommitted numerical work."""
    shutil.copytree(ROOT / "src", destination / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(STUDY, destination / "benchmarks/case_study_1",
                    ignore=shutil.ignore_patterns("results", "__pycache__"))
    (destination / "benchmarks/epymarl").mkdir()
    for relative in ("uv.lock", "pyproject.toml", "benchmarks/epymarl/run_transnet_scaling.sh"):
        shutil.copyfile(ROOT / relative, destination / relative)
    hashes = source_hashes(destination)
    if hashes != source_hashes():
        raise RuntimeError("Working source changed while capturing it; wait for the edit to finish.")
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return hashes, digest


def hardware_metadata():
    cpu_lines = Path("/proc/cpuinfo").read_text().splitlines()
    cpu_model = next(line.split(":", 1)[1].strip() for line in cpu_lines if line.startswith("model name"))
    memory_line = next(line for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemTotal:"))
    gpu_query = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,name,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    ], text=True)
    relevant_packages = {"jax", "jaxlib", "jax-cuda13-plugin", "jax-cuda13-pjrt",
                         "numpy", "scipy", "pandapower", "flax", "optax", "spineax",
                         "nvidia-cudss-cu13"}
    package_versions = {installed.metadata["Name"]: installed.version for installed in
                        distributions() if installed.metadata["Name"] in relevant_packages}
    return {"cpu_model": cpu_model, "system_ram_bytes": int(memory_line.split()[1]) * 1024,
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "gpu_inventory": gpu_query.strip().splitlines(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "platform": platform.platform(), "python": sys.version,
            "packages": package_versions}


def experiment_jobs(parameters, dataset_path, output):
    """Keep population and environment sweeps distinct, sharing identical jobs."""
    specifications = [("agent_scaling", n, parameters.sageflex_agent_envs)
                      for n in parameters.agents]
    if not parameters.skip_env_sweep:
        specifications += [("environment_scaling", parameters.fixed_agent, batch)
                           for batch in parameters.jax_envs]
    jobs = {}
    for sweep, num_agents, batch in specifications:
        for framework, num_envs, updates in [
            ("epymarl", 10, parameters.n_updates),
            ("sageflex", batch, parameters.sageflex_updates),
        ]:
            if ((framework == "epymarl" and parameters.skip_epymarl)
                    or (framework == "sageflex" and parameters.skip_sageflex)):
                continue
            key = f"{framework}_n{num_agents}_b{num_envs}_u{updates}"
            if key in jobs:
                jobs[key]["sweeps"].append({"name": sweep, "num_agents": num_agents, "num_envs": batch})
                continue
            jobs[key] = {
                "id": key, "experiment": "cs1_transnet_scaling", "protocol": PROTOCOL,
                "framework": framework, "num_agents": num_agents, "num_envs": num_envs,
                "updates": updates, "episode_steps": EPISODE_STEPS,
                "transitions_per_update": num_envs * EPISODE_STEPS,
                "action_type": "discrete", "discrete_action_bins": 5,
                "compilation_boundary": "update" if framework == "sageflex" else "eager_pytorch",
                "hidden_dims": list(HIDDEN_DIMS), "ppo_epochs": PPO_EPOCHS, "seed": SEED,
                "activation": "relu", "evaluation_rollouts": False,
                "learner_details": (
                    {"advantage": "GAE", "gae_lambda": 0.95, "adam_epsilon": 1e-5,
                     "optimizer": "joint_actor_critic", "value_loss_coefficient": 0.25}
                    if framework == "sageflex" else
                    {"advantage": "n_step", "q_nstep": 5, "adam_epsilon": 1e-8,
                     "optimizer": "separate_actor_critic", "target_critic_tau": 0.01}
                ),
                "transmission_case": parameters.transmission_case,
                "capacity_scaler": parameters.capacity_scaler,
                "line_mva_limit": parameters.line_mva_limit,
                "max_iterations": parameters.max_iterations, "tolerance": parameters.tolerance,
                "linear_solver": parameters.linear_solver if framework == "sageflex" else "pandapower_nr",
                "dataset_path": str(dataset_path), "data_size": parameters.data_size,
                "epymarl_source": str(ROOT / "benchmarks/epymarl/epymarl"),
                "epymarl_results_path": str(output / "epymarl_runs"),
                "sweeps": [{"name": sweep, "num_agents": num_agents, "num_envs": batch}],
            }
    return list(jobs.values())


def summarize_record(job, progress, process_seconds, return_code, timed_out):
    completed = progress.get("completed_updates", 0)
    update_times = progress.get("update_seconds", [])
    # SAGEflex discards its compilation update; EPyMARL's first update is warm-up.
    steady_times = update_times if job["framework"] == "sageflex" else update_times[1:]
    completed_steps = completed * job["transitions_per_update"]
    is_complete = not timed_out and return_code == 0 and completed == job["updates"]
    status = "completed" if is_complete else "timeout" if timed_out else "failed"
    process_throughput = completed_steps / process_seconds if completed_steps else None
    steady_seconds = sum(steady_times)
    steady_throughput = len(steady_times) * job["transitions_per_update"] / steady_seconds if steady_times else None
    return {
        **job, "status": status, "return_code": return_code,
        "completed_updates": completed, "completed_transitions": completed_steps,
        "process_seconds": process_seconds, "process_env_transitions_per_second": process_throughput,
        "process_agent_transitions_per_second": process_throughput * job["num_agents"] if process_throughput is not None else None,
        "steady_measured_updates": len(steady_times), "steady_update_seconds": steady_times,
        "steady_env_transitions_per_second": steady_throughput,
        "steady_agent_transitions_per_second": steady_throughput * job["num_agents"] if steady_throughput is not None else None,
        "compile_first_update_seconds": progress.get("compile_first_update_seconds"),
        "first_epymarl_update_seconds": update_times[0] if update_times and job["framework"] == "epymarl" else None,
        "progress": progress,
    }


def execute_job(job, parameters, output, source_snapshot, source_digest):
    job_path = output / f"{job['id']}.job.json"
    job_path.write_text(json.dumps(job, indent=2) + "\n")
    environment = os.environ.copy()
    environment.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       MPLCONFIGDIR="/tmp/sageflex-cs1-mpl", PYTHONUNBUFFERED="1",
                       XDG_CACHE_HOME=str(output / "cache"))
    if job["framework"] == "sageflex":
        executable = sys.executable
        script = source_snapshot / "benchmarks/case_study_1/sageflex_run.py"
        environment.update(JAX_PLATFORMS=parameters.jax_platform,
                           XLA_PYTHON_CLIENT_PREALLOCATE="false")
        environment["PYTHONPATH"] = str(source_snapshot / "src")
        timeout = parameters.sageflex_timeout_sec
    else:
        executable = parameters.epymarl_python
        script = source_snapshot / "benchmarks/case_study_1/epymarl_run.py"
        environment["CUDA_VISIBLE_DEVICES"] = ""
        environment.pop("PYTHONPATH", None)
        timeout = parameters.epymarl_timeout_sec
    command = [str(executable), str(script), str(job_path)]
    print(f"Running {job['id']} ({job['num_envs']} x {EPISODE_STEPS} steps/update)", flush=True)
    started = time.perf_counter()
    timed_out = False
    with (output / f"{job['id']}.log").open("w") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return_code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid, signal.SIGTERM)
            try:
                return_code = process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                return_code = process.wait()
    elapsed = time.perf_counter() - started
    progress_path = job_path.with_suffix(".progress.json")
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    record = summarize_record(job, progress, elapsed, return_code, timed_out)
    record.update(source_sha256=source_digest, command=command)
    (output / f"{job['id']}.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(f"  {record['status']}: {record['completed_updates']}/{job['updates']} updates, {elapsed:.2f}s", flush=True)
    return record


def run_experiments(parameters):
    output = Path(parameters.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    dataset_path = Path(parameters.input_dir).resolve() if parameters.input_dir else output / "inputs"
    if parameters.input_dir is None:
        preparation_environment = {**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(ROOT / "src"),
                                   "MPLCONFIGDIR": "/tmp/sageflex-cs1-mpl"}
        subprocess.run([sys.executable, str(STUDY / "prepare.py"), str(dataset_path),
                        str(parameters.data_size), parameters.transmission_case],
                       env=preparation_environment, cwd=ROOT, check=True)
    source_snapshot = output / "source"
    hashes, source_digest = capture_source(source_snapshot)
    epymarl = ROOT / "benchmarks/epymarl/epymarl"
    shutil.copytree(epymarl / "src", source_snapshot / "epymarl/src",
                    ignore=shutil.ignore_patterns("__pycache__"))
    epymarl_hashes = {
        str(path.relative_to(source_snapshot / "epymarl")): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((source_snapshot / "epymarl/src").rglob("*")) if path.is_file()
    }
    input_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in sorted(dataset_path.iterdir()) if path.is_file()}
    source_metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "source_sha256": source_digest,
        "files": hashes, "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True),
        "hardware": hardware_metadata(), "protocol": PROTOCOL,
        "input_files": input_hashes,
        "epymarl": {
            "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=epymarl, text=True).strip(),
            "git_status": subprocess.check_output(["git", "status", "--porcelain"], cwd=epymarl, text=True),
            "files": epymarl_hashes,
        },
        "source_snapshots": [{"directory": "source", "source_sha256": source_digest, "files": hashes}],
    }
    (output / "metadata.json").write_text(json.dumps(source_metadata, indent=2) + "\n")
    jobs = experiment_jobs(parameters, dataset_path, output)
    # EPyMARL results do not depend on SAGEflex learner implementation changes.
    jobs.sort(key=lambda job: job["framework"] != "epymarl")
    records = []
    started_sageflex = False
    for job in jobs:
        job["epymarl_source"] = str(output / "source/epymarl")
        if job["framework"] == "sageflex" and not started_sageflex:
            started_sageflex = True
            # Follow production updates completed while the CPU reference ran.
            if source_hashes() != hashes:
                source_snapshot = output / "source_sageflex"
                hashes, source_digest = capture_source(source_snapshot)
                source_metadata["source_snapshots"].append({
                    "directory": "source_sageflex", "source_sha256": source_digest, "files": hashes,
                })
                source_metadata.update(source_sha256=source_digest, files=hashes)
                print("Captured the latest SAGEflex source before GPU timing.", flush=True)
        records.append(execute_job(job, parameters, output, source_snapshot, source_digest))
        (output / "results.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
    columns = ["id", "framework", "num_agents", "num_envs", "episode_steps", "status",
               "completed_updates", "completed_transitions", "process_seconds",
               "process_env_transitions_per_second", "steady_env_transitions_per_second",
               "compile_first_update_seconds"]
    with (output / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    source_metadata["working_source_changed_during_run"] = source_hashes() != hashes
    (output / "metadata.json").write_text(json.dumps(source_metadata, indent=2) + "\n")
    print(f"Saved {len(records)} records to {output}", flush=True)
    return records


def main():
    # CS1 EPyMARL comparison; this does not run the separate JIT-boundary study.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agents", default="10,100,300,500,1000")
    parser.add_argument("--fixed-agent", type=int, default=1000)
    parser.add_argument("--jax-envs", default="10,60,120,240,480")
    parser.add_argument("--sageflex-agent-envs", type=int, default=10)
    parser.add_argument("--n-updates", type=int, default=30)
    parser.add_argument("--sageflex-updates", type=int, default=2)
    parser.add_argument("--epymarl-timeout-sec", type=float, default=300)
    parser.add_argument("--sageflex-timeout-sec", type=float, default=600)
    parser.add_argument("--data-size", type=int, default=32)
    parser.add_argument("--input-dir", help="Reuse an explicitly selected verified input package.")
    parser.add_argument("--transmission-case", default="GBnetwork")
    parser.add_argument("--capacity-scaler", type=float, default=10.0)
    parser.add_argument("--line-mva-limit", type=float, default=2500.0)
    parser.add_argument("--max-iterations", type=int, default=100)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--linear-solver", default="spineax_cudss")
    parser.add_argument("--jax-platform", default="cuda")
    parser.add_argument("--epymarl-python", default=os.environ.get(
        "EPYMARL_PYTHON", str(ROOT / ".cache/epymarl/conda-envs/epymarl/bin/python")))
    parser.add_argument("--skip-epymarl", action="store_true")
    parser.add_argument("--skip-sageflex", action="store_true")
    parser.add_argument("--skip-env-sweep", action="store_true")
    parser.add_argument("--output-dir", default=str(STUDY / "results" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")))
    parameters = parser.parse_args()
    parameters.agents = tuple(int(number) for number in parameters.agents.split(","))
    parameters.jax_envs = tuple(int(number) for number in parameters.jax_envs.split(","))
    records = run_experiments(parameters)
    if any(record["status"] == "failed" for record in records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
