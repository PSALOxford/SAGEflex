"""CS1 compiled learning: JIT boundaries and transmission scaling."""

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

from benchmarks.case_study_1.transnet_common import EPISODE_STEPS, HIDDEN_DIMS, PPO_EPOCHS, PROTOCOL, SEED, load_case


ROOT = Path(__file__).resolve().parents[2]
STUDY = Path(__file__).resolve().parent


def source_hashes(root=ROOT):
    paths = [*sorted((root / "src/sageflex").rglob("*.py")),
             *sorted((root / "benchmarks/case_study_1").glob("*.py")),
             root / "uv.lock", root / "pyproject.toml",
             root / "benchmarks/paper_style.py",
             root / "benchmarks/epymarl/run_transnet_scaling.sh"]
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths}


def capture_source(destination):
    """Hash the bytes actually executed, including uncommitted numerical work."""
    shutil.copytree(ROOT / "src", destination / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(STUDY, destination / "benchmarks/case_study_1",
                    ignore=shutil.ignore_patterns("results", "__pycache__"))
    (destination / "benchmarks/epymarl").mkdir()
    for relative in ("uv.lock", "pyproject.toml", "benchmarks/paper_style.py",
                     "benchmarks/epymarl/run_transnet_scaling.sh"):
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
            ("epymarl", parameters.epymarl_envs, parameters.n_updates),
            ("sageflex", batch, parameters.sageflex_updates),
        ]:
            if ((framework == "epymarl" and parameters.skip_epymarl)
                    or (framework == "sageflex" and parameters.skip_sageflex)):
                continue
            key = f"{framework}_n{num_agents}_b{num_envs}_u{updates}"
            sweep_point = {"name": sweep, "num_agents": num_agents,
                           "num_envs": num_envs if sweep == "agent_scaling" else batch}
            if key in jobs:
                jobs[key]["sweeps"].append(sweep_point)
                continue
            jobs[key] = {
                "id": key, "experiment": "cs1_transnet_scaling", "protocol": PROTOCOL,
                "system_timing_protocol": "archived-process-and-training-windows-v1",
                "framework": framework, "num_agents": num_agents, "num_envs": num_envs,
                "updates": updates, "episode_steps": EPISODE_STEPS,
                "transitions_per_update": num_envs * EPISODE_STEPS,
                "action_type": "discrete", "discrete_action_bins": 5,
                "compilation_boundary": "update" if framework == "sageflex" else "eager_pytorch",
                "hidden_dims": list(HIDDEN_DIMS), "ppo_epochs": PPO_EPOCHS, "seed": SEED,
                "activation": "relu", "evaluation_rollouts": False,
                "prepared_power_flow": framework == "epymarl",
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
                "sweeps": [sweep_point],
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
    # Archive-compatible system timing keeps EP subprocess wall time and the
    # SAGEflex whole-training window; neither discards an EP training update.
    if job["framework"] == "epymarl":
        observed_steps = progress.get("observed_env_transitions")
        training_seconds = process_seconds
        total_seconds = process_seconds
    else:
        training_seconds = progress.get("train_only_seconds")
        observed_steps = completed_steps if training_seconds is not None else None
        warmup_seconds = progress.get("compile_first_update_seconds")
        total_seconds = training_seconds + warmup_seconds if training_seconds is not None and warmup_seconds is not None else None
    usable = status in {"completed", "timeout"}
    training_throughput = observed_steps / training_seconds if usable and observed_steps and training_seconds else None
    total_throughput = observed_steps / total_seconds if usable and observed_steps and total_seconds else None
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
        "observed_env_transitions": observed_steps,
        "archive_training_seconds": training_seconds,
        "archive_total_seconds": total_seconds,
        "archive_env_transitions_per_second": training_throughput,
        "archive_agent_transitions_per_second": training_throughput * job["num_agents"] if training_throughput else None,
        "archive_total_env_transitions_per_second": total_throughput,
        "archive_timing_scope": (
            "EPyMARL successful training environment steps / subprocess wall time, including partial rollouts."
            if job["framework"] == "epymarl" else
            "SAGEflex complete training environment steps / whole post-warm-up training wall time."
        ),
        "progress": progress,
    }


def execute_job(job, parameters, output, source_snapshot, source_digest):
    if job["framework"] == "epymarl":
        progress_directory = output / f"{job['id']}.env_steps"
        progress_directory.mkdir()
        job["env_step_progress_dir"] = str(progress_directory)
    job["process_timeout_seconds"] = (
        parameters.sageflex_timeout_sec if job["framework"] == "sageflex" else parameters.epymarl_timeout_sec
    )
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
        environment["PYTHONPATH"] = os.pathsep.join((str(source_snapshot / "src"), str(source_snapshot)))
        timeout = parameters.sageflex_timeout_sec
    else:
        executable = parameters.epymarl_python
        script = source_snapshot / "benchmarks/case_study_1/epymarl_run.py"
        environment["CUDA_VISIBLE_DEVICES"] = ""
        environment["PYTHONPATH"] = str(source_snapshot)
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
    if job["framework"] == "epymarl":
        progress["observed_env_transitions"] = sum(
            int(path.read_text(encoding="ascii")) for path in progress_directory.glob("*.steps")
        )
        progress["env_step_counter_files"] = sorted(str(path) for path in progress_directory.glob("*.steps"))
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
        preparation_environment = {**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(ROOT))),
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
    common_case = load_case(dataset_path / "case.npz")
    network_size = {"network_bus_count": len(common_case["bus"]),
                    "network_branch_count": len(common_case["branch"])}
    source_metadata = {
        **network_size,
        "created_utc": datetime.now(timezone.utc).isoformat(), "source_sha256": source_digest,
        "files": hashes, "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True),
        "hardware": hardware_metadata(), "protocol": PROTOCOL,
        "system_timing": {
            "reference": "~/JAX_no_git_transnet_20260603.tar.gz",
            "epymarl": "Successful training environment steps, including partial rollouts, divided by subprocess wall time.",
            "sageflex": "Completed training environment steps divided by the synchronized whole post-warm-up training window; compile/first update separate.",
            "retained_current_protocol": "Complete96-step reset-per-update training with evaluation disabled in both systems.",
            "update_steady_metrics": "Additional diagnostics; not the archived system comparison denominator.",
        },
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
        job.update(network_size)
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
    # Explicit CS1 parameters; each study saves separate source-linked records.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=("transnet", "jit", "epymarl", "epymarl-workers"), default="transnet")
    parser.add_argument("--epymarl-workers", default="10,100")
    parser.add_argument("--transmission-cases", default="case14,case118,GBnetwork")
    parser.add_argument("--network-input-root", help="Explicitly reuse each network's prepared inputs from a prior campaign.")
    parser.add_argument("--jit-envs", default="HEMS,DistNetEnv")
    parser.add_argument("--jit-network", default="ieee123")
    parser.add_argument("--jit-batches", default="10,60,120,240,480")
    parser.add_argument("--jit-seeds", default="42,43,44")
    parser.add_argument("--jit-agents", type=int, default=10)
    parser.add_argument("--jit-distnet-agents", type=int, default=100)
    parser.add_argument("--jit-updates", type=int, default=10)
    parser.add_argument("--jit-repetitions", type=int, default=3)
    parser.add_argument("--jit-ppo-epochs", type=int, default=10)
    parser.add_argument("--jit-hidden-dims", default="16,16")
    parser.add_argument("--jit-timeout-sec", type=float, default=900)
    parser.add_argument("--jit-dataset", default=str(ROOT / "data/distnet"))
    parser.add_argument("--agents", default="10,100,300,500,1000")
    parser.add_argument("--fixed-agent", type=int, default=1000)
    parser.add_argument("--jax-envs", default="10,60,120,240,480")
    parser.add_argument("--sageflex-agent-envs", type=int, default=10)
    parser.add_argument("--epymarl-envs", type=int, default=10,
                        help="Persistent EPyMARL environment processes, one prepared Newton model per process.")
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
    if parameters.study == "jit":
        from benchmarks.case_study_1.jit_scaling import run_experiments as run_jit_experiments
        parameters.jit_envs = tuple(parameters.jit_envs.split(","))
        for name in ("jit_batches", "jit_seeds", "jit_hidden_dims"):
            setattr(parameters, name, tuple(int(number) for number in getattr(parameters, name).split(",")))
        records = run_jit_experiments(parameters)
    elif parameters.study == "epymarl":
        from benchmarks.case_study_1.network_scaling import run_network_scaling
        parameters.transmission_cases = tuple(parameters.transmission_cases.split(","))
        records = run_network_scaling(parameters)
    elif parameters.study == "epymarl-workers":
        from benchmarks.case_study_1.network_scaling import run_worker_scaling
        parameters.transmission_cases = tuple(parameters.transmission_cases.split(","))
        parameters.epymarl_workers = tuple(int(number) for number in parameters.epymarl_workers.split(","))
        records = run_worker_scaling(parameters)
    else:
        records = run_experiments(parameters)
    if any(record["status"] == "failed" for record in records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
