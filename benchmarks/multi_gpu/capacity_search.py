"""Bracket physical and effective episode capacity in fresh GPU processes."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time


def write_status(path, status):
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(status, indent=2) + "\n")
    staged.replace(path)


def dimensions(axis, local_count, gpu_count):
    parallel = local_count * gpu_count if axis == "parallel" else gpu_count
    episodes = parallel if axis == "parallel" else local_count * gpu_count
    return parallel, episodes


def terminal_failure(log):
    traceback = log.rsplit("Traceback (most recent call last):", 1)
    if len(traceback) == 2:
        exceptions = list(re.finditer(r"(?m)^([A-Za-z_][\w.]*(?:Error|Exception))(?::([^\n]*))?$", traceback[-1]))
        if exceptions:
            exception = exceptions[-1]
            return {"exception_type": exception[1], "evidence": exception[0]}
    lines = log.strip().splitlines()
    return {"exception_type": None, "evidence": lines[-1] if lines else ""}


def classify_attempt(exit_code, report, log):
    if exit_code == 0 and report is not None and report["phase"] == "complete":
        return "passed"
    if exit_code in (124, 137):
        return "budget_or_external_kill"
    message = terminal_failure(log)["evidence"].lower()
    cuda_oom = ("out of memory" in message or "cuda_error_out_of_memory" in message)
    gpu_context = "cuda" in message or "gpu_" in message
    if exit_code == 1 and cuda_oom and gpu_context and report is not None and report["phase"] != "initialize_collective":
        return "gpu_oom"
    return "other_failure"


def run_attempt(args, status, local_count, updates, dataset, environment):
    parallel, episodes = dimensions(args.axis, local_count, args.gpus)
    label = f"{len(status['attempts']) + 1:02d}-b{parallel}-e{episodes}-u{updates}"
    directory = args.output / label
    directory.mkdir()
    command = [args.python, str(args.probe), "--feeders", "120", "--batch", str(parallel),
        "--episodes", str(episodes), "--updates", str(updates), "--data-path", str(dataset),
        "--output", str(directory), "--devices"]
    if args.gpus == 2:
        command += ["0", "1", "--initialize-collective-first"]
    budget = args.confirm_minutes if updates == args.confirm_updates else args.pilot_minutes
    status["current_attempt"] = {"label": label, "B": parallel, "E": episodes,
        "local_count": local_count, "updates": updates, "budget_minutes": budget}
    write_status(args.output / "search.json", status)
    started = time.perf_counter()
    with (directory / "nvml.csv").open("w") as samples, (directory / "probe.log").open("w") as log:
        sampler = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,uuid,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits", "--loop-ms=1000"], stdout=samples, stderr=subprocess.DEVNULL)
        try:
            completed = subprocess.run(["timeout", "--signal=TERM", "--kill-after=20s", f"{budget}m", *command],
                cwd=args.source_root, env=environment, stdout=log, stderr=subprocess.STDOUT)
        finally:
            sampler.terminate()
            sampler.wait()
    report_path = directory / "million.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else None
    log_text = (directory / "probe.log").read_text()
    outcome = {"label": label, "B": parallel, "E": episodes, "local_count": local_count,
        "requested_updates": updates, "exit_code": completed.returncode,
        "kind": classify_attempt(completed.returncode, report, log_text),
        "terminal_failure": terminal_failure(log_text),
        "seconds": time.perf_counter() - started, "command": command,
        "report": str(report_path), "last_phase": report["phase"] if report is not None else None,
        "completed_updates": len(report["updates"]) if report is not None else 0}
    if outcome["kind"] == "passed":
        assert report["agents"] == report["physical_devices"] == 1_020_000
        assert report["nodes"] == 1_024_206
        assert report["steps_per_environment_per_update"] == 96 and report["proximal_updates"] == 80
        assert len(report["updates"]) == updates and report["finite_replicated_state"]
        assert report["dataset"]["content_sha256"] == "48d75871d0b1e3b1ea70719851d73be03b9d5f7fbb0e91a8fd9c17959f2af8f0"
        if updates == args.confirm_updates:
            assert report["nonzero_final_multipliers"]
        outcome["median_update_seconds"] = report["median_update_seconds"]
    status["attempts"].append(outcome)
    status["current_attempt"] = None
    write_status(args.output / "search.json", status)
    print(json.dumps(outcome), flush=True)
    return outcome


def search(args, status, dataset, environment):
    passed = set()
    upper = None
    candidate = args.start
    while len(status["attempts"]) < args.max_attempts:
        lower = max(passed, default=0)
        status.update(pilot_lower=lower, oom_upper=upper)
        if upper is not None and upper - lower == 1:
            if lower == 0:
                status["phase"] = "no_passing_configuration"
                return
            confirmed = run_attempt(args, status, lower, args.confirm_updates, dataset, environment)
            if confirmed["kind"] == "passed":
                status.update(phase="observed_boundary", confirmed_maximum=confirmed,
                    adjacent_oom=next(a for a in reversed(status["attempts"])
                        if a["kind"] == "gpu_oom" and a["local_count"] == upper))
                return
            if confirmed["kind"] != "gpu_oom":
                status.update(phase="inconclusive", blocking_attempt=confirmed)
                return
            upper = lower
            passed = {count for count in passed if count < upper}
            continue
        if upper is not None:
            candidate = max(1, (lower + upper) // 2)
        elif passed:
            candidate = lower + 1
        if candidate > args.max_local:
            confirmed = run_attempt(args, status, lower, args.confirm_updates, dataset, environment)
            if confirmed["kind"] == "passed":
                status.update(phase="range_exhausted", confirmed_lower_bound=confirmed)
            else:
                status.update(phase="inconclusive", blocking_attempt=confirmed)
            return
        outcome = run_attempt(args, status, candidate, args.pilot_updates, dataset, environment)
        if outcome["kind"] == "passed":
            passed.add(candidate)
        elif outcome["kind"] == "gpu_oom":
            upper = candidate
            passed = {count for count in passed if count < upper}
        else:
            status.update(phase="inconclusive", blocking_attempt=outcome)
            return
    status.update(phase="attempt_budget_exhausted", pilot_lower=max(passed, default=0), oom_upper=upper)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--axis", choices=("parallel", "episodes"), required=True)
    parser.add_argument("--gpus", type=int, choices=(1, 2), required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--max-local", type=int, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--python", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot-updates", type=int, default=3)
    parser.add_argument("--confirm-updates", type=int, default=11)
    parser.add_argument("--pilot-minutes", type=int, default=25)
    parser.add_argument("--confirm-minutes", type=int, default=45)
    parser.add_argument("--max-attempts", type=int, default=12)
    parser.add_argument("--confirm-local", type=int,
        help="Confirm one explicit local size in a fresh process without claiming a boundary.")
    parser.add_argument("--allocator", choices=("cuda_async", "default"), default="cuda_async")
    parser.add_argument("--memory-fraction", type=float, default=1.0)
    parser.add_argument("--cudss-log-level", type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    environment = dict(os.environ)
    environment.pop("XLA_PYTHON_CLIENT_MEM_FRACTION", None)
    environment.update(JAX_PLATFORMS="cuda", JAX_ENABLE_X64="true",
        JAX_DEFAULT_MATMUL_PRECISION="highest", XLA_PYTHON_CLIENT_PREALLOCATE="false",
        XLA_PYTHON_CLIENT_ALLOCATOR=args.allocator, XLA_CLIENT_MEM_FRACTION=str(args.memory_fraction),
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
        XLA_FLAGS="--xla_disable_hlo_passes=constant_folding --xla_gpu_autotune_level=0",
        PYTHONPATH=f"{args.source_root / 'src'}:{args.source_root}",
        XDG_CACHE_HOME=str(args.source_root.parent / "real-profile-cache"))
    if args.cudss_log_level is not None:
        environment["CUDSS_LOG_LEVEL"] = str(args.cudss_log_level)
    cpu_models = sorted({line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                         if line.startswith("model name")})
    dataset_subpath = args.dataset.relative_to(args.source_root / "data")
    status = {"phase": "searching", "created_utc": datetime.now(timezone.utc).isoformat(),
        "axis": args.axis, "gpus": args.gpus, "hostname": socket.gethostname(), "cpu_models": cpu_models,
        "probe_sha256": hashlib.sha256(args.probe.read_bytes()).hexdigest(),
        "search_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_manifest_sha256": hashlib.sha256((args.source_root / "ARC-SOURCE-MANIFEST.json").read_bytes()).hexdigest(),
        "hardware": subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,uuid,memory.total,driver_version",
            "--format=csv"], text=True), "topology": subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True),
        "allocator": args.allocator, "fraction": args.memory_fraction,
        "cudss_log_level": environment.get("CUDSS_LOG_LEVEL"), "dataset_subpath": str(dataset_subpath),
        "attempts": [], "current_attempt": None,
        "scope": "Observed adjacent capacity boundary under this implementation and allocator. Physical search uses E=B; effective-batch search uses B=D. These separate maxima are not a jointly certified configuration."}
    write_status(args.output / "search.json", status)
    if args.confirm_local is None:
        search(args, status, dataset_subpath, environment)
    else:
        confirmed = run_attempt(args, status, args.confirm_local, args.confirm_updates,
            dataset_subpath, environment)
        status.update(phase="confirmed_configuration" if confirmed["kind"] == "passed" else "inconclusive",
            confirmed_configuration=confirmed)
    status["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_status(args.output / "search.json", status)


if __name__ == "__main__":
    main()
