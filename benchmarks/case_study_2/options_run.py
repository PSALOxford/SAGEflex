"""Run the additional forward solver options without launching CPU pools."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--option", choices=("native_gpu", "cpu_direct"), required=True)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--cpus", required=True)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    source = output / "source"
    source_manifest = json.loads((output / "source-manifest.json").read_text())
    for name, digest in source_manifest["files"].items():
        assert hashlib.sha256((source / name).read_bytes()).hexdigest() == digest
    archive_digest = hashlib.sha256((output / "source.zip").read_bytes()).hexdigest()
    primary = json.loads((ROOT / "benchmarks/case_study_2/records/2026-11-16-primary-matched/measurements.json").read_text())
    nominal = json.loads((ROOT / "benchmarks/case_study_2/records/2026-11-15-gpu0/summary.json").read_text())
    dimensions = {row["network"]: (row["conductor_rows"] if row["kind"] == "distribution" else row["buses"])
                  for row in nominal if (row["conductor_rows"] if row["kind"] == "distribution" else row["buses"]) is not None}
    gpu = {(row["measurement"]["case"], row["measurement"]["batch_size"]): row for row in primary["gpu"]}
    cpu = {row["network"]: row for row in primary["cpu"]}
    networks = sorted(cpu, key=lambda name: (cpu[name]["kind"], dimensions[name], name))
    if args.cases:
        networks = [name for name in networks if name in args.cases]
    campaign = dict(option=args.option, started_utc=datetime.now(timezone.utc).isoformat(),
                    source_archive_sha256=archive_digest, cpu_affinity=args.cpus, physical_gpu=args.gpu,
                    scope="Forward-only; original B=1/100 scenarios; no external CPU workers or subset timing.", jobs=[])
    campaign_path = output / f"campaign-{args.option}.json"
    environment = os.environ | dict(PYTHONPATH=".:src", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1", SPARSAX_NUM_THREADS="1", NUMBA_NUM_THREADS="1",
        JAX_ENABLE_COMPILATION_CACHE="false", XLA_PYTHON_CLIENT_PREALLOCATE="false",
        MPLCONFIGDIR="/tmp/sageflex-165-matplotlib", XDG_CACHE_HOME="/tmp/sageflex-165-cache",
        SAGEFLEX_SOURCE_ARCHIVE_SHA256=archive_digest,
        SAGEFLEX_SOURCE_BASE_COMMIT="6b5b816b0038e0a2370009dcf01a67b4a886be62",
        JAX_PLATFORMS="cpu" if args.option == "cpu_direct" else "cuda",
        CUDA_VISIBLE_DEVICES="" if args.option == "cpu_direct" else args.gpu)
    environment.pop("XLA_FLAGS", None)
    environment.pop("JAX_DEFAULT_MATMUL_PRECISION", None)
    for name in networks:
        folder = output / args.option / name
        folder.mkdir(parents=True, exist_ok=True)
        entry = dict(network=name, kind=cpu[name]["kind"], status="running")
        campaign["jobs"].append(entry)
        if args.option == "native_gpu" and entry["kind"] == "distribution" and 16 * dimensions[name] ** 2 > 32 * 1024 ** 3:
            entry.update(status="outside_dense_memory_budget", theoretical_dense_matrix_bytes=16 * dimensions[name] ** 2)
            (folder / "result.json").write_text(json.dumps(entry, indent=2) + "\n")
            campaign_path.write_text(json.dumps(campaign, indent=2) + "\n")
            continue
        selections = []
        for batch in (1, 100):
            reference = gpu[(name, batch)]
            measured = reference["measurement"]
            selections.append(dict(label=f"b{batch}", original_batch_size=batch, indices=list(range(batch)),
                reference_voltage=(str(Path(reference["source_report"]).parent / "last-voltage.npy")
                                   if measured["matched"] is True else None)))
        job = dict(case=name, kind=entry["kind"], option=args.option,
                   inputs=str(Path(cpu[name]["source_report"]).parent / "inputs.npz"),
                   output=str(folder), warmups=1, repeats=5, selections=selections)
        job_path = folder / "job.json"
        job_path.write_text(json.dumps(job, indent=2) + "\n")
        campaign_path.write_text(json.dumps(campaign, indent=2) + "\n")
        command = ["taskset", "-c", args.cpus, sys.executable, "-u", "-m",
                   "benchmarks.case_study_2.option_worker", str(job_path)]
        print(f"Running {args.option} {name}", flush=True)
        started = time.perf_counter()
        with (folder / "run.log").open("w") as stream:
            child = subprocess.Popen(command, cwd=source, env=environment, stdout=stream,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            entry["pid"] = child.pid
            campaign_path.write_text(json.dumps(campaign, indent=2) + "\n")
            try:
                child.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait()
                entry["status"] = "time_budget"
        if entry["status"] == "running":
            entry["status"] = "completed" if child.returncode == 0 else "failed"
        entry.update(returncode=child.returncode, seconds=time.perf_counter() - started)
        campaign_path.write_text(json.dumps(campaign, indent=2) + "\n")
        print(f'{name}: {entry["status"]} in {entry["seconds"]:.1f}s', flush=True)
    campaign["finished_utc"] = datetime.now(timezone.utc).isoformat()
    campaign_path.write_text(json.dumps(campaign, indent=2) + "\n")


if __name__ == "__main__":
    main()
