"""Run the two CS1 figures with their declared inputs and timing boundaries."""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

STUDY = Path(__file__).resolve().parent


def source_hashes(root=ROOT):
    paths = [
        *sorted((root / "src/sageflex").rglob("*.py")),
        *sorted((root / "benchmarks/case_study_1").glob("*.py")),
        root / "uv.lock",
        root / "pyproject.toml",
        root / "benchmarks/paper_style.py",
    ]
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }


def capture_source(destination):
    """Hash the bytes actually executed, including uncommitted numerical work."""
    shutil.copytree(
        ROOT / "src", destination / "src", ignore=shutil.ignore_patterns("__pycache__")
    )
    shutil.copytree(
        STUDY,
        destination / "benchmarks/case_study_1",
        ignore=shutil.ignore_patterns("results", "records", "figures", "__pycache__"),
    )
    for relative in ("uv.lock", "pyproject.toml", "benchmarks/paper_style.py"):
        shutil.copyfile(ROOT / relative, destination / relative)
    hashes = source_hashes(destination)
    if hashes != source_hashes():
        raise RuntimeError(
            "Working source changed while capturing it; wait for the edit to finish."
        )
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return hashes, digest


def hardware_metadata():
    cpu_lines = Path("/proc/cpuinfo").read_text().splitlines()
    cpu_model = next(
        line.split(":", 1)[1].strip()
        for line in cpu_lines
        if line.startswith("model name")
    )
    memory_line = next(
        line
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemTotal:")
    )
    gpu_query = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    relevant_packages = {
        "jax",
        "jaxlib",
        "jax-cuda13-plugin",
        "jax-cuda13-pjrt",
        "numpy",
        "scipy",
        "pandapower",
        "flax",
        "optax",
        "spineax",
        "nvidia-cudss-cu13",
    }
    package_versions = {
        installed.metadata["Name"]: installed.version
        for installed in distributions()
        if installed.metadata["Name"] in relevant_packages
    }
    return {
        "cpu_model": cpu_model,
        "system_ram_bytes": int(memory_line.split()[1]) * 1024,
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "gpu_inventory": gpu_query.strip().splitlines(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "platform": platform.platform(),
        "python": sys.version,
        "packages": package_versions,
    }


def main():
    # Explicit CS1 parameters; each study saves separate source-linked records.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=("all", "jit", "epymarl-workers"), default="all")
    parser.add_argument("--epymarl-workers", default="10,100")
    arms = parser.add_mutually_exclusive_group()
    arms.add_argument("--gpu-only", action="store_true", help="Skip CPU worker runs.")
    arms.add_argument("--epymarl-only", action="store_true", help="Time only CPU worker runs.")
    parser.add_argument("--transmission-cases", default="case14,case118,GBnetwork")
    parser.add_argument(
        "--network-input-root",
        help="Explicitly reuse each network's prepared inputs from a prior campaign.",
    )
    parser.add_argument("--jit-envs", default="HEMS,DistNetEnv,TransDistNetEnv")
    parser.add_argument("--jit-network", default="ieee123")
    parser.add_argument(
        "--jit-batches",
        help="Override the paper grid (10,60,120,240 for TransDistNetEnv, plus 480 otherwise).",
    )
    parser.add_argument("--jit-seeds", default="42,43,44")
    parser.add_argument("--jit-agents", type=int, default=10)
    parser.add_argument("--jit-distnet-agents", type=int, default=100, help="Agents per distribution network.")
    parser.add_argument("--jit-updates", type=int, default=10)
    parser.add_argument("--jit-repetitions", type=int, default=3)
    parser.add_argument("--jit-ppo-epochs", type=int, default=10)
    parser.add_argument("--jit-hidden-dims", default="16,16")
    parser.add_argument("--jit-timeout-sec", type=float, default=900)
    parser.add_argument("--jit-dataset", default=str(ROOT / "data/distnet"))
    parser.add_argument("--agents", default="10,100,300,500,1000,3000")
    parser.add_argument("--sageflex-agent-envs", type=int, default=100)
    parser.add_argument("--n-updates", type=int, default=30)
    parser.add_argument("--sageflex-updates", type=int, default=10)
    parser.add_argument("--epymarl-timeout-sec", type=float, default=300)
    parser.add_argument("--sageflex-timeout-sec", type=float, default=600)
    parser.add_argument("--data-size", type=int, default=32)
    parser.add_argument("--capacity-scaler", type=float, default=10.0)
    parser.add_argument("--line-mva-limit", type=float, default=2500.0)
    parser.add_argument("--max-iterations", type=int, default=100)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--linear-solver", default="native_lu")
    parser.add_argument("--jax-platform", default="cuda")
    parser.add_argument(
        "--epymarl-python",
        default=os.environ.get(
            "EPYMARL_PYTHON", str(ROOT / ".cache/epymarl/conda-envs/epymarl/bin/python")
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=str(
            STUDY / "results" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        ),
    )
    parameters = parser.parse_args()
    parameters.agents = tuple(int(number) for number in parameters.agents.split(","))
    output = Path(parameters.output_dir)
    records = []
    if parameters.study in ("all", "jit"):
        from benchmarks.case_study_1.compilation import (
            run_experiments as run_jit_experiments,
        )

        parameters.jit_envs = tuple(parameters.jit_envs.split(","))
        if parameters.jit_batches is not None:
            parameters.jit_batches = tuple(map(int, parameters.jit_batches.split(",")))
        for name in ("jit_seeds", "jit_hidden_dims"):
            setattr(
                parameters,
                name,
                tuple(int(number) for number in getattr(parameters, name).split(",")),
            )
        if parameters.study == "all":
            parameters.output_dir = str(output / "jit")
        records.extend(run_jit_experiments(parameters))
    if parameters.study in ("all", "epymarl-workers"):
        from benchmarks.case_study_1.worker_scaling import run_worker_scaling

        parameters.transmission_cases = tuple(parameters.transmission_cases.split(","))
        parameters.epymarl_workers = tuple(
            int(number) for number in parameters.epymarl_workers.split(",")
        ) if not parameters.gpu_only else ()
        if parameters.study == "all":
            parameters.output_dir = str(output / "workers")
        records.extend(run_worker_scaling(parameters))
    if any(record["status"] == "failed" for record in records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
