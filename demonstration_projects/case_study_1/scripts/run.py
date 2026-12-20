"""Run the two CS1 figures with their declared inputs and timing boundaries."""

import hashlib
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

def project_revision():
    """Only a Git repository belonging to this study describes its revision."""
    if not (ROOT / ".git").exists():
        return {"git_head": None, "git_status": None}
    return {
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True),
    }


def source_hashes(root=ROOT):
    """Fingerprint the installed numerical implementation and the local driver."""
    from importlib.resources import files

    package = Path(str(files("sageflex"))) if root == ROOT else root / "src/sageflex"
    paths = {
        Path("src/sageflex") / path.relative_to(package): path
        for path in package.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    }
    for pattern in ("scripts/*.py", "conf/*.py", "visualisation/paper_style.py", "pyproject.toml", "uv.lock"):
        paths.update({p.relative_to(root): p for p in root.glob(pattern)})
    return {name.as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in paths.items()}


def capture_source(destination):
    """Execute the measured jobs from a copy of the installed numerical code."""
    from importlib.resources import files

    shutil.copytree(
        str(files("sageflex")), destination / "src/sageflex",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    for pattern in ("scripts/*.py", "conf/*.py", "visualisation/paper_style.py", "uv.lock", "pyproject.toml"):
        for path in ROOT.glob(pattern):
            target = destination / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    hashes = source_hashes(destination)
    if hashes != source_hashes():
        raise RuntimeError(
            "Working source changed while capturing it; wait for the edit to finish."
        )
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return hashes, digest


def hardware_metadata():
    cpu_lines = Path("/proc/cpuinfo").read_text().splitlines() if sys.platform == "linux" else []
    cpu_model = next((
        line.split(":", 1)[1].strip()
        for line in cpu_lines
        if line.startswith("model name")
    ), platform.processor())
    memory_line = next(
        line
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemTotal:")
    ) if sys.platform == "linux" else None
    gpu_query = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ) if shutil.which("nvidia-smi") else ""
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
        "system_ram_bytes": int(memory_line.split()[1]) * 1024 if memory_line else None,
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if sys.platform == "linux" else None,
        "gpu_inventory": gpu_query.strip().splitlines(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "platform": platform.platform(),
        "python": sys.version,
        "packages": package_versions,
    }


def main():
    from conf.config import study_parameters

    parameters = study_parameters()
    parameters.agents = tuple(int(number) for number in parameters.agents.split(","))
    output = (ROOT / parameters.output_dir).resolve()
    parameters.output_dir = str(output)
    records = []
    if parameters.study in ("all", "jit"):
        from scripts.compilation import (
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
        from scripts.worker_scaling import run_worker_scaling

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
