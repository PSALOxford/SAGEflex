#!/usr/bin/env python3
"""Measure cold import or an in-process SAGEflex training run as JSON."""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import io
import json
import os
from pathlib import Path
import platform
import re
import runpy
import subprocess
import sys
import time
from typing import Any, TextIO


SCHEMA_VERSION = "sageflex-architecture-baseline-0.1"
RUN_BUNDLE_PATTERN = re.compile(r"^Run bundle:\s*(.+)$", re.MULTILINE)
REPRODUCIBILITY_ENV_VARS = (
    "CUDA_VISIBLE_DEVICES",
    "JAX_PLATFORMS",
    "JAX_ENABLE_X64",
    "PYTHONPATH",
    "XLA_PYTHON_CLIENT_PREALLOCATE",
)


class _StderrTee(io.TextIOBase):
    """Forward workload output to stderr while retaining it for metric parsing."""

    def __init__(self, target: TextIO) -> None:
        self.target = target
        self.parts: list[str] = []

    def write(self, text: str) -> int:
        self.parts.append(text)
        return self.target.write(text)

    def flush(self) -> None:
        self.target.flush()


def _peak_rss_kib(*, children: bool = False) -> int:
    """Return POSIX peak RSS, normalized to KiB on Linux and macOS."""
    try:
        import resource
    except ImportError as error:
        raise RuntimeError(
            "Peak RSS measurement requires the POSIX resource module."
        ) from error

    target = resource.RUSAGE_CHILDREN if children else resource.RUSAGE_SELF
    peak_rss = int(resource.getrusage(target).ru_maxrss)
    return peak_rss // 1024 if sys.platform == "darwin" else peak_rss


def _source_metadata() -> dict[str, Any]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    return {"commit": commit, "dirty_worktree": dirty}


def _machine_metadata(accelerator: dict[str, Any]) -> dict[str, Any]:
    return {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu": platform.processor() or "unknown",
        "accelerator": accelerator,
    }


def _unavailable_gpu_memory(reason: str) -> dict[str, Any]:
    return {
        "status": "unavailable",
        "peak_bytes_in_use": None,
        "peak_bytes_reserved": None,
        "bytes_limit": None,
        "reason": reason,
    }


def _jax_device_metrics(device_index: int) -> tuple[dict[str, Any], dict[str, Any]]:
    import jax

    devices = jax.devices()
    if not 0 <= device_index < len(devices):
        raise ValueError(
            f"device_index={device_index} is outside the {len(devices)} "
            "visible devices."
        )
    device = devices[device_index]
    accelerator = {
        "backend": device.platform,
        "name": str(device.device_kind),
        "index": device_index,
    }
    stats = device.memory_stats()
    required = ("peak_bytes_in_use", "peak_bytes_reserved", "bytes_limit")
    if not stats or not all(stats.get(name) is not None for name in required):
        return accelerator, _unavailable_gpu_memory(
            f"The {device.platform} backend did not expose JAX allocator "
            "peak statistics."
        )
    return accelerator, {
        "status": "measured",
        "peak_bytes_in_use": int(stats["peak_bytes_in_use"]),
        "peak_bytes_reserved": int(stats["peak_bytes_reserved"]),
        "bytes_limit": int(stats["bytes_limit"]),
        "reason": None,
    }


def _record(
    kind: str,
    command: list[str],
    metrics: dict[str, Any],
    accelerator: dict[str, Any],
) -> dict[str, Any]:
    return {
        "kind": kind,
        "source": _source_metadata(),
        "machine": _machine_metadata(accelerator),
        "command": command,
        "metrics": metrics,
    }


def _required_match(
    pattern: re.Pattern[str], label: str, output: str
) -> re.Match[str]:
    match = pattern.search(output)
    if match is None:
        raise RuntimeError(f"Training output did not contain {label}.")
    return match


def _reproducibility_environment() -> list[str]:
    return [
        f"{name}={os.environ[name]}"
        for name in REPRODUCIBILITY_ENV_VARS
        if name in os.environ
    ]


def _measure_import(module: str) -> dict[str, Any]:
    import_args = [
        "-c",
        "import importlib, sys; importlib.import_module(sys.argv[1])",
        module,
    ]
    # Execute with the active interpreter, but record the portable command a
    # clean checkout can run instead of this machine's absolute venv path.
    start = time.perf_counter()
    subprocess.run([sys.executable, *import_args], check=True)
    import_seconds = time.perf_counter() - start
    command = [
        "env",
        *_reproducibility_environment(),
        "uv",
        "run",
        "python",
        *import_args,
    ]
    metrics = {
        "import_seconds": import_seconds,
        "wall_seconds": import_seconds,
        "peak_rss_kib": _peak_rss_kib(children=True),
        "gpu_memory": _unavailable_gpu_memory(
            "Cold-import measurement does not initialize or inspect an accelerator."
        ),
    }
    accelerator = {"backend": "not_queried", "name": None, "index": None}
    return _record("import", command, metrics, accelerator)


def _measure_runtime(args: argparse.Namespace) -> dict[str, Any]:
    # Store the documented clean-clone command instead of this machine's
    # absolute virtual-environment interpreter path.
    benchmark_command = [
        "env",
        *_reproducibility_environment(),
        "uv",
        "run",
        "python",
        *sys.argv,
    ]
    script_args = list(args.script_args)
    if script_args[:1] == ["--"]:
        script_args.pop(0)

    start = time.perf_counter()

    old_argv = sys.argv
    tee = _StderrTee(sys.stderr)
    try:
        sys.argv = [args.script, *script_args]
        with contextlib.redirect_stdout(tee):
            runpy.run_path(args.script, run_name="__main__")
    finally:
        sys.argv = old_argv
    wall_seconds = time.perf_counter() - start

    output = "".join(tee.parts)
    run_match = _required_match(RUN_BUNDLE_PATTERN, "run bundle path", output)
    run_directory = Path(run_match.group(1).strip())
    metadata = json.loads(
        (run_directory / "metadata.json").read_text(encoding="utf-8")
    )
    resolved_config = json.loads(
        (run_directory / "resolved_config.json").read_text(encoding="utf-8")
    )["config"]
    details = metadata["details"]
    episodes_per_batch = int(resolved_config["episodes_per_batch"])
    steps_per_update = int(resolved_config["num_envstep_per_update"])
    updates = int(details["completed_updates"])
    logical_agents = int(metadata["environment"]["layout"]["num_agents"])
    steady_state_seconds = float(details["steady_seconds"])
    total_environment_steps = int(details["sample_count"])
    expected_steps = updates * episodes_per_batch * steps_per_update
    if total_environment_steps != expected_steps:
        raise RuntimeError(
            "Run metadata sample_count disagrees with the resolved training shape."
        )
    accelerator, gpu_memory = _jax_device_metrics(args.device_index)
    metrics = {
        "jit_seconds": float(details["compile_seconds"]),
        "steady_state_seconds": steady_state_seconds,
        "wall_seconds": wall_seconds,
        "updates": updates,
        "logical_agents": logical_agents,
        "episodes_per_batch": episodes_per_batch,
        "episode_steps_per_update": steps_per_update,
        "environment_steps_per_update": episodes_per_batch * steps_per_update,
        "environment_steps": total_environment_steps,
        "environment_steps_per_second": total_environment_steps / steady_state_seconds,
        "peak_rss_kib": _peak_rss_kib(),
        "host_compact_bytes": int(details["host_compact_bytes"]),
        "accelerator_batch_bytes": int(details["episode_batch_bytes"]),
        "gpu_memory": gpu_memory,
    }
    return _record("runtime", benchmark_command, metrics, accelerator)


def _emit(record: dict[str, Any], output: Path | None) -> None:
    document = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": dt.datetime.now(dt.UTC).isoformat(),
        "records": [record],
    }
    rendered = json.dumps(document, indent=2) + "\n"
    if output is not None:
        output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Record reproducible SAGEflex architecture baselines as JSON."
    )
    subparsers = parser.add_subparsers(dest="benchmark", required=True)

    import_parser = subparsers.add_parser("import", help="Measure a cold import.")
    import_parser.add_argument("--module", default="sageflex")
    import_parser.add_argument("--output", type=Path)

    runtime_parser = subparsers.add_parser(
        "runtime", help="Run a Python training script in-process."
    )
    runtime_parser.add_argument("--device-index", type=int, default=0)
    runtime_parser.add_argument("--output", type=Path)
    runtime_parser.add_argument(
        "script", help="Python runner, for example src/train.py"
    )
    runtime_parser.add_argument("script_args", nargs=argparse.REMAINDER)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.benchmark == "import":
        record = _measure_import(args.module)
    else:
        record = _measure_runtime(args)
    _emit(record, args.output)


if __name__ == "__main__":
    main()
