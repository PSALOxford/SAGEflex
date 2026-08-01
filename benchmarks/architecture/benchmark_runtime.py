#!/usr/bin/env python3
"""Measure cold import or an in-process SAGEflex training run as JSON."""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, TextIO

from sageflex.experiments.artifacts import (
    NUMERICAL_RUNTIME_ENV_VARS,
    REFERENCE_FORBIDDEN_RUNTIME_ENV_VARS,
    canonical_json,
    fingerprint_json,
    numerical_runtime_environment,
    validate_run_bundle_core_documents,
)


SCHEMA_VERSION = "sageflex-architecture-baseline-0.2"
SCHEMA_PATH = Path(__file__).with_name("baseline.schema.json")
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_SCRIPT = "benchmarks/architecture/benchmark_runtime.py"
BASELINE_DIRECTORY = Path("benchmarks/architecture/baselines")
RUN_BUNDLE_PATTERN = re.compile(r"^Run bundle:\s*(.+)$", re.MULTILINE)
LABEL_FORBIDDEN_CHARACTERS = frozenset("`*_[]<>|#!{}\\~")
REPRODUCIBILITY_ENV_VARS = NUMERICAL_RUNTIME_ENV_VARS
REFERENCE_REPLAY_CLEAR_VARS = (
    *REPRODUCIBILITY_ENV_VARS,
    *REFERENCE_FORBIDDEN_RUNTIME_ENV_VARS,
)
ACCELERATOR_REPLAY = {
    "cpu": {"backend": "cpu", "extra": None},
    "cuda12": {"backend": "gpu", "extra": "cuda12"},
}
ACCELERATOR_PACKAGES = {
    "cpu": set(),
    "cuda12": {"jax-cuda12-pjrt", "jax-cuda12-plugin"},
}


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


def _cpu_model() -> str:
    """Return a human-readable CPU model without adding a probe dependency."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            key, separator, value = line.partition(":")
            if separator and key.strip() in {"model name", "Hardware"}:
                model = value.strip()
                if model:
                    return model
    if sys.platform == "darwin":
        result = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    return platform.processor() or platform.machine() or "unknown"


def _repository_relative_file(path: Path, *, label: str) -> Path:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(REPOSITORY_ROOT)
    except ValueError as error:
        raise ValueError(f"{label} must be inside the repository: {path}") from error
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    return relative


def _repository_relative_output(path: Path) -> Path:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(REPOSITORY_ROOT)
    except ValueError as error:
        raise ValueError(
            f"Benchmark output must be inside the repository: {path}"
        ) from error
    if not relative.is_relative_to(BASELINE_DIRECTORY):
        raise ValueError(
            "Benchmark output must be under "
            f"{BASELINE_DIRECTORY.as_posix()}: {path}"
        )
    if not resolved.parent.is_dir():
        raise FileNotFoundError(
            f"Benchmark output parent directory does not exist: {resolved.parent}"
        )
    return relative


def _tracked_at_commit(relative_path: Path, commit: str) -> bytes:
    result = subprocess.run(
        [
            "git",
            "-C",
            str(REPOSITORY_ROOT),
            "show",
            f"{commit}:{relative_path.as_posix()}",
        ],
        check=False,
        capture_output=True,
    )
    if result.returncode != 0:
        raise ValueError(
            f"Benchmark input is not tracked at source commit {commit}: "
            f"{relative_path.as_posix()}"
        )
    return result.stdout


def _tracked_dataset_file_at_commit(relative_path: Path, commit: str) -> bytes:
    tree_entry = subprocess.run(
        [
            "git",
            "-C",
            str(REPOSITORY_ROOT),
            "ls-tree",
            commit,
            "--",
            relative_path.as_posix(),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    fields = tree_entry.stdout.split(maxsplit=3)
    if tree_entry.returncode != 0 or len(fields) != 4:
        raise ValueError(
            "Profile dataset source is not tracked at the selected commit: "
            f"{relative_path.as_posix()}"
        )
    if fields[0] not in {"100644", "100755"} or fields[1] != "blob":
        raise ValueError(
            "Profile dataset sources must be regular Git files, not symlinks "
            f"or submodules: {relative_path.as_posix()}"
        )
    return _tracked_at_commit(relative_path, commit)


def _captured_reference_environment(
    environment: dict[str, str],
) -> dict[str, str]:
    """Reject unrecorded runtime controls and return the captured subset."""
    audit = numerical_runtime_environment(environment)
    forbidden = audit["forbidden_environment_variables"]
    if forbidden:
        raise ValueError(
            "Reference benchmarks reject external PJRT/dynamic-library "
            f"overrides: {forbidden}"
        )
    unknown = audit["uncaptured_numerical_environment_variables"]
    if unknown:
        raise ValueError(
            "Reference benchmarks reject unrecorded numerical environment "
            f"variables: {unknown}"
        )
    return audit["compile_environment"]


def _validate_reference_environment(
    accelerator: str, environment: dict[str, str]
) -> None:
    forbidden = sorted(set(environment) & set(REFERENCE_FORBIDDEN_RUNTIME_ENV_VARS))
    if forbidden:
        raise ValueError(
            "Reference benchmarks reject external PJRT/dynamic-library "
            f"overrides: {forbidden}"
        )
    if "JAX_COMPILATION_CACHE_DIR" in environment:
        raise ValueError(
            "Reference benchmarks reject JAX_COMPILATION_CACHE_DIR; use a fresh "
            "process without a persistent compilation cache."
        )
    if environment.get("JAX_ENABLE_COMPILATION_CACHE") != "false":
        raise ValueError(
            "Reference benchmarks require JAX_ENABLE_COMPILATION_CACHE=false."
        )
    persistent_thresholds = {
        "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS",
        "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES",
    }
    configured_thresholds = persistent_thresholds & environment.keys()
    if configured_thresholds:
        raise ValueError(
            "Reference benchmarks reject persistent-cache thresholds: "
            f"{sorted(configured_thresholds)}"
        )
    if "cache" in environment.get("XLA_FLAGS", "").lower():
        raise ValueError("Reference benchmarks reject cache-related XLA_FLAGS.")
    debug_or_eager_flags = {
        "JAX_CHECK_TRACER_LEAKS",
        "JAX_DEBUG_INFS",
        "JAX_DEBUG_NANS",
        "JAX_DISABLE_JIT",
    }
    configured_debug_flags = debug_or_eager_flags & environment.keys()
    if configured_debug_flags:
        raise ValueError(
            "Reference benchmarks reject JAX debug/eager flags: "
            f"{sorted(configured_debug_flags)}"
        )
    if "PYTHONPATH" in environment:
        raise ValueError(
            "Reference benchmarks reject PYTHONPATH; run the locked project "
            "environment directly."
        )

    platforms = environment.get("JAX_PLATFORMS")
    if accelerator == "cpu" and platforms != "cpu":
        raise ValueError("CPU benchmarks require JAX_PLATFORMS=cpu.")
    legacy_platform = environment.get("JAX_PLATFORM_NAME")
    if accelerator == "cpu" and legacy_platform not in {None, "cpu"}:
        raise ValueError("CPU benchmarks require JAX_PLATFORM_NAME=cpu or unset.")
    if accelerator != "cuda12":
        return
    visible = environment.get("CUDA_VISIBLE_DEVICES")
    selectors = [] if visible is None else visible.split(",")
    if len(selectors) != 1 or not selectors[0].strip():
        raise ValueError(
            "CUDA benchmarks require CUDA_VISIBLE_DEVICES to select exactly "
            "one device."
        )
    if platforms not in {None, "cuda"}:
        raise ValueError("CUDA benchmarks require JAX_PLATFORMS=cuda or unset.")
    if legacy_platform not in {None, "cuda", "gpu"}:
        raise ValueError(
            "CUDA benchmarks require JAX_PLATFORM_NAME=cuda/gpu or unset."
        )
    if environment.get("CUDA_CACHE_DISABLE") != "1":
        raise ValueError("CUDA benchmarks require CUDA_CACHE_DISABLE=1.")


def _source_metadata() -> dict[str, Any]:
    commit = subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "-C", str(REPOSITORY_ROOT), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    return {"commit": commit, "dirty_worktree": dirty}


def _machine_metadata(accelerator: dict[str, Any]) -> dict[str, Any]:
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu": _cpu_model(),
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


def _jax_device_metrics(
    expected_device_index: int = 0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Measure the sole visible device; accept the historical explicit zero."""
    import jax

    devices = jax.devices()
    if len(devices) != 1 or expected_device_index != 0:
        raise ValueError(
            "Reference benchmarks require exactly one visible JAX device at "
            f"index 0; found {len(devices)} devices and requested index "
            f"{expected_device_index}."
        )
    device = devices[0]
    device_id = int(device.id)
    process_index = int(device.process_index)
    if device_id != 0 or process_index != 0:
        raise ValueError(
            "Reference benchmarks require local JAX device id=0 and "
            f"process_index=0; found id={device_id}, "
            f"process_index={process_index}."
        )
    accelerator = {
        "backend": device.platform,
        "name": str(device.device_kind),
        "index": 0,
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
    *,
    label: str | None = None,
    runtime: dict[str, Any] | None = None,
    source: dict[str, Any] | None = None,
    config_path: str | None = None,
    config_sha256: str | None = None,
    run_identity: str | None = None,
    dataset_content_digest: str | None = None,
    accelerator_extra: str | None = None,
    machine: dict[str, Any] | None = None,
    run_bundle_evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    record = {
        "kind": kind,
        "source": _source_metadata() if source is None else source,
        "machine": _machine_metadata(accelerator) if machine is None else machine,
        "command": command,
        "metrics": metrics,
    }
    if label is not None:
        record["label"] = label
    if runtime is not None:
        record["runtime"] = runtime
    if config_path is not None:
        record["config_path"] = config_path
    if config_sha256 is not None:
        record["config_sha256"] = config_sha256
    if run_identity is not None:
        record["run_identity"] = run_identity
    if dataset_content_digest is not None:
        record["dataset_content_digest"] = dataset_content_digest
    if run_bundle_evidence is not None:
        record["run_bundle_evidence"] = run_bundle_evidence
        record["run_bundle_evidence_sha256"] = fingerprint_json(
            run_bundle_evidence
        )
    if kind == "runtime":
        record["accelerator_extra"] = accelerator_extra
        record["run_status"] = "completed"
    return record


def _portable_relative_path(value: str, *, label: str) -> Path:
    path = Path(value)
    if (
        not value
        or "\\" in value
        or path.is_absolute()
        or ".." in path.parts
        or path.as_posix() != value
    ):
        raise ValueError(f"{label} must be a normalized repository-relative path.")
    return path


def _load_reference_config(config_path: Path, tracked_config: bytes) -> Any:
    """Load the exact tracked config and reject every W&B tracking mode."""
    if config_path.read_bytes() != tracked_config:
        raise ValueError(
            "Benchmark config bytes differ from the selected source commit."
        )
    from sageflex import load_config

    config = load_config(config_path)
    if config.tracking_mode != "disabled":
        raise ValueError(
            "Reference benchmarks require config.tracking_mode='disabled'."
        )
    return config


def _portable_dataset_digest(files: list[tuple[str, bytes]]) -> str:
    """Reproduce the profile dataset identity from explicit source bytes."""
    digest = hashlib.sha256()
    digest.update(b"sageflex-profile-dataset-v1\0")
    for label, payload in files:
        label_bytes = label.encode("utf-8")
        digest.update(len(label_bytes).to_bytes(8, "big"))
        digest.update(label_bytes)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def _repository_dataset_evidence(
    config: Any,
    *,
    config_path: Path,
    commit: str,
) -> tuple[str, list[dict[str, Any]], Path, str]:
    """Bind every profile source used by a repository-backed config to Git."""
    profile_data = config.profile_data
    if not isinstance(profile_data, dict) or set(profile_data) != {"path", "shared"}:
        raise ValueError(
            "Reference benchmark profile_data must contain exactly path and shared."
        )
    shared = profile_data["shared"]
    if not isinstance(shared, dict) or not shared:
        raise ValueError(
            "Reference benchmark profile_data.shared must be a non-empty dict."
        )
    if any(not isinstance(name, str) or not name for name in shared):
        raise ValueError("Reference benchmark profile group names must be text.")

    configured_path = profile_data["path"]
    if (
        not isinstance(configured_path, str)
        or not configured_path
        or "\\" in configured_path
        or Path(configured_path).is_absolute()
    ):
        raise ValueError(
            "Reference benchmark profile_data.path must be a portable relative path."
        )
    dataset_root = (config_path.parent / configured_path).resolve()
    try:
        dataset_root.relative_to(REPOSITORY_ROOT)
    except ValueError as error:
        raise ValueError(
            "Reference benchmarks require a repository-backed profile dataset."
        ) from error
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Profile dataset does not exist: {dataset_root}")

    from sageflex.data.profile_manifest import (
        MANIFEST_FILENAME,
        load_profile_manifest,
    )

    manifest_path = dataset_root / MANIFEST_FILENAME
    if manifest_path.is_symlink():
        raise ValueError("Profile dataset manifest must not be a symlink.")
    manifest = load_profile_manifest(dataset_root)
    manifest_source = json.loads(manifest_path.read_text(encoding="utf-8"))
    group_names = sorted(shared)
    missing_groups = sorted(set(group_names) - set(manifest["groups"]))
    if missing_groups:
        raise ValueError(
            f"Profile manifest is missing configured groups: {missing_groups}"
        )
    source_paths = [("manifest", manifest_path)]
    for group_name in group_names:
        source_path = dataset_root / manifest_source["groups"][group_name]["file"]
        if source_path.is_symlink():
            raise ValueError(
                f"Profile dataset source must not be a symlink: {source_path}"
            )
        if source_path.resolve() != manifest["groups"][group_name]["path"]:
            raise ValueError(
                f"Profile manifest path resolution changed for {group_name!r}."
            )
        source_paths.append((group_name, source_path))

    committed_files: list[tuple[str, bytes]] = []
    file_evidence: list[dict[str, Any]] = []
    for label, path in source_paths:
        relative_path = _repository_relative_file(
            path,
            label=f"Profile dataset source {label!r}",
        )
        payload = _tracked_dataset_file_at_commit(relative_path, commit)
        if path.read_bytes() != payload:
            raise ValueError(
                "Profile dataset source differs from the selected source commit: "
                f"{relative_path.as_posix()}"
            )
        committed_files.append((label, payload))
        file_evidence.append(
            {
                "label": label,
                "path": relative_path.as_posix(),
                "size": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    return (
        _portable_dataset_digest(committed_files),
        file_evidence,
        dataset_root,
        manifest["dataset_id"],
    )


def _metrics_from_evidence(evidence: dict[str, Any]) -> dict[str, Any]:
    """Derive every reported runtime metric from hash-bound evidence."""
    metadata = evidence["metadata"]
    details = metadata["details"]
    config = evidence["resolved_config"]["config"]
    measurement = evidence["measurement"]
    episodes_per_batch = int(config["episodes_per_batch"])
    steps_per_update = int(config["num_envstep_per_update"])
    updates = int(details["completed_updates"])
    total_steps = int(details["sample_count"])
    steady_seconds = float(details["steady_seconds"])
    if not math.isfinite(steady_seconds) or steady_seconds <= 0:
        raise ValueError("Run-bundle steady_seconds must be finite and positive.")
    return {
        "jit_seconds": float(details["compile_seconds"]),
        "steady_state_seconds": steady_seconds,
        "wall_seconds": float(measurement["wall_seconds"]),
        "updates": updates,
        "logical_agents": int(metadata["environment"]["layout"]["num_agents"]),
        "episodes_per_batch": episodes_per_batch,
        "episode_steps_per_update": steps_per_update,
        "environment_steps_per_update": episodes_per_batch * steps_per_update,
        "environment_steps": total_steps,
        "environment_steps_per_second": total_steps / steady_seconds,
        "peak_rss_kib": int(measurement["peak_rss_kib"]),
        "host_compact_bytes": int(details["host_compact_bytes"]),
        "accelerator_batch_bytes": int(details["episode_batch_bytes"]),
        "profile_cache_hit": details["profile_cache_hit"],
        "data_storage": details["data_storage"],
        "gpu_memory": measurement["gpu_memory"],
    }


def _environment_arguments(environment: dict[str, str]) -> list[str]:
    unknown = set(environment) - set(REPRODUCIBILITY_ENV_VARS)
    if unknown:
        raise ValueError(
            f"Benchmark runtime has unsupported environment keys: {sorted(unknown)}"
        )
    clear_arguments = [
        argument
        for name in REFERENCE_REPLAY_CLEAR_VARS
        for argument in ("-u", name)
    ]
    present_arguments = [
        f"{name}={environment[name]}"
        for name in REPRODUCIBILITY_ENV_VARS
        if name in environment
    ]
    return clear_arguments + present_arguments


def _canonical_runtime_command(
    *,
    accelerator: str,
    label: str,
    config_path: str,
    output_path: str,
    environment: dict[str, str],
    profile_cache_state: str,
) -> list[str]:
    replay = ACCELERATOR_REPLAY[accelerator]
    extra = replay["extra"]
    uv_arguments = ["uv", "run", "--isolated", "--locked"]
    if extra is not None:
        uv_arguments.extend(("--extra", extra))
    return [
        "env",
        *_environment_arguments(environment),
        *uv_arguments,
        "python",
        BENCHMARK_SCRIPT,
        "runtime",
        "--accelerator",
        accelerator,
        "--profile-cache-state",
        profile_cache_state,
        "--label",
        label,
        "--output",
        output_path,
        config_path,
    ]


def _command_output_path(command: list[str]) -> str:
    if command.count("--output") != 1:
        raise ValueError("Benchmark replay command must contain one --output path.")
    index = command.index("--output")
    if index + 1 >= len(command):
        raise ValueError("Benchmark replay command has no --output value.")
    return command[index + 1]


def _validate_runtime_command(record: dict[str, Any]) -> None:
    measurement = record["run_bundle_evidence"]["measurement"]
    accelerator_extra = record["accelerator_extra"]
    accelerator = "cpu" if accelerator_extra is None else accelerator_extra
    config_path = record["config_path"]
    output_path = measurement["output_path"]
    if _command_output_path(record["command"]) != output_path:
        raise ValueError(
            "Benchmark replay output path disagrees with immutable evidence."
        )
    _portable_relative_path(config_path, label="Benchmark config_path")
    output = _portable_relative_path(output_path, label="Benchmark output path")
    if not output.is_relative_to(BASELINE_DIRECTORY):
        raise ValueError(
            "Benchmark output path must be under "
            f"{BASELINE_DIRECTORY.as_posix()}."
        )
    expected = _canonical_runtime_command(
        accelerator=accelerator,
        label=measurement["label"],
        config_path=config_path,
        output_path=output_path,
        environment=record["runtime"]["compile_environment"],
        profile_cache_state=measurement["profile_cache_state"],
    )
    if record["command"] != expected:
        raise ValueError("Benchmark replay command is not canonical.")


def _validate_runtime_metrics(metrics: dict[str, Any]) -> None:
    if metrics["profile_cache_hit"]:
        raise ValueError("Reference benchmark profile data must use a cold cache.")
    numerical_metrics = (
        "jit_seconds",
        "steady_state_seconds",
        "wall_seconds",
        "environment_steps_per_second",
    )
    for name in numerical_metrics:
        if not math.isfinite(metrics[name]):
            raise ValueError(f"Benchmark metric {name!r} must be finite.")

    expected_per_update = (
        metrics["episodes_per_batch"] * metrics["episode_steps_per_update"]
    )
    if metrics["environment_steps_per_update"] != expected_per_update:
        raise ValueError("Benchmark environment steps per update are inconsistent.")
    expected_steps = metrics["updates"] * expected_per_update
    if metrics["environment_steps"] != expected_steps:
        raise ValueError("Benchmark total environment steps are inconsistent.")
    expected_throughput = expected_steps / metrics["steady_state_seconds"]
    if not math.isclose(
        metrics["environment_steps_per_second"],
        expected_throughput,
        rel_tol=1e-12,
        abs_tol=0.0,
    ):
        raise ValueError("Benchmark environment-step throughput is inconsistent.")
    if metrics["wall_seconds"] < (
        metrics["jit_seconds"] + metrics["steady_state_seconds"]
    ):
        raise ValueError(
            "Benchmark wall time cannot be shorter than compile plus steady time."
        )

    gpu_memory = metrics["gpu_memory"]
    if (
        gpu_memory["status"] == "measured"
        and gpu_memory["peak_bytes_in_use"] > gpu_memory["bytes_limit"]
    ):
        raise ValueError("Benchmark peak device allocation exceeds its byte limit.")
    if (
        gpu_memory["status"] == "measured"
        and gpu_memory["peak_bytes_reserved"] > gpu_memory["bytes_limit"]
    ):
        raise ValueError("Benchmark peak device reservation exceeds its byte limit.")


def _validate_run_bundle_evidence(record: dict[str, Any]) -> None:
    evidence = record["run_bundle_evidence"]
    if record["run_bundle_evidence_sha256"] != fingerprint_json(evidence):
        raise ValueError("Run-bundle evidence SHA-256 is inconsistent.")
    identity = validate_run_bundle_core_documents(
        {
            "metadata.json": evidence["metadata"],
            "resolved_config.json": evidence["resolved_config"],
            "dataset.json": evidence["dataset"],
            "source.json": evidence["source"],
        }
    )
    if record["run_identity"] != identity.fingerprint:
        raise ValueError("Benchmark run identity disagrees with embedded evidence.")

    metadata = evidence["metadata"]
    source = evidence["source"]["source"]
    dataset = evidence["dataset"]["dataset"]
    config = evidence["resolved_config"]["config"]
    measurement = evidence["measurement"]
    if metadata["runtime"] != record["runtime"]:
        raise ValueError("Benchmark runtime disagrees with embedded evidence.")
    if measurement["machine"] != record["machine"]:
        raise ValueError("Benchmark machine disagrees with embedded evidence.")
    if measurement["label"] != record["label"]:
        raise ValueError("Benchmark label disagrees with embedded evidence.")
    if measurement["config_path"] != record["config_path"]:
        raise ValueError("Benchmark config path disagrees with embedded evidence.")
    if measurement["accelerator_extra"] != record["accelerator_extra"]:
        raise ValueError("Benchmark accelerator extra disagrees with evidence.")
    if measurement["profile_cache_state"] != "cold":
        raise ValueError("Reference benchmark evidence must declare a cold cache.")
    if config.get("tracking_mode") != "disabled":
        raise ValueError(
            "Reference benchmark evidence requires tracking_mode='disabled'."
        )

    expected_source = {
        "commit": source.get("commit"),
        "dirty_worktree": source.get("dirty"),
    }
    if record["source"] != expected_source:
        raise ValueError("Benchmark source disagrees with embedded evidence.")
    if source.get("kind") != "git_checkout" or not source.get("reconstructable"):
        raise ValueError("Reference benchmark source must be reconstructable Git.")
    if source.get("dirty"):
        raise ValueError("Reference benchmark evidence must use clean source.")
    captured_config = source.get("captured_files", {}).get("config.py")
    if record["config_sha256"] != captured_config:
        raise ValueError("Benchmark config SHA-256 disagrees with source evidence.")
    if record["dataset_content_digest"] != dataset.get("content_digest"):
        raise ValueError("Benchmark dataset digest disagrees with embedded evidence.")
    if dataset.get("portable") is not True:
        raise ValueError("Reference benchmark evidence requires a portable dataset.")
    if metadata["details"].get("status") != record["run_status"]:
        raise ValueError("Benchmark completion status disagrees with evidence.")

    file_evidence = evidence["dataset_files"]
    configured_groups = sorted(config["profile_data"]["shared"])
    loaded_groups = sorted(metadata["shapes"]["episode_batch"])
    if configured_groups != loaded_groups:
        raise ValueError(
            "Resolved profile groups disagree with the loaded episode batch."
        )
    labels = [item["label"] for item in file_evidence]
    if labels != ["manifest", *loaded_groups]:
        raise ValueError(
            "Dataset file evidence must contain manifest then configured groups."
        )
    paths = [
        _portable_relative_path(item["path"], label="Dataset evidence path")
        for item in file_evidence
    ]
    if len(paths) != len(set(paths)):
        raise ValueError("Dataset evidence paths must be unique.")
    dataset_root = _portable_relative_path(
        dataset.get("local_path", ""),
        label="Embedded dataset local_path",
    )
    if paths[0].parent != dataset_root:
        raise ValueError(
            "Embedded dataset local_path must identify the tracked manifest directory."
        )

    if metadata["shapes"]["layout"]["num_agents"] != metadata["environment"][
        "layout"
    ]["num_agents"]:
        raise ValueError("Run-bundle agent counts disagree across shape evidence.")
    details = metadata["details"]
    if details.get("source_config_path") != record["config_path"]:
        raise ValueError("Run-bundle details identify a different config path.")
    if details.get("resumed") is not False:
        raise ValueError("Reference benchmark evidence must be an unresumed run.")

    expected_metrics = _metrics_from_evidence(evidence)
    if record["metrics"] != expected_metrics:
        raise ValueError("Benchmark metrics disagree with embedded evidence.")


def _validate_runtime_record(record: dict[str, Any]) -> None:
    """Check provenance relationships that JSON Schema cannot express."""
    _validate_run_bundle_evidence(record)
    try:
        _exact_label(record["label"])
    except argparse.ArgumentTypeError as error:
        raise ValueError(str(error)) from error
    machine = record["machine"]
    runtime = record["runtime"]
    if runtime["python"] != machine["python"]:
        raise ValueError("Benchmark machine and runtime Python versions disagree.")
    if runtime["platform"] != machine["platform"]:
        raise ValueError("Benchmark machine and runtime platforms disagree.")

    accelerator_record = machine["accelerator"]
    device_index = accelerator_record["index"]
    devices = runtime["jax"]["devices"]
    if len(devices) != 1 or device_index != 0:
        raise ValueError("Benchmark runtime must expose exactly one JAX device.")
    device = devices[device_index]
    if device["id"] != 0 or device["process_index"] != 0:
        raise ValueError(
            "Benchmark runtime requires JAX device id=0 and process_index=0."
        )
    if device["platform"] != accelerator_record["backend"]:
        raise ValueError("Benchmark accelerator and JAX backends disagree.")
    if device["kind"] != accelerator_record["name"]:
        raise ValueError("Benchmark accelerator and JAX device names disagree.")
    if runtime["jax"]["backend"] != accelerator_record["backend"]:
        raise ValueError("Benchmark accelerator and default JAX backends disagree.")

    accelerator_extra = record["accelerator_extra"]
    accelerator = "cpu" if accelerator_extra is None else accelerator_extra
    replay = ACCELERATOR_REPLAY[accelerator]
    if replay["backend"] != accelerator_record["backend"]:
        raise ValueError("Benchmark accelerator extra and JAX backend disagree.")
    if set(runtime["accelerator_packages"]) != ACCELERATOR_PACKAGES[accelerator]:
        raise ValueError(
            "Benchmark accelerator package set does not match its replay extra."
        )
    driver = runtime["accelerator_driver"]
    if accelerator == "cuda12" and driver["version"] is None:
        raise ValueError("CUDA benchmark provenance requires the GPU driver version.")
    if accelerator == "cuda12" and driver["source"] != "nvidia-smi":
        raise ValueError(
            "CUDA benchmark provenance requires an nvidia-smi driver probe."
        )
    if accelerator != "cuda12" and driver["version"] is not None:
        raise ValueError("Non-CUDA benchmark provenance cannot claim an NVIDIA driver.")
    if runtime["forbidden_environment_variables"]:
        raise ValueError(
            "Reference benchmark runtime used external PJRT/dynamic-library "
            "overrides."
        )
    if runtime["uncaptured_numerical_environment_variables"]:
        raise ValueError(
            "Reference benchmark runtime used uncaptured numerical environment "
            "variables."
        )
    _validate_reference_environment(accelerator, runtime["compile_environment"])
    configured_prng = runtime["compile_environment"].get("JAX_DEFAULT_PRNG_IMPL")
    if (
        configured_prng is not None
        and configured_prng != runtime["jax"]["default_prng_impl"]
    ):
        raise ValueError(
            "JAX_DEFAULT_PRNG_IMPL disagrees with the initialized JAX runtime."
        )

    packages = runtime["packages"] | runtime["accelerator_packages"]
    lockfile = runtime["lockfile"]
    locked_versions = lockfile["locked_numerical_versions"]
    deviations = lockfile["installed_deviations"]
    unknown_deviations = set(deviations) - set(packages)
    if unknown_deviations:
        raise ValueError(
            "Benchmark lockfile has deviations for uncaptured packages: "
            f"{sorted(unknown_deviations)}"
        )
    for package, installed_version in packages.items():
        if package not in locked_versions:
            raise ValueError(
                f"Benchmark lockfile does not record package {package!r}."
            )
        package_locked_versions = locked_versions[package]
        deviation = deviations.get(package)
        if installed_version in package_locked_versions:
            if deviation is not None:
                raise ValueError(
                    f"Locked benchmark package {package!r} has a false deviation."
                )
            continue
        if deviation != {
            "installed": installed_version,
            "locked": package_locked_versions,
        }:
            raise ValueError(
                f"Benchmark package {package!r} has an unrecorded lock deviation."
            )
    _validate_runtime_command(record)
    _validate_runtime_metrics(record["metrics"])


def validate_document(document: dict[str, Any]) -> None:
    """Validate one emitted or consumed architecture benchmark document."""
    import jsonschema

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    validator_class = jsonschema.validators.validator_for(schema)
    validator_class.check_schema(schema)
    validator_class(
        schema,
        format_checker=validator_class.FORMAT_CHECKER,
    ).validate(document)
    if document["schema_version"] == SCHEMA_VERSION:
        for record in document["records"]:
            if record["kind"] == "runtime":
                _validate_runtime_record(record)


def _required_match(
    pattern: re.Pattern[str], label: str, output: str
) -> re.Match[str]:
    match = pattern.search(output)
    if match is None:
        raise RuntimeError(f"Training output did not contain {label}.")
    return match


def _exact_label(value: str) -> str:
    if not value or value != value.strip() or len(value) > 120:
        raise argparse.ArgumentTypeError(
            "label must be 1-120 characters without surrounding whitespace."
        )
    if any(not character.isprintable() for character in value) or any(
        character in LABEL_FORBIDDEN_CHARACTERS for character in value
    ):
        raise argparse.ArgumentTypeError(
            "label cannot contain control, Markdown, or HTML structure characters."
        )
    return value


def _reproducibility_environment() -> list[str]:
    return [
        f"{name}={os.environ[name]}"
        for name in REPRODUCIBILITY_ENV_VARS
        if name in os.environ
    ]


def _measure_import(module: str, *, label: str | None) -> dict[str, Any]:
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
        "--isolated",
        "--locked",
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
    return _record("import", command, metrics, accelerator, label=label)


@contextlib.contextmanager
def _isolated_profile_cache(state: str):
    """Provide an empty user cache without reading or deleting the real one."""
    if state != "cold":
        raise ValueError(f"Unsupported profile cache state: {state!r}")
    previous = os.environ.get("XDG_CACHE_HOME")
    with tempfile.TemporaryDirectory(prefix="sageflex-benchmark-cache-") as cache:
        os.environ["XDG_CACHE_HOME"] = cache
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop("XDG_CACHE_HOME", None)
            else:
                os.environ["XDG_CACHE_HOME"] = previous


def _stable_run_bundle_documents(bundle_path: Path) -> dict[str, dict[str, Any]]:
    """Read the four completed core files without accepting a concurrent rewrite."""
    names = (
        "metadata.json",
        "resolved_config.json",
        "dataset.json",
        "source.json",
    )
    initial = {name: (bundle_path / name).read_bytes() for name in names}
    documents = {
        name: json.loads(payload.decode("utf-8"))
        for name, payload in initial.items()
    }
    if any(
        initial[name] != canonical_json(document) + b"\n"
        for name, document in documents.items()
    ):
        raise RuntimeError("Run-bundle core evidence is not canonical JSON.")
    final = {name: (bundle_path / name).read_bytes() for name in names}
    if initial != final:
        raise RuntimeError("Run-bundle core evidence changed while being captured.")
    validate_run_bundle_core_documents(documents)
    return documents


def _measure_runtime(args: argparse.Namespace) -> dict[str, Any]:
    config_relative = _repository_relative_file(args.config, label="Benchmark config")
    output_relative = _repository_relative_output(args.output)
    environment = _captured_reference_environment(dict(os.environ))
    _validate_reference_environment(args.accelerator, environment)
    source_metadata = _source_metadata()
    if source_metadata["dirty_worktree"]:
        raise ValueError("Reference benchmarks require a clean Git worktree.")
    tracked_config = _tracked_at_commit(config_relative, source_metadata["commit"])
    with _isolated_profile_cache(args.profile_cache_state):
        config = _load_reference_config(args.config.resolve(), tracked_config)
        (
            expected_dataset_digest,
            dataset_files,
            expected_dataset_root,
            expected_dataset_id,
        ) = _repository_dataset_evidence(
            config,
            config_path=args.config.resolve(),
            commit=source_metadata["commit"],
        )
        return _run_training_benchmark(
            args,
            config=config,
            config_relative=config_relative,
            output_relative=output_relative,
            environment=environment,
            source_metadata=source_metadata,
            tracked_config=tracked_config,
            expected_dataset_digest=expected_dataset_digest,
            dataset_files=dataset_files,
            expected_dataset_root=expected_dataset_root,
            expected_dataset_id=expected_dataset_id,
        )


def _run_training_benchmark(
    args: argparse.Namespace,
    *,
    config: Any,
    config_relative: Path,
    output_relative: Path,
    environment: dict[str, str],
    source_metadata: dict[str, Any],
    tracked_config: bytes,
    expected_dataset_digest: str,
    dataset_files: list[dict[str, Any]],
    expected_dataset_root: Path,
    expected_dataset_id: str,
) -> dict[str, Any]:
    """Run training after source, environment, and cache preflight checks."""
    start = time.perf_counter()

    tee = _StderrTee(sys.stderr)
    from sageflex.experiments.training import _run_training_with_verified_config

    initial_accelerator, _ = _jax_device_metrics()
    expected_backend = ACCELERATOR_REPLAY[args.accelerator]["backend"]
    if initial_accelerator["backend"] != expected_backend:
        raise ValueError(
            f"The {args.accelerator!r} replay requires JAX backend "
            f"{expected_backend!r}, found {initial_accelerator['backend']!r}."
        )

    with contextlib.redirect_stdout(tee):
        _run_training_with_verified_config(
            config,
            config_path=args.config.resolve(),
        )
    wall_seconds = time.perf_counter() - start

    output = "".join(tee.parts)
    run_match = _required_match(RUN_BUNDLE_PATTERN, "run bundle path", output)
    run_directory = Path(run_match.group(1).strip())
    from sageflex.experiments.artifacts import RunBundle

    bundle = RunBundle.open(run_directory)
    documents = _stable_run_bundle_documents(bundle.path)
    metadata = documents["metadata.json"]
    source = documents["source.json"]["source"]
    dataset = documents["dataset.json"]["dataset"]
    details = metadata["details"]
    if details.get("status") != "completed":
        raise RuntimeError("Benchmark training did not complete successfully.")
    if details.get("profile_cache_hit") is not False:
        raise RuntimeError(
            "Cold reference benchmarks require an isolated profile-cache miss."
        )
    if source.get("kind") != "git_checkout" or not source.get("reconstructable"):
        raise RuntimeError("Benchmark source provenance is not reconstructable.")
    if source.get("dirty") or source.get("commit") != source_metadata["commit"]:
        raise RuntimeError(
            "Run-bundle source provenance disagrees with the clean benchmark source."
        )
    if dataset.get("portable") is not True:
        raise RuntimeError("Reference benchmarks require a portable dataset identity.")
    if dataset.get("content_digest") != expected_dataset_digest:
        raise RuntimeError(
            "Run-bundle dataset digest disagrees with the tracked source files."
        )
    if dataset.get("release_id") != expected_dataset_id:
        raise RuntimeError(
            "Run-bundle dataset ID disagrees with the tracked manifest."
        )
    if Path(dataset.get("local_path", "")).resolve() != expected_dataset_root:
        raise RuntimeError(
            "Run-bundle dataset path disagrees with the repository dataset."
        )
    captured_config_sha256 = source.get("captured_files", {}).get("config.py")
    working_config = args.config.resolve().read_bytes()
    if captured_config_sha256 != hashlib.sha256(working_config).hexdigest():
        raise RuntimeError(
            "Run-bundle config does not match the config used by the benchmark."
        )
    config_sha256 = hashlib.sha256(tracked_config).hexdigest()
    if captured_config_sha256 != config_sha256:
        raise RuntimeError(
            "Run-bundle config does not match the config at the source commit."
        )

    accelerator, gpu_memory = _jax_device_metrics()
    runtime = metadata.get("runtime")
    if not isinstance(runtime, dict):
        raise RuntimeError("Run metadata did not contain runtime provenance.")
    expected_environment_audit = {
        "compile_environment": environment,
        "forbidden_environment_variables": [],
        "uncaptured_numerical_environment_variables": [],
    }
    if any(
        runtime.get(name) != value
        for name, value in expected_environment_audit.items()
    ):
        raise RuntimeError(
            "Run metadata did not preserve the benchmark numerical environment."
        )
    if numerical_runtime_environment(os.environ) != expected_environment_audit:
        raise RuntimeError(
            "The benchmark numerical environment changed during training."
        )
    ending_source = _source_metadata()
    if ending_source != source_metadata:
        raise RuntimeError("The source worktree changed during benchmark execution.")

    benchmark_command = _canonical_runtime_command(
        accelerator=args.accelerator,
        label=args.label,
        config_path=config_relative.as_posix(),
        output_path=output_relative.as_posix(),
        environment=environment,
        profile_cache_state=args.profile_cache_state,
    )
    accelerator_extra = ACCELERATOR_REPLAY[args.accelerator]["extra"]
    machine = _machine_metadata(accelerator)
    portable_dataset_root = expected_dataset_root.relative_to(
        REPOSITORY_ROOT
    ).as_posix()
    dataset_evidence = {
        **documents["dataset.json"],
        "dataset": {**dataset, "local_path": portable_dataset_root},
    }
    evidence = {
        "metadata": documents["metadata.json"],
        "resolved_config": documents["resolved_config.json"],
        "dataset": dataset_evidence,
        "source": documents["source.json"],
        "measurement": {
            "label": args.label,
            "config_path": config_relative.as_posix(),
            "output_path": output_relative.as_posix(),
            "accelerator_extra": accelerator_extra,
            "profile_cache_state": args.profile_cache_state,
            "wall_seconds": wall_seconds,
            "peak_rss_kib": _peak_rss_kib(),
            "gpu_memory": gpu_memory,
            "machine": machine,
        },
        "dataset_files": dataset_files,
    }
    metrics = _metrics_from_evidence(evidence)
    return _record(
        "runtime",
        benchmark_command,
        metrics,
        accelerator,
        label=args.label,
        runtime=runtime,
        source=source_metadata,
        config_path=config_relative.as_posix(),
        config_sha256=config_sha256,
        run_identity=bundle.identity.fingerprint,
        dataset_content_digest=dataset["content_digest"],
        accelerator_extra=accelerator_extra,
        machine=machine,
        run_bundle_evidence=evidence,
    )


def _emit(record: dict[str, Any], output: Path | None) -> None:
    document = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": dt.datetime.now(dt.UTC).isoformat(),
        "records": [record],
    }
    validate_document(document)
    rendered = json.dumps(document, allow_nan=False, indent=2) + "\n"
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
    import_parser.add_argument("--label", type=_exact_label)
    import_parser.add_argument("--output", type=Path)

    runtime_parser = subparsers.add_parser(
        "runtime", help="Run one SAGEflex config in-process."
    )
    runtime_parser.add_argument(
        "--accelerator",
        choices=tuple(ACCELERATOR_REPLAY),
        required=True,
        help="Locked reference runtime: cpu or cuda12.",
    )
    runtime_parser.add_argument(
        "--profile-cache-state",
        choices=("cold",),
        required=True,
        help="Use a fresh temporary profile cache without touching the user cache.",
    )
    runtime_parser.add_argument(
        "--label",
        required=True,
        type=_exact_label,
        help="Exact human-readable workload label stored with the result.",
    )
    runtime_parser.add_argument("--output", required=True, type=Path)
    runtime_parser.add_argument("config", type=Path, help="Python training config.")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.benchmark == "import":
        record = _measure_import(args.module, label=args.label)
    else:
        record = _measure_runtime(args)
    _emit(record, args.output)


if __name__ == "__main__":
    main()
